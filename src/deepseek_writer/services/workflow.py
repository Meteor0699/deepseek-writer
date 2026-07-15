from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from ..cli import file_task
from ..config import use_runtime_settings
from ..outline import OutlineParseError, outline_generation_instruction, parse_outline_response
from ..pipeline import PipelineReport, load_pipeline_config, run_pipeline
from ..project.models import NovelProject
from ..project.repository import ProjectError, ProjectPaths, ProjectRepository
from ..review_context import ReviewContext, load_review_context
from ..schemas import ChapterState
from ..state import load_chapter_state, write_chapter_state_atomic
from .controller import TaskCancelled, TaskContext
from .api_configuration import ApiConfigurationService, ApiModelConfiguration


class WorkflowError(ProjectError):
    pass


class WorkflowBackend(Protocol):
    def generate_artifact(
        self,
        stage: str,
        inputs: list[Path],
        output: Path,
        *,
        instruction: str,
        model: str,
        json_output: bool = False,
    ) -> None: ...

    def run_chapter(self, config_path: Path, *, progress: TaskContext) -> PipelineReport: ...


class DeepSeekWorkflowBackend:
    """Thin desktop adapter; all writing and review remains in existing core functions."""

    def __init__(self, api_configuration: ApiConfigurationService | None = None) -> None:
        self.api_configuration = api_configuration

    def _runtime_context(self, model: str):
        if self.api_configuration is None:
            return nullcontext()
        return use_runtime_settings(self.api_configuration.runtime_settings(model))

    def generate_artifact(
        self,
        stage: str,
        inputs: list[Path],
        output: Path,
        *,
        instruction: str,
        model: str,
        json_output: bool = False,
    ) -> None:
        with self._runtime_context(model):
            file_task(
                stage,
                inputs,
                output,
                "thinking" if json_output else "non-thinking",
                instruction,
                json_output,
                model=model,
                raise_errors=True,
            )

    def run_chapter(self, config_path: Path, *, progress: TaskContext) -> PipelineReport:
        config = load_pipeline_config(config_path)
        resume = (config.output_dir / "checkpoint.json").is_file()
        writer_model = config.models["writer"].model if config.models is not None else config.model
        if writer_model is None:
            raise WorkflowError("Pipeline writer model is not configured")
        progress_callback = progress.control_point if hasattr(progress, "control_point") else progress.log
        with self._runtime_context(writer_model):
            return run_pipeline(config, resume=resume, progress=progress_callback)


class WorkflowResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_path: Path
    chapter_id: str
    pipeline_status: str
    report_path: Path
    candidate_path: Path | None
    proposed_state_path: Path | None


@dataclass(frozen=True)
class _StageSpec:
    name: str
    progress: int
    message: str


STAGES = (
    _StageSpec("world", 10, "生成世界观"),
    _StageSpec("characters", 25, "生成人物设定"),
    _StageSpec("outline", 40, "生成小说总纲"),
    _StageSpec("chapter-plan", 55, "生成章节计划"),
    _StageSpec("pipeline", 65, "执行章节写作与审核流水线"),
)

_APPROVED_CHAPTER_PATTERN = re.compile(r"chapter-(\d+)\.md")
_FULL_CONTINUITY_CHAPTERS = 10
_OUTLINE_MAX_RETRIES = 2


class ChapterMemory(BaseModel):
    """Persistent, validated detail record for one human-approved chapter."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["1"] = "1"
    chapter_id: str
    source_text_sha256: str
    detail_source: Literal["review_context", "state_fallback"]
    review_context: ReviewContext | None = None
    canonical_state_after: ChapterState

    @field_validator("chapter_id")
    @classmethod
    def valid_chapter_id(cls, value: str) -> str:
        if re.fullmatch(r"chapter-\d+", value) is None:
            raise ValueError("chapter_id must use chapter-NNN form")
        return value

    @field_validator("source_text_sha256")
    @classmethod
    def valid_source_hash(cls, value: str) -> str:
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("source_text_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def valid_detail_source(self) -> ChapterMemory:
        if (self.detail_source == "review_context") != (self.review_context is not None):
            raise ValueError("review_context detail_source must match review_context availability")
        return self


def _write_yaml_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as temporary:
            temporary_path = Path(temporary.name)
            yaml.safe_dump(payload, temporary, allow_unicode=True, sort_keys=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise WorkflowError(f"Could not write workflow configuration: {path.name}") from exc


def _write_text_atomic(path: Path, text: str) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise WorkflowError(f"Could not safely write artifact: {path.name}") from exc


def _chapter_number(path: Path) -> int:
    match = _APPROVED_CHAPTER_PATTERN.fullmatch(path.name)
    return int(match.group(1)) if match is not None else 0


def _chapter_memory_prompt_record(memory: ChapterMemory) -> dict[str, object]:
    context = memory.review_context
    if context is not None:
        return {
            "chapter_id": memory.chapter_id,
            "summary": context.chapter_summary,
            "scenes": [scene.model_dump(mode="json") for scene in context.scenes],
            "characters": [character.model_dump(mode="json") for character in context.characters],
            "plot_events": [event.model_dump(mode="json") for event in context.plot_events],
            "timeline": [entry.model_dump(mode="json") for entry in context.timeline],
            "locations": [location.model_dump(mode="json") for location in context.locations],
            "relationship_changes": context.relationship_changes,
            "state_changes": context.state_changes,
            "foreshadowing_planted": [item.model_dump(mode="json") for item in context.foreshadowing_planted],
            "foreshadowing_advanced": [item.model_dump(mode="json") for item in context.foreshadowing_advanced],
            "foreshadowing_resolved": [item.model_dump(mode="json") for item in context.foreshadowing_resolved],
            "unresolved_questions": [item.model_dump(mode="json") for item in context.unresolved_questions],
            "ending_hook": context.ending_hook.model_dump(mode="json"),
        }
    state = memory.canonical_state_after
    return {
        "chapter_id": memory.chapter_id,
        "summary": None,
        "events": state.events,
        "timeline": state.timeline,
        "locations": state.locations,
        "character_profiles": {
            name: profile.model_dump(mode="json") for name, profile in state.character_profiles.items()
        },
        "character_relationships": state.character_relationships,
        "foreshadows": state.foreshadows,
        "resolved_foreshadows": state.resolved_foreshadows,
        "unresolved_foreshadows": state.unresolved_foreshadows,
        "protected_facts": state.protected_facts,
        "next_chapter_beats": state.next_chapter_beats,
    }


def _write_continuity_context(project_path: Path, chapter_number: int) -> Path | None:
    approved = sorted(
        (
            path
            for path in (project_path / "chapters").glob("chapter-*.md")
            if 0 < _chapter_number(path) < chapter_number
        ),
        key=_chapter_number,
    )
    if not approved:
        return None
    memories: list[dict[str, object]] = []
    memory_root = project_path / "states" / "chapter-memories"
    for memory_path in sorted(memory_root.glob("chapter-*.json"), key=_chapter_number):
        if not 0 < _chapter_number(memory_path.with_suffix(".md")) < chapter_number:
            continue
        try:
            memory = ChapterMemory.model_validate_json(memory_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise WorkflowError(f"Chapter memory is unreadable or invalid: {memory_path.name}") from exc
        memories.append(_chapter_memory_prompt_record(memory))
    sections = [
        "# Approved cross-chapter continuity context",
        "",
        "The structured chapter memories and recent complete chapters below are approved canon. Continue from the "
        "immediately previous ending. Preserve concrete "
        "actions, locations, injuries, carried items, relationship tone, character knowledge, unresolved clues, and "
        "promises. Do not repeat an event as new or let a character know facts they have not learned.",
    ]
    if memories:
        sections.extend(
            [
                "",
                "## Structured key-detail records for approved chapters",
                "",
                json.dumps(memories, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            ]
        )
    for chapter in approved[-_FULL_CONTINUITY_CHAPTERS:]:
        try:
            text = chapter.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise WorkflowError(f"Approved continuity source is unreadable: {chapter.name}") from exc
        sections.extend(["", f"## Recent complete approved chapter: {chapter.stem}", "", text.strip()])
    output = project_path / "outline" / f"chapter-{chapter_number:03d}-continuity.md"
    _write_text_atomic(output, "\n".join(sections).rstrip() + "\n")
    return output


def _build_chapter_memory(result: WorkflowResult, state_after: ChapterState) -> ChapterMemory:
    if result.candidate_path is None:
        raise WorkflowError("Approved chapter has no candidate for continuity memory")
    try:
        source_hash = hashlib.sha256(result.candidate_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise WorkflowError("Approved chapter candidate is unreadable") from exc
    review_context: ReviewContext | None = None
    try:
        report = PipelineReport.model_validate_json(result.report_path.read_text(encoding="utf-8"))
        if report.review_context_path is not None:
            context_path = (result.report_path.parent / report.review_context_path).resolve()
            context_path.relative_to(result.report_path.parent.resolve())
            review_context = load_review_context(
                context_path,
                chapter_id=result.chapter_id,
                source_text_sha256=source_hash,
            )
    except (OSError, UnicodeError, ValueError):
        review_context = None
    return ChapterMemory(
        chapter_id=result.chapter_id,
        source_text_sha256=source_hash,
        detail_source="review_context" if review_context is not None else "state_fallback",
        review_context=review_context,
        canonical_state_after=state_after,
    )


def _backfill_chapter_memories(project_path: Path) -> None:
    memory_root = project_path / "states" / "chapter-memories"
    approved = sorted((project_path / "chapters").glob("chapter-*.md"), key=_chapter_number)
    for chapter in approved:
        chapter_id = chapter.stem
        memory_path = memory_root / f"{chapter_id}.json"
        if memory_path.is_file():
            continue
        runs = sorted(
            (path for path in (project_path / "chapters").glob(f"{chapter_id}-work*") if path.is_dir()),
            key=lambda path: _chapter_run_number(path, chapter_id),
            reverse=True,
        )
        for output_dir in runs:
            report_path = output_dir / "pipeline-report.json"
            proposed_state = output_dir / "proposed-state.json"
            if not report_path.is_file() or not proposed_state.is_file():
                continue
            try:
                report = PipelineReport.model_validate_json(report_path.read_text(encoding="utf-8"))
                if report.status != "success":
                    continue
                memory = _build_chapter_memory(
                    WorkflowResult(
                        project_path=project_path,
                        chapter_id=chapter_id,
                        pipeline_status=report.status,
                        report_path=report_path,
                        candidate_path=chapter,
                        proposed_state_path=proposed_state,
                    ),
                    load_chapter_state(proposed_state),
                )
                _write_text_atomic(memory_path, memory.model_dump_json(indent=2) + "\n")
            except (OSError, UnicodeError, ValueError):
                continue
            break


def _latest_polished(output_dir: Path) -> Path | None:
    candidates = sorted(output_dir.glob("04-polish-attempt-*.md"))
    return candidates[-1] if candidates else None


def _chapter_run_number(path: Path, chapter_id: str) -> int:
    suffix = path.name.removeprefix(f"{chapter_id}-work")
    return int(suffix.removeprefix("-")) if suffix else 1


def _select_chapter_run(project_path: Path, chapter_id: str) -> tuple[Path, Path]:
    chapters = project_path / "chapters"
    tasks = project_path / "tasks"
    existing = [path for path in chapters.glob(f"{chapter_id}-work*") if path.is_dir()]

    if not existing:
        return chapters / f"{chapter_id}-work", tasks / f"{chapter_id}-pipeline.yaml"
    latest = max(existing, key=lambda path: _chapter_run_number(path, chapter_id))
    report_path = latest / "pipeline-report.json"
    terminal = False
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            status = report.get("status")
            terminal = status in {"success", "quality_gate_failed"}
            if status == "needs_human_review":
                stages = report.get("stages")
                stage_rows = stages if isinstance(stages, list) else []
                has_failed_stage = any(
                    isinstance(stage, dict) and stage.get("status") == "failed" for stage in stage_rows
                )
                terminal = not has_failed_stage
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
            terminal = False
    if not terminal:
        number = _chapter_run_number(latest, chapter_id)
        config_name = f"{chapter_id}-pipeline.yaml" if number == 1 else f"{chapter_id}-pipeline-{number}.yaml"
        return latest, tasks / config_name
    number = _chapter_run_number(latest, chapter_id) + 1
    return chapters / f"{chapter_id}-work-{number}", tasks / f"{chapter_id}-pipeline-{number}.yaml"


class CreationWorkflow:
    def __init__(
        self,
        repository: ProjectRepository,
        backend: WorkflowBackend | None = None,
        api_configuration: ApiConfigurationService | None = None,
    ) -> None:
        self.repository = repository
        self.api_configuration = api_configuration
        self.backend = backend or DeepSeekWorkflowBackend(api_configuration)

    def recover_review_result(self, project_path: Path) -> WorkflowResult | None:
        """Recover the latest review candidate after a UI refresh or restart."""
        project = self.repository.load(project_path)
        if project.status != "review":
            return None
        chapter_id = f"chapter-{project.current_chapter + 1:03d}"
        run_directories = sorted(
            (path for path in (project_path / "chapters").glob(f"{chapter_id}-work*") if path.is_dir()),
            key=lambda path: _chapter_run_number(path, chapter_id),
            reverse=True,
        )
        for output_dir in run_directories:
            report_path = output_dir / "pipeline-report.json"
            try:
                report = PipelineReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                continue
            candidate = _latest_polished(output_dir)
            proposed_state = output_dir / "proposed-state.json"
            if report.status not in {"success", "needs_human_review"} or candidate is None:
                continue
            return WorkflowResult(
                project_path=project_path,
                chapter_id=chapter_id,
                pipeline_status=report.status,
                report_path=report_path,
                candidate_path=candidate,
                proposed_state_path=proposed_state if proposed_state.is_file() else None,
            )
        return None

    def _checkpoint(self, project_path: Path, stage: str, status: str) -> None:
        self.repository.write_task_checkpoint(
            project_path,
            {"workflow": "single-chapter", "stage": stage, "status": status},
        )

    def _generate_if_missing(
        self,
        context: TaskContext,
        project_path: Path,
        spec: _StageSpec,
        inputs: list[Path],
        output: Path,
        *,
        instruction: str,
        model: str,
    ) -> None:
        context.checkpoint(spec.message, spec.progress)
        if output.is_file() and output.stat().st_size > 0:
            context.log(f"[studio] {spec.name}: reuse existing artifact", spec.progress)
            return
        self._checkpoint(project_path, spec.name, "running")
        self.backend.generate_artifact(
            spec.name,
            inputs,
            output,
            instruction=instruction,
            model=model,
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise WorkflowError(f"Stage {spec.name} did not create an artifact")
        self._checkpoint(project_path, spec.name, "success")

    def _generate_outline(
        self,
        context: TaskContext,
        project_path: Path,
        inputs: list[Path],
        output: Path,
        *,
        model: str,
        max_retries: int = _OUTLINE_MAX_RETRIES,
    ) -> None:
        spec = STAGES[2]
        context.checkpoint(spec.message, spec.progress)
        if output.is_file() and output.stat().st_size > 0:
            try:
                parse_outline_response(output.read_text(encoding="utf-8"))
            except (OSError, UnicodeError) as exc:
                raise WorkflowError("outline generation failed; reason: outline artifact is unreadable") from exc
            except OutlineParseError as exc:
                context.log(
                    f"[studio] outline: existing artifact is invalid; regenerating ({exc})",
                    spec.progress,
                )
                try:
                    output.unlink()
                except OSError as unlink_error:
                    raise WorkflowError("outline generation failed; reason: invalid artifact cannot be replaced") from unlink_error
            else:
                context.log("[studio] outline: reuse existing validated artifact", spec.progress)
                return

        self._checkpoint(project_path, spec.name, "running")
        last_error: OutlineParseError | None = None
        for attempt in range(max_retries + 1):
            attempt_path = output.with_name(f".{output.name}.attempt-{attempt + 1}.json")
            attempt_path.unlink(missing_ok=True)
            outline = None
            try:
                self.backend.generate_artifact(
                    spec.name,
                    inputs,
                    attempt_path,
                    instruction=outline_generation_instruction(retry=attempt > 0),
                    model=model,
                    json_output=True,
                )
                if not attempt_path.is_file() or attempt_path.stat().st_size == 0:
                    raise OutlineParseError("JSON decode error", "response is empty")
                try:
                    raw_response = attempt_path.read_text(encoding="utf-8")
                except (OSError, UnicodeError) as exc:
                    raise WorkflowError("outline generation failed; reason: response artifact is unreadable") from exc
                outline = parse_outline_response(raw_response)
            except OutlineParseError as exc:
                last_error = exc
                context.log(
                    f"[studio] outline: attempt {attempt + 1} failed ({exc})",
                    spec.progress,
                )
                if attempt < max_retries:
                    context.log(f"[studio] outline: retry {attempt + 1}/{max_retries}", spec.progress)
            finally:
                attempt_path.unlink(missing_ok=True)
            if outline is not None:
                _write_text_atomic(output, outline.model_dump_json(indent=2, exclude_none=True) + "\n")
                self._checkpoint(project_path, spec.name, "success")
                return

        self._checkpoint(project_path, spec.name, "failed")
        assert last_error is not None
        raise WorkflowError(f"outline generation failed; reason: {last_error}") from last_error

    def run(
        self,
        project_path: Path,
        context: TaskContext,
        *,
        human_feedback: str | None = None,
        revision_source: Path | None = None,
    ) -> WorkflowResult:
        feedback = human_feedback.strip() if human_feedback is not None else ""
        if bool(feedback) != (revision_source is not None):
            raise WorkflowError("Human revision requires both feedback and an existing chapter candidate")
        if len(feedback) > 20_000:
            raise WorkflowError("Human revision feedback must not exceed 20000 characters")
        project = self.repository.load(project_path)
        api_models = self.api_configuration.load().models if self.api_configuration is not None else ApiModelConfiguration(
            writer=project.writing_model,
            critic=project.review_model,
            evaluator=project.review_model,
            review_context_builder=project.writing_model,
            state_extractor=project.writing_model,
        )
        project = self.repository.save(project.model_copy(update={"status": "writing"}), project_path)
        paths = ProjectPaths(project_path)
        chapter_number = project.current_chapter + 1
        chapter_id = f"chapter-{chapter_number:03d}"
        chapter_plan = project_path / "outline" / f"{chapter_id}-plan.md"
        _backfill_chapter_memories(project_path)
        continuity_context = _write_continuity_context(project_path, chapter_number)
        output_dir, config_path = _select_chapter_run(project_path, chapter_id)
        try:
            self._generate_if_missing(
                context,
                project_path,
                STAGES[0],
                [paths.brief],
                paths.world,
                instruction="建立原创小说世界观。只输出设定文档，不写章节正文，不模仿在世作者。",
                model=api_models.writer,
            )
            self._generate_if_missing(
                context,
                project_path,
                STAGES[1],
                [paths.brief, paths.world],
                paths.characters,
                instruction="建立主要人物档案、目标、知识边界和关系。只输出人物设定。",
                model=api_models.writer,
            )
            self._generate_outline(
                context,
                project_path,
                [paths.brief, paths.world, paths.characters],
                paths.outline,
                model=api_models.writer,
            )
            chapter_plan_inputs = [paths.brief, paths.outline, paths.state]
            if continuity_context is not None:
                chapter_plan_inputs.append(continuity_context)
            self._generate_if_missing(
                context,
                project_path,
                STAGES[3],
                chapter_plan_inputs,
                chapter_plan,
                instruction=f"为 {chapter_id} 生成单章计划，包含目标、场景、冲突、转折和结尾钩子。",
                model=api_models.writer,
            )
            pipeline_brief = chapter_plan
            if continuity_context is not None:
                pipeline_brief = output_dir / "chapter-execution-brief.md"
                _write_text_atomic(
                    pipeline_brief,
                    "# Approved chapter plan\n\n"
                    f"{chapter_plan.read_text(encoding='utf-8').strip()}\n\n"
                    "# Approved cross-chapter continuity context\n\n"
                    f"{continuity_context.read_text(encoding='utf-8').strip()}\n\n"
                    "# Continuity instruction\n\n"
                    "Continue directly from the prior approved chapter. Treat the canonical ChapterState and the "
                    "recent approved prose as binding evidence; preserve small continuity details and do not replay "
                    "already completed events.\n",
                )
            if revision_source is not None:
                resolved_project = project_path.resolve()
                resolved_source = revision_source.resolve()
                if not resolved_source.is_relative_to(resolved_project) or not resolved_source.is_file():
                    raise WorkflowError("Human revision source must be an existing chapter candidate in this project")
                try:
                    candidate_text = resolved_source.read_text(encoding="utf-8")
                except (OSError, UnicodeError) as exc:
                    raise WorkflowError("Human revision source is unreadable") from exc
                if not candidate_text.strip():
                    raise WorkflowError("Human revision source is empty")
                pipeline_brief = output_dir / "human-revision-brief.md"
                _write_text_atomic(
                    pipeline_brief,
                    "# Approved chapter and continuity brief\n\n"
                    f"{(output_dir / 'chapter-execution-brief.md').read_text(encoding='utf-8').strip() if continuity_context is not None else chapter_plan.read_text(encoding='utf-8').strip()}\n\n"
                    "# Human revision feedback\n\n"
                    f"{feedback}\n\n"
                    "# Existing chapter candidate\n\n"
                    f"{candidate_text.strip()}\n\n"
                    "# Revision instruction\n\n"
                    "Revise the existing candidate according to the human feedback while preserving approved canon "
                    "and all unaffected passages. Return a complete chapter, not an explanation.\n",
                )
            if not config_path.is_file():
                _write_yaml_atomic(
                    config_path,
                    self.pipeline_configuration(project, paths, chapter_id, pipeline_brief, output_dir),
                )
            context.checkpoint(STAGES[4].message, STAGES[4].progress)
            self._checkpoint(project_path, "pipeline", "running")
            report = self.backend.run_chapter(config_path, progress=context)
            self._checkpoint(project_path, "pipeline", report.status)
            project = self.repository.save(project.model_copy(update={"status": "review"}), project_path)
            candidate = _latest_polished(output_dir)
            proposed = output_dir / "proposed-state.json"
            return WorkflowResult(
                project_path=project_path,
                chapter_id=chapter_id,
                pipeline_status=report.status,
                report_path=output_dir / "pipeline-report.json",
                candidate_path=candidate,
                proposed_state_path=proposed if proposed.is_file() else None,
            )
        except TaskCancelled:
            self.repository.save(project.model_copy(update={"status": "paused"}), project_path)
            self._checkpoint(project_path, "workflow", "cancelled")
            raise
        except Exception:
            self.repository.save(project.model_copy(update={"status": "error"}), project_path)
            self._checkpoint(project_path, "workflow", "failed")
            raise

    def pipeline_configuration(
        self,
        project: NovelProject,
        paths: ProjectPaths,
        chapter_id: str,
        chapter_plan: Path,
        output_dir: Path,
    ) -> dict[str, object]:
        api_settings = self.api_configuration.load() if self.api_configuration is not None else None
        models = api_settings.models if api_settings is not None else ApiModelConfiguration(
            writer=project.writing_model,
            critic=project.review_model,
            evaluator=project.review_model,
            review_context_builder=project.writing_model,
            state_extractor=project.writing_model,
        )
        cache_enabled = api_settings.cache_enabled if api_settings is not None else project.cache_enabled
        max_revisions = api_settings.max_revisions if api_settings is not None else project.max_revisions
        deep_review_enabled = api_settings.deep_review_enabled if api_settings is not None else False
        return {
            "schema_version": "1.0",
            "project_name": project.title,
            "chapter_id": chapter_id,
            "chapter_brief": str(chapter_plan),
            "state_input": str(paths.state),
            "output_dir": str(output_dir),
            "models": {
                "writer": {"provider": "deepseek", "model": models.writer, "thinking": "off"},
                "critic": {"provider": "deepseek", "model": models.critic, "thinking": "off"},
                "evaluator": {"provider": "deepseek", "model": models.evaluator, "thinking": "adaptive"},
                "review_context_builder": {
                    "provider": "deepseek",
                    "model": models.review_context_builder,
                    "thinking": "off",
                },
                "state_extractor": {
                    "provider": "deepseek",
                    "model": models.state_extractor,
                    "thinking": "on",
                },
            },
            "evaluation_mode": "model",
            "quality_gate_mode": "hybrid",
            "prompt_cache_strategy": "stable_prefix" if cache_enabled else "off",
            "rubric": str(paths.rubric),
            "min_score": 80,
            "max_revisions": max_revisions,
            "review": {
                "adaptive_deep_review": deep_review_enabled,
                "pass_score": 80,
                "rewrite_score": 70,
                "max_rewrite_attempts": max_revisions,
            },
            "review_context": {"enabled": True, "required_for_evaluation": False, "max_retries": 1},
            "commit_state": False,
            "state_output": None,
        }

    def approve_chapter(self, project_path: Path, result: WorkflowResult) -> Path:
        if result.pipeline_status != "success" or result.candidate_path is None:
            detail = ""
            try:
                report = PipelineReport.model_validate_json(result.report_path.read_text(encoding="utf-8"))
                failed = next((stage for stage in reversed(report.stages) if stage.status == "failed"), None)
                if failed is not None and failed.error_message:
                    detail = f" {failed.stage} failed: {failed.error_message}."
            except (OSError, UnicodeError, ValueError):
                pass
            raise WorkflowError(
                "The chapter cannot be approved until the pipeline succeeds."
                f"{detail} Use '重新修改' to retry the failed stage."
            )
        if result.proposed_state_path is None:
            raise WorkflowError("Approved chapter has no validated proposed state")
        project = self.repository.load(project_path)
        state_after = load_chapter_state(result.proposed_state_path)
        chapter_memory = _build_chapter_memory(result, state_after)
        canonical_chapter = project_path / "chapters" / f"{result.chapter_id}.md"
        canonical_chapter.parent.mkdir(parents=True, exist_ok=True)
        temporary = canonical_chapter.with_suffix(".md.tmp")
        shutil.copyfile(result.candidate_path, temporary)
        os.replace(temporary, canonical_chapter)
        write_chapter_state_atomic(state_after, ProjectPaths(project_path).state)
        memory_path = project_path / "states" / "chapter-memories" / f"{result.chapter_id}.json"
        _write_text_atomic(memory_path, chapter_memory.model_dump_json(indent=2) + "\n")
        chapter_number = int(result.chapter_id.rsplit("-", 1)[1])
        self.repository.save(
            project.model_copy(update={"current_chapter": chapter_number, "status": "planning"}),
            project_path,
        )
        self._checkpoint(project_path, "human-approval", "success")
        return canonical_chapter

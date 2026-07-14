from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict

from ..cli import file_task
from ..config import use_runtime_settings
from ..pipeline import PipelineReport, load_pipeline_config, run_pipeline
from ..project.models import NovelProject
from ..project.repository import ProjectError, ProjectPaths, ProjectRepository
from ..state import load_chapter_state, write_chapter_state_atomic
from .controller import TaskContext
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
        with self._runtime_context(writer_model):
            return run_pipeline(config, resume=resume, progress=lambda message: progress.log(message))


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


def _validate_json_artifact(path: Path, kind: str) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"Generated {kind} is not readable strict JSON") from exc
    if not isinstance(payload, dict):
        raise WorkflowError(f"Generated {kind} must be a JSON object")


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
        json_output: bool = False,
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
            json_output=json_output,
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise WorkflowError(f"Stage {spec.name} did not create an artifact")
        if json_output:
            _validate_json_artifact(output, spec.name)
        self._checkpoint(project_path, spec.name, "success")

    def run(self, project_path: Path, context: TaskContext) -> WorkflowResult:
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
            self._generate_if_missing(
                context,
                project_path,
                STAGES[2],
                [paths.brief, paths.world, paths.characters],
                paths.outline,
                instruction="返回严格 JSON 小说总纲，包含主线、卷结构和章节节拍，不写完整正文。",
                model=api_models.writer,
                json_output=True,
            )
            self._generate_if_missing(
                context,
                project_path,
                STAGES[3],
                [paths.brief, paths.outline, paths.state],
                chapter_plan,
                instruction=f"为 {chapter_id} 生成单章计划，包含目标、场景、冲突、转折和结尾钩子。",
                model=api_models.writer,
            )
            if not config_path.is_file():
                _write_yaml_atomic(
                    config_path,
                    self.pipeline_configuration(project, paths, chapter_id, chapter_plan, output_dir),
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
                    "thinking": "off",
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
        canonical_chapter = project_path / "chapters" / f"{result.chapter_id}.md"
        canonical_chapter.parent.mkdir(parents=True, exist_ok=True)
        temporary = canonical_chapter.with_suffix(".md.tmp")
        shutil.copyfile(result.candidate_path, temporary)
        os.replace(temporary, canonical_chapter)
        write_chapter_state_atomic(load_chapter_state(result.proposed_state_path), ProjectPaths(project_path).state)
        chapter_number = int(result.chapter_id.rsplit("-", 1)[1])
        self.repository.save(
            project.model_copy(update={"current_chapter": chapter_number, "status": "planning"}),
            project_path,
        )
        self._checkpoint(project_path, "human-approval", "success")
        return canonical_chapter

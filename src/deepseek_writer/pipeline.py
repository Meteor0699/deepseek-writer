from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .client import DeepSeekWriterError, WriterError, redact_error
from .evaluation import EvaluationError, evaluate_candidates_with_response, load_rubric
from .prompts import (
    PROMPT_PROTOCOL_VERSION,
    PromptRole,
    StablePromptContext,
    StagePayload,
    build_stable_system_prefix,
    build_stage_prompt,
    stable_prefix_sha256,
)
from .review import (
    HybridGateDecision,
    IssueCategory,
    ModelRoleConfig,
    ReviewConfig,
    ReviewEvaluation,
    ReviewIssue,
    StageModelRouting,
    VALID_ISSUE_CATEGORIES,
    decide_hybrid_gate,
    needs_deep_review,
    parse_critique,
)
from .review_context import ReviewContext, ReviewContextConfig, load_review_context
from .schemas import EvaluationReport
from .state import load_chapter_state, write_chapter_state_atomic
from .usage import CacheSummary, CacheTotals, TokenUsage, parse_token_usage, summarize_usage

PIPELINE_SCHEMA_VERSION: Literal["1.0"] = "1.0"
PIPELINE_STATUSES = ("pending", "running", "success", "failed", "skipped", "reused")


class PipelineError(DeepSeekWriterError):
    """Safe pipeline configuration, execution, or resume failure."""


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = PIPELINE_SCHEMA_VERSION
    project_name: str
    chapter_id: str
    chapter_brief: Path
    state_input: Path
    output_dir: Path
    model: str | None = None
    models: dict[str, ModelRoleConfig] | None = None
    stage_model_roles: StageModelRouting = Field(default_factory=StageModelRouting)
    system_prompt_file: Path | None = None
    evaluation_mode: Literal["local", "model"] = "local"
    evaluation_model: str | None = None
    quality_gate_mode: Literal["auto", "score", "structural", "hybrid"] = "auto"
    prompt_cache_strategy: Literal["stable_prefix", "off"] = "stable_prefix"
    rubric: Path
    min_score: float = Field(ge=0, le=100)
    max_revisions: int = Field(default=2, ge=0, le=5)
    review: ReviewConfig | None = None
    review_context: ReviewContextConfig = Field(default_factory=ReviewContextConfig)
    tie_tolerance: float = Field(default=0.01, ge=0, le=1)
    commit_state: bool = False
    state_output: Path | None = None

    @field_validator("project_name", "chapter_id")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def validate_modes_and_state(self) -> PipelineConfig:
        if self.model is not None and not self.model.strip():
            raise ValueError("model must not be blank")
        if self.model is None and not self.models:
            raise ValueError("model or models is required")
        if self.models is not None:
            required_roles = set(self.stage_model_roles.model_dump().values())
            if not self.review_context.enabled:
                required_roles.discard(self.stage_model_roles.build_review_context)
            elif self.review_context.model_role is not None:
                required_roles.discard(self.stage_model_roles.build_review_context)
                required_roles.add(self.review_context.model_role)
            missing = sorted(required_roles - set(self.models))
            if missing:
                raise ValueError(f"models is missing configured roles: {', '.join(missing)}")
        if self.evaluation_mode == "model" and self.evaluation_model is None and self.models is None:
            raise ValueError("evaluation_model is required unless models.evaluator is configured")
        if self.evaluation_mode == "local" and self.evaluation_model is not None:
            raise ValueError("evaluation_model is only valid when evaluation_mode is model")
        if self.commit_state and self.state_output is None:
            raise ValueError("state_output is required when commit_state is true")
        return self

    def effective_review(self) -> ReviewConfig:
        if self.review is not None:
            return self.review
        return ReviewConfig(
            adaptive_deep_review=False,
            pass_score=self.min_score,
            rewrite_score=self.min_score,
            max_rewrite_attempts=self.max_revisions,
        )


class PipelineStageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    status: Literal["pending", "running", "success", "failed", "skipped", "reused"]
    started_at: str | None = None
    finished_at: str | None = None
    output_path: str | None = None
    attempt: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    skip_reason: str | None = None
    model: str | None = None
    role: str | None = None
    provider: str | None = None
    thinking_mode: str | None = None
    api_request_count: int = Field(default=0, ge=0)
    token_usage: TokenUsage | None = None
    usage_origin: Literal["current", "historical"] | None = None
    validation_status: Literal["passed", "failed", "skipped"] | None = None


class StructuralGateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    blocking_reasons: list[str]
    warning_reasons: list[str]


class PipelineEvaluationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation: EvaluationReport | None
    weighted_total: float | None = Field(default=None, ge=0, le=100)
    structural_gate: StructuralGateResult
    evaluation_kind: Literal["local", "quick", "deep_review"] = "local"


class PipelineReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_id: str
    project_name: str
    chapter_id: str
    status: Literal["dry_run", "running", "success", "failed", "quality_gate_failed", "needs_human_review"]
    evaluation_mode: Literal["local", "model"]
    quality_gate_mode: Literal["score", "structural", "hybrid"]
    approval_status: Literal["pending", "ai_gate_passed", "needs_human_review"] = "pending"
    attempts: int
    final_score: float | None = None
    weighted_total: float | None = None
    quality_gate_passed: bool = False
    blocking_reasons: list[str] = Field(default_factory=list)
    prompt_cache_strategy: Literal["stable_prefix", "off"] = "stable_prefix"
    prompt_protocol_version: str = PROMPT_PROTOCOL_VERSION
    writer_stable_prefix_sha256: str | None = None
    evaluator_stable_prefix_sha256: str | None = None
    critic_stable_prefix_sha256: str | None = None
    deep_review_stable_prefix_sha256: str | None = None
    review_context_stable_prefix_sha256: str | None = None
    state_extractor_stable_prefix_sha256: str | None = None
    review_context_status: Literal["disabled", "skipped", "available", "unavailable"] = "disabled"
    review_context_path: str | None = None
    review_context_sha256: str | None = None
    cache_summary: CacheSummary = Field(default_factory=CacheSummary)
    cache_by_role: dict[str, CacheTotals] = Field(default_factory=dict)
    api_request_count: int = Field(default=0, ge=0)
    state_committed: bool = False
    stages: list[PipelineStageResult]
    warnings: list[str]
    created_at: str
    updated_at: str


class CheckpointOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str


class PipelineCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = PIPELINE_SCHEMA_VERSION
    config_hash: str
    input_hashes: dict[str, str]
    pipeline_id: str
    project_name: str
    chapter_id: str
    status: Literal["running", "success", "failed", "quality_gate_failed", "needs_human_review"]
    current_stage: str | None = None
    completed_stages: list[str]
    outputs: dict[str, CheckpointOutput]
    revision: int = 0
    last_score: float | None = None
    gate_results: dict[str, bool]
    gate_details: dict[str, StructuralGateResult] = Field(default_factory=dict)
    state_committed: bool = False
    stages: list[PipelineStageResult]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class PipelineOperations:
    file_task: Callable[..., object]
    evaluate: Callable[..., object]
    extract_state: Callable[..., object]


@dataclass(frozen=True)
class StageActionResult:
    usage: TokenUsage | None
    api_request_count: int


class ReviewContextGenerationError(PipelineError):
    def __init__(self, message: str, *, api_request_count: int) -> None:
        super().__init__(message)
        self.api_request_count = api_request_count


def _aggregate_usage(usages: list[TokenUsage]) -> TokenUsage:
    def total(field: str) -> int | None:
        values = [getattr(usage, field) for usage in usages]
        concrete = [value for value in values if value is not None]
        return sum(concrete) if concrete else None

    return TokenUsage(
        reported=any(usage.reported for usage in usages),
        cache_reported=bool(usages) and all(usage.cache_reported for usage in usages),
        prompt_tokens=total("prompt_tokens"),
        prompt_cache_hit_tokens=total("prompt_cache_hit_tokens"),
        prompt_cache_miss_tokens=total("prompt_cache_miss_tokens"),
        completion_tokens=total("completion_tokens"),
        reasoning_tokens=total("reasoning_tokens"),
        total_tokens=total("total_tokens"),
    )


def _now() -> str:
    return datetime.now(UTC).isoformat()


def resolved_quality_gate_mode(config: PipelineConfig) -> Literal["score", "structural", "hybrid"]:
    if config.quality_gate_mode == "auto":
        return "hybrid" if config.evaluation_mode == "model" else "structural"
    return config.quality_gate_mode


def _has_actionable_evaluation_feedback(report: EvaluationReport | None) -> bool:
    if report is None or report.evaluation_mode != "model":
        return False
    return any(
        candidate.issues or candidate.suggestions or candidate.weaknesses
        for candidate in report.candidates
    )


def model_role(config: PipelineConfig, role: str) -> ModelRoleConfig:
    if config.models is not None:
        return config.models[role]
    if config.model is None:
        raise PipelineError("No legacy model is configured")
    model = config.evaluation_model if role == "evaluator" and config.evaluation_model else config.model
    thinking: Literal["off", "on", "adaptive"] = "adaptive" if role == "evaluator" else "off"
    return ModelRoleConfig(model=model, thinking=thinking)


def stage_model(config: PipelineConfig, stage: str) -> tuple[str, ModelRoleConfig]:
    routes = config.stage_model_roles
    role_by_stage = {
        "draft": routes.draft,
        "critique": routes.critique,
        "rewrite": routes.rewrite,
        "polish": routes.polish,
        "build-review-context": config.review_context.model_role or routes.build_review_context,
        "evaluation": routes.evaluation,
        "deep-review": routes.deep_review,
        "extract-state": routes.extract_state,
    }
    role = role_by_stage[stage]
    return role, model_role(config, role)


def evaluate_structural_gate(text: str, report: EvaluationReport | None) -> StructuralGateResult:
    """Apply deterministic text-safety checks without treating heuristic literary scores as truth."""
    blocking: list[str] = []
    warnings: list[str] = []
    stripped = text.strip()
    compact = "".join(stripped.split())
    if not stripped:
        blocking.append("chapter text is empty")
    elif len(compact) < 120:
        blocking.append("chapter text is below the minimum structural length")

    placeholder_markers = ("todo", "待补充", "此处省略", "待续写")
    lowered = stripped.casefold()
    if any(marker in lowered for marker in placeholder_markers):
        blocking.append("placeholder text detected")

    segments = [segment.strip() for segment in re.split(r"[。！？.!?]+|\r?\n+", stripped) if segment.strip()]
    if len(segments) >= 4:
        duplicate_ratio = 1 - (len(set(segments)) / len(segments))
        if duplicate_ratio >= 0.5:
            blocking.append("severe repeated text detected")

    paired_delimiters = (("(", ")"), ("（", "）"), ("[", "]"), ("【", "】"), ("“", "”"), ("‘", "’"))
    delimiter_mismatch = any(stripped.count(opening) != stripped.count(closing) for opening, closing in paired_delimiters)
    delimiter_mismatch = delimiter_mismatch or stripped.count('"') % 2 == 1
    if delimiter_mismatch:
        blocking.append("severely unbalanced quotation marks or brackets detected")

    high_risk_markers = ("authorization: bearer", "begin private key", "sk-test-secret-key")
    if any(marker in lowered for marker in high_risk_markers):
        blocking.append("high-risk sensitive content detected")

    if report is not None:
        for candidate in report.candidates:
            if any(issue.severity in {"critical", "high"} for issue in candidate.issues):
                blocking.append("evaluation reported a high severity issue")
            if any(score.confidence < 0.5 for score in candidate.scores):
                warnings.append("evaluation contains low-confidence literary dimensions")
        for warning in report.warnings:
            if warning.strip().casefold().startswith("blocking:"):
                blocking.append("evaluation reported a blocking warning")
            else:
                warnings.append(warning)
        warnings.append("local weighted literary scores are heuristic and do not determine structural passage")
    return StructuralGateResult(
        passed=not blocking,
        blocking_reasons=list(dict.fromkeys(blocking)),
        warning_reasons=list(dict.fromkeys(warnings)),
    )


def review_evaluation(report: EvaluationReport) -> ReviewEvaluation:
    if len(report.candidates) != 1:
        raise PipelineError("Pipeline evaluation must return exactly one candidate")
    candidate = report.candidates[0]
    confidences = [score.confidence for score in candidate.scores]
    confidence = sum(confidences) / len(confidences) if confidences else 1.0
    issues = [
        ReviewIssue(
            severity=issue.severity,
            category=cast(
                IssueCategory,
                issue.dimension if issue.dimension in VALID_ISSUE_CATEGORIES else "other",
            ),
            message=issue.message,
        )
        for issue in candidate.issues
    ]
    inconsistent_categories = {
        issue.category
        for issue in issues
        if issue.severity in {"critical", "high"}
    }
    from .review import ConsistencyChecks

    return ReviewEvaluation(
        weighted_total=candidate.weighted_total,
        confidence=confidence,
        issues=issues,
        consistency_checks=ConsistencyChecks(
            character_consistent="character_consistency" not in inconsistent_categories,
            timeline_consistent="logic" not in inconsistent_categories,
            world_state_consistent="world_consistency" not in inconsistent_categories,
            chapter_goal_completed="prompt_fit" not in inconsistent_categories,
        ),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise PipelineError(f"Required pipeline file is missing or unreadable: {path.name}") from exc
    return digest.hexdigest()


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
        raise PipelineError(f"Safe pipeline write failed for {path.name}.") from exc


def _write_json_atomic(path: Path, model: BaseModel) -> None:
    _write_text_atomic(path, json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n")


def _safe_validation_error(kind: str, exc: ValidationError) -> PipelineError:
    error = exc.errors(include_input=False)[0]
    location = ".".join(str(part) for part in error["loc"]) or "root"
    return PipelineError(f"Invalid {kind} at {location}: {error['msg']}")


def _contains_credential_field(value: object) -> bool:
    if isinstance(value, dict):
        forbidden = {"api_key", "apikey", "authorization", "access_token", "secret"}
        for key, nested in value.items():
            normalized = str(key).strip().casefold().replace("-", "_")
            if normalized in forbidden or _contains_credential_field(nested):
                return True
    elif isinstance(value, list):
        return any(_contains_credential_field(item) for item in value)
    return False


def _resolve_path(path: Path, base: Path) -> Path:
    return (path if path.is_absolute() else base / path).resolve()


def _model_environment_name(role: str) -> str:
    return "DEEPSEEK_" + role.upper() + "_MODEL"


def _require_within(path: Path, directory: Path, field: str) -> None:
    try:
        path.relative_to(directory)
    except ValueError as exc:
        raise PipelineError(f"{field} must stay within output_dir") from exc


def load_pipeline_config(path: Path) -> PipelineConfig:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise PipelineError("Pipeline config must use .json, .yaml, or .yml")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PipelineError("Pipeline config is missing or unreadable") from exc
    except UnicodeError as exc:
        raise PipelineError("Pipeline config must use UTF-8 encoding") from exc
    try:
        data = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise PipelineError("Pipeline config is not valid JSON or safe YAML") from exc
    if not isinstance(data, dict):
        raise PipelineError("Pipeline config top level must be an object")
    if _contains_credential_field(data):
        raise PipelineError("Pipeline config must not contain credential fields")
    try:
        config = PipelineConfig.model_validate(data)
    except ValidationError as exc:
        raise _safe_validation_error("pipeline config", exc) from exc

    base = path.parent.resolve()
    resolved = config.model_copy(
        update={
            "chapter_brief": _resolve_path(config.chapter_brief, base),
            "state_input": _resolve_path(config.state_input, base),
            "output_dir": _resolve_path(config.output_dir, base),
            "system_prompt_file": (
                _resolve_path(config.system_prompt_file, base) if config.system_prompt_file is not None else None
            ),
            "rubric": _resolve_path(config.rubric, base),
            "state_output": _resolve_path(config.state_output, base) if config.state_output is not None else None,
            "model": os.getenv("DEEPSEEK_WRITER_MODEL", config.model),
            "evaluation_model": os.getenv("DEEPSEEK_EVALUATOR_MODEL", config.evaluation_model),
            "models": (
                {
                    role: role_config.model_copy(
                        update={"model": os.getenv(_model_environment_name(role), role_config.model)}
                    )
                    for role, role_config in config.models.items()
                }
                if config.models is not None
                else None
            ),
        }
    )
    inputs = [resolved.chapter_brief, resolved.state_input, resolved.rubric]
    if resolved.system_prompt_file is not None:
        inputs.append(resolved.system_prompt_file)
    for input_path in inputs:
        if not input_path.is_file():
            raise PipelineError(f"Required pipeline input is missing: {input_path.name}")
        if input_path == resolved.output_dir or resolved.output_dir in input_path.parents:
            raise PipelineError("output_dir must not contain pipeline input files")
    if resolved.state_output is not None:
        _require_within(resolved.state_output, resolved.output_dir, "state_output")
        if resolved.state_output == resolved.state_input:
            raise PipelineError("state_output must not overwrite state_input")
    if resolved.output_dir.exists() and not resolved.output_dir.is_dir():
        raise PipelineError("output_dir must be a directory")
    try:
        load_chapter_state(resolved.state_input)
        load_rubric(resolved.rubric)
    except (WriterError, EvaluationError) as exc:
        raise PipelineError(redact_error(exc)) from exc
    return resolved


def _config_hash(config: PipelineConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _input_hashes(config: PipelineConfig) -> dict[str, str]:
    paths = {
        "chapter_brief": config.chapter_brief,
        "state_input": config.state_input,
        "rubric": config.rubric,
    }
    if config.system_prompt_file is not None:
        paths["system_prompt_file"] = config.system_prompt_file
    return {name: _sha256(path) for name, path in paths.items()}


def _relative_output(path: Path, output_dir: Path) -> str:
    try:
        return path.resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError as exc:
        raise PipelineError("Pipeline stage output escaped output_dir") from exc


def _safe_stage_error(exc: Exception) -> str:
    if isinstance(exc, (WriterError, EvaluationError, PipelineError)):
        return redact_error(exc)
    return "Unexpected pipeline stage failure."


def _default_operations() -> PipelineOperations:
    from .cli import file_task, run_extract_state

    return PipelineOperations(
        file_task=file_task,
        evaluate=evaluate_candidates_with_response,
        extract_state=run_extract_state,
    )


def _prompt_context(config: PipelineConfig) -> StablePromptContext:
    writing_rules = (
        config.system_prompt_file.read_text(encoding="utf-8")
        if config.system_prompt_file is not None
        else "Preserve approved canon, chapter scope, and supplied constraints."
    )
    return StablePromptContext(
        project_name=config.project_name,
        chapter_id=config.chapter_id,
        writing_rules=writing_rules,
        world_state=load_chapter_state(config.state_input),
    )


def _role_prefixes(config: PipelineConfig, context: StablePromptContext) -> dict[str, str | None]:
    roles = ("writer", "critic", "evaluator", "deep_review", "review_context_builder", "state_extractor")
    if config.prompt_cache_strategy == "off":
        return {role: None for role in roles}
    return {
        role: build_stable_system_prefix(context, role=cast(PromptRole, role))
        for role in roles
    }


def _dry_run_report(config: PipelineConfig) -> PipelineReport:
    created = _now()
    context = _prompt_context(config)
    prefixes = _role_prefixes(config, context)
    writer_prefix = prefixes["writer"]
    evaluator_prefix = prefixes["evaluator"] if config.evaluation_mode == "model" else None
    critic_prefix = prefixes["critic"]
    deep_review_prefix = prefixes["deep_review"] if config.evaluation_mode == "model" else None
    state_extractor_prefix = prefixes["state_extractor"]
    review_context_prefix = prefixes["review_context_builder"] if config.review_context.enabled else None
    review_context_hash = stable_prefix_sha256(review_context_prefix) if review_context_prefix else None
    writer_hash = stable_prefix_sha256(writer_prefix) if writer_prefix else None
    evaluator_hash = stable_prefix_sha256(evaluator_prefix) if evaluator_prefix else None
    stage_routes = config.stage_model_roles.model_dump(by_alias=True)
    if config.review_context.enabled and config.review_context.model_role is not None:
        stage_routes["build-review-context"] = config.review_context.model_role
    elif not config.review_context.enabled:
        stage_routes.pop("build-review-context", None)
    stages = ["draft", "critique"]
    revision_limit = (
        config.effective_review().max_rewrite_attempts
        if resolved_quality_gate_mode(config) == "hybrid"
        else config.max_revisions
    )
    attempts = list(range(1, revision_limit + 1)) if revision_limit else [0]
    for attempt in attempts:
        if attempt:
            stages.append(f"rewrite-attempt-{attempt}")
        stages.append(f"polish-attempt-{attempt}")
        if config.review_context.enabled:
            stages.append(f"review-context-attempt-{attempt}")
        stages.append(f"eval-attempt-{attempt}")
        if config.evaluation_mode == "model" and config.effective_review().adaptive_deep_review:
            stages.append(f"deep-review-attempt-{attempt}-conditional")
        stages.append(f"quality-gate-attempt-{attempt}")
    stages.append("extract-state")
    if config.commit_state:
        stages.append("commit-state")
    api_stages = ["draft", "critique"]
    api_stages.extend(stage for stage in stages if stage.startswith(("rewrite-", "polish-")))
    if config.evaluation_mode == "model":
        api_stages.extend(stage for stage in stages if stage.startswith(("eval-", "deep-review-")))
    api_stages.extend(stage for stage in stages if stage.startswith("review-context-"))
    api_stages.append("extract-state")
    return PipelineReport(
        pipeline_id="dry-run",
        project_name=config.project_name,
        chapter_id=config.chapter_id,
        status="dry_run",
        evaluation_mode=config.evaluation_mode,
        quality_gate_mode=resolved_quality_gate_mode(config),
        prompt_cache_strategy=config.prompt_cache_strategy,
        writer_stable_prefix_sha256=writer_hash,
        evaluator_stable_prefix_sha256=evaluator_hash,
        critic_stable_prefix_sha256=(stable_prefix_sha256(critic_prefix) if critic_prefix else None),
        deep_review_stable_prefix_sha256=(
            stable_prefix_sha256(deep_review_prefix) if deep_review_prefix else None
        ),
        review_context_stable_prefix_sha256=(
            review_context_hash
        ),
        review_context_status="skipped" if config.review_context.enabled else "disabled",
        state_extractor_stable_prefix_sha256=(
            stable_prefix_sha256(state_extractor_prefix) if state_extractor_prefix else None
        ),
        attempts=revision_limit,
        stages=[PipelineStageResult(stage=stage, status="pending") for stage in stages],
        warnings=[
            *[
                f"stage_model.{stage}={role}:{model_role(config, role).model}"
                for stage, role in stage_routes.items()
            ],
            f"quality_gate_mode={resolved_quality_gate_mode(config)}",
            f"prompt_cache_strategy={config.prompt_cache_strategy}",
            f"prompt_protocol_version={PROMPT_PROTOCOL_VERSION}",
            f"writer_stable_prefix_sha256={writer_hash or 'disabled'}",
            *( [f"evaluator_stable_prefix_sha256={evaluator_hash}"] if evaluator_hash else [] ),
            *(
                [f"review_context_stable_prefix_sha256={review_context_hash}"]
                if review_context_hash
                else []
            ),
            *[
                f"{role}_stable_prefix_sha256={stable_prefix_sha256(prefix)}"
                for role, prefix in prefixes.items()
                if prefix is not None
                and role not in {"writer", "evaluator", "review_context_builder"}
            ],
            f"max_revisions={revision_limit}",
            f"quality_gate={config.min_score}",
            f"commit_state={str(config.commit_state).lower()}",
            "potential_api_stages=" + ",".join(api_stages),
        ],
        created_at=created,
        updated_at=created,
    )


class _PipelineRunner:
    def __init__(
        self,
        config: PipelineConfig,
        operations: PipelineOperations,
        *,
        resume: bool,
        progress: Callable[[str], None] | None,
    ) -> None:
        self.config = config
        self.operations = operations
        self.output_dir = config.output_dir
        self.checkpoint_path = self.output_dir / "checkpoint.json"
        self.report_path = self.output_dir / "pipeline-report.json"
        self.progress = progress or (lambda message: None)
        self.system = config.system_prompt_file.read_text(encoding="utf-8") if config.system_prompt_file else None
        self.prompt_context = _prompt_context(config)
        self.prefixes = _role_prefixes(config, self.prompt_context)
        self.writer_prefix = self.prefixes["writer"]
        self.evaluator_prefix = self.prefixes["evaluator"] if config.evaluation_mode == "model" else None
        self.review_context_status: Literal["disabled", "skipped", "available", "unavailable"] = (
            "disabled" if not config.review_context.enabled else "skipped"
        )
        self.review_context_path: Path | None = None
        self.report_stages: list[PipelineStageResult] = []
        self.evaluation_warnings: list[str] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if resume:
            self.checkpoint = self._load_checkpoint()
            self.pipeline_id = self.checkpoint.pipeline_id
            self.created_at = self.checkpoint.created_at
            self.history = [
                stage
                for stage in self.checkpoint.stages
                if stage.error_type is None and stage.status != "skipped"
            ]
        else:
            if self.checkpoint_path.exists() or self.report_path.exists():
                raise PipelineError("Pipeline output already contains a run; use --resume")
            self.pipeline_id = str(uuid.uuid4())
            self.created_at = _now()
            self.history = []
            self.checkpoint = PipelineCheckpoint(
                config_hash=_config_hash(config),
                input_hashes=_input_hashes(config),
                pipeline_id=self.pipeline_id,
                project_name=config.project_name,
                chapter_id=config.chapter_id,
                status="running",
                completed_stages=[],
                outputs={},
                gate_results={},
                gate_details={},
                stages=[],
                created_at=self.created_at,
                updated_at=self.created_at,
            )

    def _load_checkpoint(self) -> PipelineCheckpoint:
        try:
            raw = self.checkpoint_path.read_text(encoding="utf-8-sig")
            checkpoint = PipelineCheckpoint.model_validate_json(raw)
        except OSError as exc:
            raise PipelineError("Resume requires a readable checkpoint.json") from exc
        except (ValidationError, ValueError) as exc:
            raise PipelineError("checkpoint.json is invalid") from exc
        if checkpoint.status in {"success", "quality_gate_failed"}:
            raise PipelineError("Completed pipeline has no resumable stage")
        if checkpoint.status == "needs_human_review":
            has_failed_stage = any(stage.status == "failed" for stage in checkpoint.stages)
            if not has_failed_stage:
                raise PipelineError("Completed pipeline has no resumable stage")
            checkpoint.status = "failed"
        if checkpoint.config_hash != _config_hash(self.config):
            raise PipelineError("Pipeline config changed; resume refused")
        if checkpoint.project_name != self.config.project_name or checkpoint.chapter_id != self.config.chapter_id:
            raise PipelineError("Pipeline identity changed; resume refused")
        if checkpoint.input_hashes != _input_hashes(self.config):
            raise PipelineError("Pipeline input or rubric changed; resume refused")
        for stage, output in checkpoint.outputs.items():
            path = (self.output_dir / output.path).resolve()
            _require_within(path, self.output_dir, f"checkpoint output {stage}")
            if not path.is_file():
                raise PipelineError(f"Completed stage output is missing: {stage}")
            if _sha256(path) != output.sha256:
                raise PipelineError(f"Completed stage output changed: {stage}")
        return checkpoint

    def _report(
        self,
        status: Literal["running", "success", "failed", "quality_gate_failed", "needs_human_review"],
    ) -> PipelineReport:
        warnings = (
            ["Local evaluation is heuristic and requires human review."]
            if self.config.evaluation_mode == "local"
            else ["Model evaluation is subjective and requires human review."]
        )
        warnings.extend(self.evaluation_warnings)
        latest_gate_key = f"quality-gate-attempt-{self.checkpoint.revision}"
        latest_gate = self.checkpoint.gate_details.get(latest_gate_key)
        if latest_gate is not None:
            warnings.extend(latest_gate.warning_reasons)
        usage_records = [
            (stage.token_usage, stage.model, stage.usage_origin)
            for stage in self.report_stages
            if stage.token_usage is not None and stage.model is not None and stage.usage_origin is not None
        ]
        role_summaries = {
            role: summarize_usage(
                [
                    (stage.token_usage, stage.model, stage.usage_origin)
                    for stage in self.report_stages
                    if stage.role == role
                    and stage.token_usage is not None
                    and stage.model is not None
                    and stage.usage_origin is not None
                ]
            ).current
            for role in dict.fromkeys(stage.role for stage in self.report_stages if stage.role is not None)
        }
        return PipelineReport(
            pipeline_id=self.pipeline_id,
            project_name=self.config.project_name,
            chapter_id=self.config.chapter_id,
            status=status,
            evaluation_mode=self.config.evaluation_mode,
            quality_gate_mode=resolved_quality_gate_mode(self.config),
            approval_status=(
                "ai_gate_passed"
                if status == "success"
                else "needs_human_review"
                if status in {"quality_gate_failed", "needs_human_review"}
                else "pending"
            ),
            attempts=self.checkpoint.revision,
            final_score=self.checkpoint.last_score,
            weighted_total=self.checkpoint.last_score,
            quality_gate_passed=self.checkpoint.gate_results.get(latest_gate_key, False),
            blocking_reasons=latest_gate.blocking_reasons if latest_gate is not None else [],
            prompt_cache_strategy=self.config.prompt_cache_strategy,
            writer_stable_prefix_sha256=(stable_prefix_sha256(self.writer_prefix) if self.writer_prefix else None),
            evaluator_stable_prefix_sha256=(
                stable_prefix_sha256(self.evaluator_prefix) if self.evaluator_prefix else None
            ),
            critic_stable_prefix_sha256=(
                stable_prefix_sha256(self.prefixes["critic"]) if self.prefixes["critic"] else None
            ),
            deep_review_stable_prefix_sha256=(
                stable_prefix_sha256(self.prefixes["deep_review"]) if self.prefixes["deep_review"] else None
            ),
            review_context_stable_prefix_sha256=(
                stable_prefix_sha256(self.prefixes["review_context_builder"])
                if self.config.review_context.enabled and self.prefixes["review_context_builder"]
                else None
            ),
            state_extractor_stable_prefix_sha256=(
                stable_prefix_sha256(self.prefixes["state_extractor"])
                if self.prefixes["state_extractor"]
                else None
            ),
            review_context_status=self.review_context_status,
            review_context_path=(
                _relative_output(self.review_context_path, self.output_dir)
                if self.review_context_path is not None and self.review_context_path.is_file()
                else None
            ),
            review_context_sha256=(
                _sha256(self.review_context_path)
                if self.review_context_path is not None and self.review_context_path.is_file()
                else None
            ),
            cache_summary=summarize_usage(usage_records),
            cache_by_role=role_summaries,
            api_request_count=sum(stage.api_request_count for stage in self.report_stages),
            state_committed=self.checkpoint.state_committed,
            stages=self.report_stages,
            warnings=list(dict.fromkeys(warnings)),
            created_at=self.created_at,
            updated_at=_now(),
        )

    def _persist(
        self,
        status: Literal["running", "success", "failed", "quality_gate_failed", "needs_human_review"],
    ) -> None:
        self.checkpoint.status = status
        self.checkpoint.updated_at = _now()
        self.checkpoint.stages = self.history
        _write_json_atomic(self.checkpoint_path, self.checkpoint)
        _write_json_atomic(self.report_path, self._report(status))

    def _reused(self, stage: str, attempt: int | None, output: Path | None) -> bool:
        if stage not in self.checkpoint.completed_stages:
            return False
        historical = next((item for item in reversed(self.history) if item.stage == stage), None)
        result = PipelineStageResult(
            stage=stage,
            status="reused",
            output_path=_relative_output(output, self.output_dir) if output is not None else None,
            attempt=attempt,
            model=historical.model if historical else None,
            role=historical.role if historical else None,
            provider=historical.provider if historical else None,
            thinking_mode=historical.thinking_mode if historical else None,
            api_request_count=0,
            token_usage=historical.token_usage if historical else None,
            usage_origin="historical" if historical and historical.token_usage is not None else None,
            validation_status=historical.validation_status if historical else None,
        )
        self.report_stages.append(result)
        self.progress(f"[pipeline] {stage}: reused")
        return True

    def _run_output_stage(
        self,
        stage: str,
        output: Path,
        action: Callable[[], TokenUsage | StageActionResult | None],
        *,
        attempt: int | None = None,
        model: str | None = None,
        role: str | None = None,
        provider: str | None = None,
        thinking_mode: str | None = None,
    ) -> Path:
        if self._reused(stage, attempt, output):
            return output
        if output.exists():
            retrying_failed_stage = stage not in self.checkpoint.completed_stages and any(
                item.stage == stage and item.status == "failed" for item in self.checkpoint.stages
            )
            if not retrying_failed_stage:
                raise PipelineError(f"Untracked pipeline output already exists: {output.name}")
            try:
                output.unlink()
            except OSError as exc:
                raise PipelineError(f"Failed stage output could not be cleared: {output.name}") from exc
        started = _now()
        self.checkpoint.current_stage = stage
        self.progress(f"[pipeline] {stage}: started")
        try:
            action_result = action()
            if isinstance(action_result, StageActionResult):
                usage = action_result.usage
                request_count = action_result.api_request_count
            else:
                usage = action_result
                request_count = 1 if model is not None else 0
            if not output.is_file():
                raise PipelineError(f"Pipeline stage did not create {output.name}")
        except Exception as exc:
            try:
                output.unlink(missing_ok=True)
            except OSError:
                pass
            result = PipelineStageResult(
                stage=stage,
                status="failed",
                started_at=started,
                finished_at=_now(),
                output_path=_relative_output(output, self.output_dir),
                attempt=attempt,
                error_type=type(exc).__name__,
                error_message=_safe_stage_error(exc),
                model=model,
                role=role,
                provider=provider,
                thinking_mode=thinking_mode,
                api_request_count=(
                    int(getattr(exc, "api_request_count", 1)) if model is not None else 0
                ),
            )
            self.report_stages.append(result)
            self.history.append(result)
            self._persist("failed")
            self.progress(f"[pipeline] {stage}: failed: {result.error_message}")
            raise PipelineError(f"Pipeline stage {stage} failed: {result.error_message}") from exc
        result = PipelineStageResult(
            stage=stage,
            status="success",
            started_at=started,
            finished_at=_now(),
            output_path=_relative_output(output, self.output_dir),
            attempt=attempt,
            model=model,
            role=role,
            provider=provider,
            thinking_mode=thinking_mode,
            api_request_count=request_count,
            token_usage=usage,
            usage_origin="current" if usage is not None else None,
        )
        self.report_stages.append(result)
        self.history.append(result)
        self.checkpoint.completed_stages.append(stage)
        self.checkpoint.outputs[stage] = CheckpointOutput(
            path=_relative_output(output, self.output_dir), sha256=_sha256(output)
        )
        self._persist("running")
        self.progress(f"[pipeline] {stage}: success")
        self._progress_usage(stage, usage)
        return output

    def _record_skipped_stage(self, stage: str, reason: str, *, attempt: int | None = None) -> None:
        now = _now()
        result = PipelineStageResult(
            stage=stage,
            status="skipped",
            started_at=now,
            finished_at=now,
            attempt=attempt,
            skip_reason=reason,
        )
        self.report_stages.append(result)
        self.history.append(result)
        self.progress(f"[pipeline] {stage}: skipped: {reason}")

    def _record_stages_blocked_by_critique(self, reason: str) -> None:
        revision_limit = (
            self.config.effective_review().max_rewrite_attempts
            if resolved_quality_gate_mode(self.config) == "hybrid"
            else self.config.max_revisions
        )
        attempts = list(range(1, revision_limit + 1)) if revision_limit else [0]
        for attempt in attempts:
            if attempt:
                self._record_skipped_stage(f"rewrite-attempt-{attempt}", reason, attempt=attempt)
            self._record_skipped_stage(f"polish-attempt-{attempt}", reason, attempt=attempt)
            if self.config.review_context.enabled:
                self._record_skipped_stage(f"review-context-attempt-{attempt}", reason, attempt=attempt)
            self._record_skipped_stage(f"eval-attempt-{attempt}", reason, attempt=attempt)
            self._record_skipped_stage(f"quality-gate-attempt-{attempt}", reason, attempt=attempt)
        self._record_skipped_stage("extract-state", reason)
        if self.config.commit_state:
            self._record_skipped_stage("commit-state", reason)

    def _progress_usage(self, stage: str, usage: TokenUsage | None) -> None:
        if usage is None or not usage.reported:
            self.progress(f"[pipeline] {stage} usage: not reported")
        elif not usage.cache_reported:
            self.progress(f"[pipeline] {stage} cache usage: not reported")
        else:
            rate = (usage.cache_hit_rate or 0.0) * 100
            self.progress(
                f"[pipeline] {stage} cache: hit={usage.prompt_cache_hit_tokens}, "
                f"miss={usage.prompt_cache_miss_tokens}, rate={rate:.1f}%"
            )

    def _file_task_usage(
        self,
        command: str,
        inputs: list[Path],
        output: Path,
        mode: str,
        instruction: str,
        *,
        stage_input: str,
        critique_input: str = "NONE",
        rubric: str = "NONE",
        output_contract: str,
        json_output: bool = False,
        route_stage: str | None = None,
    ) -> TokenUsage:
        routing_stage = route_stage or command
        role, role_config = stage_model(self.config, routing_stage)
        prefix_role = (
            "critic"
            if routing_stage == "critique"
            else "review_context_builder"
            if routing_stage == "build-review-context"
            else "state_extractor"
            if routing_stage == "extract-state"
            else "writer"
        )
        prefix = self.prefixes[prefix_role]
        if prefix is None:
            result = self.operations.file_task(
                command,
                inputs,
                output,
                mode,
                instruction,
                json_output,
                model=role_config.model,
                system=self.system,
                raise_errors=True,
            )
        else:
            prompt = build_stage_prompt(
                self.prompt_context,
                stage=command,
                stage_payload=StagePayload(
                    chapter_brief=self.config.chapter_brief.read_text(encoding="utf-8"),
                    stage_input=stage_input,
                    critique_input=critique_input,
                    rubric=rubric,
                    output_contract=output_contract,
                ),
                role=cast(PromptRole, prefix_role),
            )
            result = self.operations.file_task(
                command,
                [],
                output,
                mode,
                prompt.user_message,
                json_output,
                model=role_config.model,
                system=prompt.system_message,
                raise_errors=True,
            )
        return parse_token_usage(getattr(result, "response", None))

    def _quality_gate(
        self,
        attempt: int,
        score: float,
        structural: StructuralGateResult,
        evaluation: EvaluationReport | None,
        *,
        attempts_exhausted: bool,
    ) -> bool:
        stage = f"quality-gate-attempt-{attempt}"
        if self._reused(stage, attempt, None):
            return self.checkpoint.gate_results[stage]
        gate_mode = resolved_quality_gate_mode(self.config)
        decision: HybridGateDecision | None = None
        if gate_mode == "hybrid":
            decision = decide_hybrid_gate(
                structural.passed,
                review_evaluation(evaluation) if evaluation is not None else None,
                self.config.effective_review(),
                attempts_exhausted=attempts_exhausted,
            )
            passed = decision.action == "pass"
        else:
            passed = score >= self.config.min_score if gate_mode == "score" else structural.passed
        now = _now()
        result = PipelineStageResult(
            stage=stage,
            status="success" if passed else "failed",
            started_at=now,
            finished_at=now,
            attempt=attempt,
        )
        self.report_stages.append(result)
        self.history.append(result)
        self.checkpoint.completed_stages.append(stage)
        self.checkpoint.gate_results[stage] = passed
        self.checkpoint.gate_details[stage] = structural
        self.checkpoint.last_score = score
        self.checkpoint.revision = attempt
        self._persist("running")
        verdict = "passed" if passed else "failed"
        confidence = "low" if self.config.evaluation_mode == "local" else "model"
        self.progress(f"[pipeline] eval attempt {attempt}: score={score}, confidence={confidence}")
        if gate_mode == "structural":
            self.progress(f"[pipeline] structural quality gate: {verdict}")
            for reason in structural.blocking_reasons:
                self.progress(f"[pipeline] blocking reason: {reason}")
            for warning in structural.warning_reasons:
                self.progress(f"[pipeline] warning: {warning}")
        elif gate_mode == "score":
            self.progress(f"[pipeline] score quality gate: {score} / {self.config.min_score} - {verdict}")
        else:
            assert decision is not None
            self.progress(f"[pipeline] hybrid quality gate: {decision.action}")
            for reason in decision.reasons:
                self.progress(f"[pipeline] gate reason: {reason}")
        return passed

    def _run_review_context(self, polished: Path, attempt: int) -> ReviewContext | None:
        if not self.config.review_context.enabled:
            self.review_context_status = "disabled"
            return None
        chapter_text = polished.read_text(encoding="utf-8")
        preliminary_gate = evaluate_structural_gate(chapter_text, None)
        if not preliminary_gate.passed:
            self.review_context_status = "skipped"
            return None
        stage = f"review-context-attempt-{attempt}"
        output = self.output_dir / f"05-review-context-attempt-{attempt}.json"
        if f"eval-attempt-{attempt}" in self.checkpoint.completed_stages and stage not in self.checkpoint.completed_stages:
            self.review_context_status = "unavailable"
            self.evaluation_warnings.append(
                "Review context was unavailable for the completed evaluation and was not regenerated on resume."
            )
            return None
        role, role_config = stage_model(self.config, "build-review-context")
        source_hash = _sha256(polished)

        def action() -> StageActionResult:
            usages: list[TokenUsage] = []
            last_error: Exception | None = None
            request_count = self.config.review_context.max_retries + 1
            for request_number in range(1, request_count + 1):
                output.unlink(missing_ok=True)
                try:
                    usages.append(
                        self._file_task_usage(
                            "build-review-context",
                            [polished, self.config.state_input, self.config.chapter_brief],
                            output,
                            "non-thinking",
                            (
                                "Extract factual review navigation only. Do not rewrite, score, approve, defend, or "
                                "invent. Return null, empty arrays, or uncertainty for unsupported information."
                            ),
                            stage_input=(
                                f"[SOURCE_TEXT_SHA256]\n{source_hash}\n"
                                "[RELEVANT_CANONICAL_STATE]\n"
                                + json.dumps(
                                    self.prompt_context.world_state.model_dump(mode="json"),
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                )
                                + f"\n[FINAL_CHAPTER_TEXT]\n{chapter_text}"
                            ),
                            output_contract=(
                                "Return only strict ReviewContext JSON. Bind source_text_sha256 to the supplied digest. "
                                "Do not include prose outside JSON or any quality verdict. Requested sections: "
                                + json.dumps(
                                    self.config.review_context.model_dump(
                                        exclude={"enabled", "model_role", "required_for_evaluation", "max_retries"}
                                    ),
                                    sort_keys=True,
                                )
                            ),
                            json_output=True,
                            route_stage="build-review-context",
                        )
                    )
                    load_review_context(
                        output,
                        chapter_id=self.config.chapter_id,
                        source_text_sha256=source_hash,
                        canonical_state=self.prompt_context.world_state,
                    )
                    return StageActionResult(
                        usage=_aggregate_usage(usages),
                        api_request_count=request_number,
                    )
                except Exception as exc:
                    last_error = exc
            output.unlink(missing_ok=True)
            error = ReviewContextGenerationError(
                "Review context generation or validation failed after the configured retry limit.",
                api_request_count=request_count,
            )
            raise error from last_error

        try:
            self._run_output_stage(
                stage,
                output,
                action,
                attempt=attempt,
                model=role_config.model,
                role=role,
                provider=role_config.provider,
                thinking_mode=role_config.thinking,
            )
            context = load_review_context(
                output,
                chapter_id=self.config.chapter_id,
                source_text_sha256=source_hash,
                canonical_state=self.prompt_context.world_state,
            )
        except (PipelineError, ValueError) as exc:
            self.review_context_status = "unavailable"
            self.review_context_path = None
            self.evaluation_warnings.append("Review context unavailable; evaluator must verify the full text directly.")
            if self.report_stages and self.report_stages[-1].stage == stage:
                self.report_stages[-1].status = "failed" if self.config.review_context.required_for_evaluation else "skipped"
                self.report_stages[-1].validation_status = "failed"
            if self.history and self.history[-1].stage == stage:
                if not self.config.review_context.required_for_evaluation:
                    self.history[-1].status = "skipped"
                self.history[-1].validation_status = "failed"
            if self.config.review_context.required_for_evaluation:
                raise PipelineError("Required review context is unavailable") from exc
            self._persist("running")
            return None
        self.review_context_status = "available"
        self.review_context_path = output
        if self.report_stages and self.report_stages[-1].stage == stage:
            self.report_stages[-1].validation_status = "passed"
        if self.history and self.history[-1].stage == stage:
            self.history[-1].validation_status = "passed"
        self._persist("running")
        return context

    def _run_eval(
        self,
        polished: Path,
        attempt: int,
        *,
        deep_review: bool = False,
        review_context: ReviewContext | None = None,
    ) -> tuple[Path, float, StructuralGateResult, EvaluationReport | None]:
        stage_name = "deep-review" if deep_review else "evaluation"
        stage = f"{'deep-review' if deep_review else 'eval'}-attempt-{attempt}"
        output = self.output_dir / f"05-{'deep-review' if deep_review else 'eval'}-attempt-{attempt}.json"
        role, role_config = stage_model(self.config, stage_name)
        score_holder: list[float] = []
        gate_holder: list[StructuralGateResult] = []
        report_holder: list[EvaluationReport | None] = []

        def action() -> TokenUsage | None:
            candidate_path: Path | None = None
            try:
                chapter_text = polished.read_text(encoding="utf-8")
                preliminary_gate = evaluate_structural_gate(chapter_text, None)
                skip_model = (
                    resolved_quality_gate_mode(self.config) == "hybrid"
                    and self.config.effective_review().require_structural_pass
                    and not preliminary_gate.passed
                )
                if not chapter_text.strip() or (skip_model and self.config.evaluation_mode == "model"):
                    score_holder.append(0.0)
                    gate_holder.append(preliminary_gate)
                    report_holder.append(None)
                    _write_json_atomic(
                        output,
                        PipelineEvaluationArtifact(
                            evaluation=None,
                            weighted_total=0.0,
                            structural_gate=preliminary_gate,
                            evaluation_kind="deep_review" if deep_review else "quick",
                        ),
                    )
                    return None
                with tempfile.NamedTemporaryFile(
                    "w",
                    encoding="utf-8",
                    delete=False,
                    dir=self.output_dir,
                    prefix=".pipeline-candidate-",
                    suffix=".jsonl",
                ) as candidate_file:
                    candidate_path = Path(candidate_file.name)
                    candidate_file.write(
                        json.dumps({"id": self.config.chapter_id, "text": chapter_text}, ensure_ascii=False)
                        + "\n"
                    )
                evaluation_kwargs: dict[str, object] = {
                    "mode": self.config.evaluation_mode,
                    "model": role_config.model if self.config.evaluation_mode == "model" else None,
                    "system_prompt": self.prefixes["deep_review" if deep_review else "evaluator"],
                    "thinking_mode": (
                        "thinking" if deep_review or role_config.thinking == "on" else "non-thinking"
                    ),
                }
                if review_context is not None:
                    evaluation_kwargs["review_context"] = review_context.model_dump(mode="json")
                evaluation_result = self.operations.evaluate(
                    candidate_path,
                    self.config.rubric,
                    **evaluation_kwargs,
                )
                if isinstance(evaluation_result, tuple):
                    report, response = evaluation_result
                else:
                    report, response = evaluation_result, None
                if not isinstance(report, EvaluationReport):
                    raise PipelineError("Pipeline evaluation returned an invalid report")
                if len(report.candidates) != 1:
                    raise PipelineError("Pipeline evaluation must return exactly one candidate")
                score = report.candidates[0].weighted_total
                structural_gate = evaluate_structural_gate(chapter_text, report)
                score_holder.append(score)
                gate_holder.append(structural_gate)
                report_holder.append(report)
                self.evaluation_warnings.extend(report.warnings)
                _write_json_atomic(
                    output,
                    PipelineEvaluationArtifact(
                        evaluation=report,
                        weighted_total=score,
                        structural_gate=structural_gate,
                        evaluation_kind=(
                            "deep_review"
                            if deep_review
                            else "quick"
                            if self.config.evaluation_mode == "model"
                            else "local"
                        ),
                    ),
                )
                return parse_token_usage(response) if self.config.evaluation_mode == "model" else None
            finally:
                if candidate_path is not None:
                    candidate_path.unlink(missing_ok=True)

        self._run_output_stage(
            stage,
            output,
            action,
            attempt=attempt,
            model=role_config.model if self.config.evaluation_mode == "model" else None,
            role=role if self.config.evaluation_mode == "model" else None,
            provider=role_config.provider if self.config.evaluation_mode == "model" else None,
            thinking_mode=(
                "on" if deep_review else role_config.thinking
            ) if self.config.evaluation_mode == "model" else None,
        )
        if score_holder and gate_holder:
            score = score_holder[0]
            structural_gate = gate_holder[0]
            report = report_holder[0]
        else:
            try:
                saved = PipelineEvaluationArtifact.model_validate_json(output.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError) as exc:
                raise PipelineError("Reused evaluation output is invalid") from exc
            if saved.weighted_total is None:
                raise PipelineError("Reused evaluation output has no weighted total")
            if saved.evaluation is not None:
                self.evaluation_warnings.extend(saved.evaluation.warnings)
            score = saved.weighted_total
            structural_gate = saved.structural_gate
            report = saved.evaluation
        return output, score, structural_gate, report

    def _commit_state(self, proposed: Path) -> None:
        if not self.config.commit_state:
            return
        state_output = self.config.state_output
        if state_output is None:
            raise PipelineError("state_output is required for commit")
        stage = "commit-state"
        if self._reused(stage, None, state_output):
            self.checkpoint.state_committed = True
            return
        proposed_hash = _sha256(proposed)
        if state_output.is_file() and _sha256(state_output) == proposed_hash:
            result = PipelineStageResult(
                stage=stage,
                status="reused",
                output_path=_relative_output(state_output, self.output_dir),
            )
            self.report_stages.append(result)
            self.history.append(result)
        else:
            started = _now()
            try:
                write_chapter_state_atomic(load_chapter_state(proposed), state_output)
            except Exception as exc:
                result = PipelineStageResult(
                    stage=stage,
                    status="failed",
                    started_at=started,
                    finished_at=_now(),
                    output_path=_relative_output(state_output, self.output_dir),
                    error_type=type(exc).__name__,
                    error_message=_safe_stage_error(exc),
                )
                self.report_stages.append(result)
                self.history.append(result)
                self._persist("failed")
                raise PipelineError(f"Pipeline stage {stage} failed: {result.error_message}") from exc
            result = PipelineStageResult(
                stage=stage,
                status="success",
                started_at=started,
                finished_at=_now(),
                output_path=_relative_output(state_output, self.output_dir),
            )
            self.report_stages.append(result)
            self.history.append(result)
        self.checkpoint.completed_stages.append(stage)
        self.checkpoint.outputs[stage] = CheckpointOutput(
            path=_relative_output(state_output, self.output_dir), sha256=_sha256(state_output)
        )
        self.checkpoint.state_committed = True
        self._persist("running")
        self.progress("[pipeline] commit-state: success")

    def run(self) -> PipelineReport:
        self.progress("[pipeline] START")
        draft_role, draft_model = stage_model(self.config, "draft")
        draft = self.output_dir / "01-draft.md"
        self._run_output_stage(
            "draft",
            draft,
            lambda: self._file_task_usage(
                "fiction-draft",
                [self.config.state_input, self.config.chapter_brief],
                draft,
                "non-thinking",
                "Draft only this chapter from the approved brief and current state. Preserve canon.",
                stage_input="Use the canonical ChapterState from the stable system context.",
                output_contract="Return only the complete chapter prose.",
                route_stage="draft",
            ),
            model=draft_model.model,
            role=draft_role,
            provider=draft_model.provider,
            thinking_mode=draft_model.thinking,
        )
        critic_role, critic_model = stage_model(self.config, "critique")
        critique = self.output_dir / "02-critique.json"

        def critique_action() -> TokenUsage:
            usage = self._file_task_usage(
                "critique",
                [draft, self.config.rubric],
                critique,
                "thinking" if critic_model.thinking in {"on", "adaptive"} else "non-thinking",
                "Return strict JSON findings; do not rewrite or score the chapter.",
                stage_input=draft.read_text(encoding="utf-8"),
                rubric=self.config.rubric.read_text(encoding="utf-8"),
                output_contract="Return the strict CritiqueResult JSON contract; do not issue a pass score.",
                json_output=True,
            )
            try:
                parse_critique(critique.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError) as exc:
                raise PipelineError("Critique output failed strict schema validation") from exc
            return usage

        try:
            self._run_output_stage(
                "critique",
                critique,
                critique_action,
                model=critic_model.model,
                role=critic_role,
                provider=critic_model.provider,
                thinking_mode=critic_model.thinking,
            )
        except PipelineError as exc:
            failed = next(
                (stage for stage in reversed(self.report_stages) if stage.stage == "critique" and stage.status == "failed"),
                None,
            )
            detail = failed.error_message if failed is not None and failed.error_message else _safe_stage_error(exc)
            reason = f"blocked because critique failed: {detail}"
            self._record_stages_blocked_by_critique(reason)
            self.checkpoint.current_stage = "critique"
            self._persist("failed")
            raise

        current = draft
        previous_eval: Path | None = None
        revision_limit = (
            self.config.effective_review().max_rewrite_attempts
            if resolved_quality_gate_mode(self.config) == "hybrid"
            else self.config.max_revisions
        )
        attempts = list(range(1, revision_limit + 1)) if revision_limit else [0]
        gate_passed = False
        feedback_revision_used = False
        for attempt in attempts:
            if attempt:
                rewrite = self.output_dir / f"03-rewrite-attempt-{attempt}.md"
                instructions = [current, critique, self.config.state_input]
                if previous_eval is not None:
                    instructions.append(previous_eval)

                def rewrite_action() -> TokenUsage:
                    return self._file_task_usage(
                        "rewrite",
                        instructions,
                        rewrite,
                        "non-thinking",
                        "Apply critique and evaluation findings while preserving protected canon facts.",
                        stage_input=current.read_text(encoding="utf-8"),
                        critique_input=critique.read_text(encoding="utf-8"),
                        rubric=(previous_eval.read_text(encoding="utf-8") if previous_eval else "NONE"),
                        output_contract="Return only the revised complete chapter prose.",
                    )

                self._run_output_stage(
                    f"rewrite-attempt-{attempt}",
                    rewrite,
                    rewrite_action,
                    attempt=attempt,
                    model=stage_model(self.config, "rewrite")[1].model,
                    role=stage_model(self.config, "rewrite")[0],
                    provider=stage_model(self.config, "rewrite")[1].provider,
                    thinking_mode=stage_model(self.config, "rewrite")[1].thinking,
                )
                current = rewrite
            polished = self.output_dir / f"04-polish-attempt-{attempt}.md"

            def polish_action() -> TokenUsage:
                return self._file_task_usage(
                    "polish",
                    [current],
                    polished,
                    "non-thinking",
                    "Polish with the natural-web-fiction profile without changing canon or plot.",
                    stage_input=current.read_text(encoding="utf-8"),
                    output_contract="Return only polished prose; preserve canon and plot.",
                )

            self._run_output_stage(
                f"polish-attempt-{attempt}",
                polished,
                polish_action,
                attempt=attempt,
                model=stage_model(self.config, "polish")[1].model,
                role=stage_model(self.config, "polish")[0],
                provider=stage_model(self.config, "polish")[1].provider,
                thinking_mode=stage_model(self.config, "polish")[1].thinking,
            )
            try:
                review_context = self._run_review_context(polished, attempt)
            except PipelineError:
                self.checkpoint.current_stage = "build-review-context"
                self._persist("needs_human_review")
                return self._report("needs_human_review")
            try:
                previous_eval, score, structural_gate, evaluation = self._run_eval(
                    polished,
                    attempt,
                    review_context=review_context,
                )
            except PipelineError:
                self.checkpoint.current_stage = "evaluation"
                self._persist("needs_human_review")
                return self._report("needs_human_review")
            review_config = self.config.effective_review()
            if (
                self.config.evaluation_mode == "model"
                and evaluation is not None
                and review_config.adaptive_deep_review
                and review_config.max_deep_reviews_per_attempt
                and needs_deep_review(review_evaluation(evaluation), review_config)
            ):
                try:
                    previous_eval, score, structural_gate, evaluation = self._run_eval(
                        polished,
                        attempt,
                        deep_review=True,
                        review_context=review_context,
                    )
                except PipelineError:
                    self.checkpoint.current_stage = "deep-review"
                    self._persist("needs_human_review")
                    return self._report("needs_human_review")
            current = polished
            gate_passed = self._quality_gate(
                attempt,
                score,
                structural_gate,
                evaluation,
                attempts_exhausted=attempt == attempts[-1],
            )
            actionable_feedback = _has_actionable_evaluation_feedback(evaluation)
            if gate_passed and actionable_feedback and not feedback_revision_used:
                if attempt < attempts[-1]:
                    feedback_revision_used = True
                    gate_passed = False
                    self.progress(
                        "[pipeline] model feedback revision: scheduled once after the passing quality gate"
                    )
                    continue
                warning = (
                    "Model evaluation contains actionable feedback, but the configured rewrite limit leaves no "
                    "additional revision attempt; human review is required."
                )
                self.evaluation_warnings.append(warning)
                self.progress(f"[pipeline] warning: {warning}")
            if gate_passed:
                break

        if not gate_passed:
            self.checkpoint.current_stage = "quality-gate"
            terminal_status: Literal["quality_gate_failed", "needs_human_review"] = (
                "needs_human_review"
                if resolved_quality_gate_mode(self.config) == "hybrid"
                else "quality_gate_failed"
            )
            self._persist(terminal_status)
            return self._report(terminal_status)

        proposed = self.output_dir / "proposed-state.json"
        extractor_role, extractor_model = stage_model(self.config, "extract-state")
        extractor_mode = "thinking"
        def extract_action() -> TokenUsage:
            if self.writer_prefix is None:
                result = self.operations.extract_state(
                    current,
                    self.config.state_input,
                    proposed,
                    model=extractor_model.model,
                    system=self.system,
                    mode=extractor_mode,
                    raise_errors=True,
                )
            else:
                prompt = build_stage_prompt(
                    self.prompt_context,
                    stage="extract-state",
                    stage_payload=StagePayload(
                        chapter_brief=self.config.chapter_brief.read_text(encoding="utf-8"),
                        stage_input=current.read_text(encoding="utf-8"),
                        output_contract="Return only a strict ChapterState JSON object matching the schema.",
                    ),
                    role="state_extractor",
                )
                result = self.operations.extract_state(
                    current,
                    self.config.state_input,
                    proposed,
                    model=extractor_model.model,
                    system=prompt.system_message,
                    user_prompt=prompt.user_message,
                    mode=extractor_mode,
                    raise_errors=True,
                )
            return parse_token_usage(getattr(result, "response", None))

        self._run_output_stage(
            "extract-state",
            proposed,
            extract_action,
            model=extractor_model.model,
            role=extractor_role,
            provider=extractor_model.provider,
            thinking_mode="on",
        )
        self._commit_state(proposed)
        self.checkpoint.current_stage = None
        self._persist("success")
        self.progress("[pipeline] proposed state written")
        report = self._report("success")
        if report.cache_summary.reported:
            self.progress(
                f"[pipeline] cache summary: hit={report.cache_summary.cache_hit_tokens}, "
                f"miss={report.cache_summary.cache_miss_tokens}, "
                f"rate={report.cache_summary.cache_hit_rate * 100:.1f}%"
            )
        else:
            self.progress("[pipeline] cache summary: usage not reported")
        return report


def run_pipeline(
    config: PipelineConfig,
    *,
    dry_run: bool = False,
    resume: bool = False,
    operations: PipelineOperations | None = None,
    progress: Callable[[str], None] | None = None,
) -> PipelineReport:
    if dry_run and resume:
        raise PipelineError("--dry-run and --resume cannot be used together")
    if dry_run:
        return _dry_run_report(config)
    runner = _PipelineRunner(config, operations or _default_operations(), resume=resume, progress=progress)
    return runner.run()

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CharacterProfile(BaseModel):
    """Structured character state with legacy string-profile compatibility."""

    model_config = ConfigDict(extra="forbid", strict=True)

    identity: str | None = None
    personality: list[str] = Field(default_factory=list)
    motivation: str | None = None
    knowledge: list[str] = Field(default_factory=list)
    relationships: dict[str, str] = Field(default_factory=dict)
    current_state: dict[str, str] = Field(default_factory=dict)
    items: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def upgrade_legacy_string(cls, value: object) -> object:
        if isinstance(value, str):
            return {"identity": value}
        return value


class ChapterState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    world_settings: list[str]
    character_profiles: dict[str, CharacterProfile]
    character_relationships: list[str]
    events: list[str]
    timeline: list[str]
    locations: list[str]
    foreshadows: list[str]
    resolved_foreshadows: list[str]
    unresolved_foreshadows: list[str]
    character_goals: dict[str, str]
    character_known_information: dict[str, list[str]]
    character_unknown_information: dict[str, list[str]]
    protected_facts: list[str]
    next_chapter_beats: list[str]


class BatchTask(BaseModel):
    """A single JSONL task accepted by the serial batch runner."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    command: str
    input: str | None = None
    output: str | None = None
    model: str | None = None
    system_prompt_file: str | None = None
    metadata_output: str | None = None
    parameters: dict[str, object] = Field(default_factory=dict)


class BatchTaskResult(BaseModel):
    index: int
    id: str | None = None
    command: str | None = None
    status: Literal["success", "failed", "skipped", "dry_run"]
    output_path: str | None = None
    metadata_path: str | None = None
    error_type: str | None = None
    error_message: str | None = None


class BatchReport(BaseModel):
    total: int
    succeeded: int
    failed: int
    skipped: int
    dry_run: bool
    results: list[BatchTaskResult]


class EvaluationDimension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    weight: float = Field(ge=0)
    normalized_weight: float = Field(default=0, ge=0, le=1)
    min_score: float = 0
    max_score: float = 100
    threshold: float | None = None

    @field_validator("name", "description")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def valid_score_range(self) -> EvaluationDimension:
        if self.min_score >= self.max_score:
            raise ValueError("min_score must be less than max_score")
        if self.threshold is not None and not self.min_score <= self.threshold <= self.max_score:
            raise ValueError("threshold must be within the score range")
        return self


class EvaluationRubric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimensions: list[EvaluationDimension] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_and_normalize_weights(self) -> EvaluationRubric:
        names = [dimension.name for dimension in self.dimensions]
        if len(names) != len(set(names)):
            raise ValueError("dimension names must be unique")
        total = sum(dimension.weight for dimension in self.dimensions)
        if total <= 0:
            raise ValueError("at least one dimension weight must be greater than zero")
        for dimension in self.dimensions:
            dimension.normalized_weight = dimension.weight / total
        return self


class EvaluationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    metadata: dict[str, object] = Field(default_factory=dict)

    @field_validator("id", "text")
    @classmethod
    def non_empty_candidate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class EvaluationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str | None = None
    severity: Literal["low", "medium", "high", "critical"]
    message: str
    evidence: str | None = None


class EvaluationSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str | None = None
    priority: Literal["low", "medium", "high"]
    message: str


class DimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str
    score: float
    normalized_score: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)
    rationale: str
    heuristic: bool


class CandidateEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    scores: list[DimensionScore]
    weighted_total: float = Field(ge=0, le=100)
    strengths: list[str]
    weaknesses: list[str]
    issues: list[EvaluationIssue]
    suggestions: list[EvaluationSuggestion]


class ReviewContextMismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    context_claim: str
    text_evidence: str
    severity: Literal["low", "medium", "high"]


class ReviewContextValidation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    usable: bool
    mismatches: list[ReviewContextMismatch] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_mode: Literal["local_rules", "model"]
    objective_truth: Literal[False] = False
    rubric: EvaluationRubric
    candidates: list[CandidateEvaluation]
    ranking: list[list[str]]
    warnings: list[str]
    review_context_validation: ReviewContextValidation | None = None


class ModelDimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str
    score: float
    confidence: float = Field(ge=0, le=1)
    rationale: str
    heuristic: bool = False


class ModelCandidateEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    scores: list[ModelDimensionScore]
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    issues: list[EvaluationIssue]
    suggestions: list[EvaluationSuggestion]


class ModelEvaluationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[ModelCandidateEvaluation]
    ranking: list[list[str]] | None = None
    review_context_validation: ReviewContextValidation | None = None

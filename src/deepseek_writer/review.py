from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ModelRoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["deepseek"] = "deepseek"
    model: str
    thinking: Literal["off", "on", "adaptive"] = "off"

    @field_validator("model")
    @classmethod
    def nonblank_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model must not be blank")
        return value


class StageModelRouting(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    draft: str = "writer"
    critique: str = "critic"
    rewrite: str = "writer"
    polish: str = "writer"
    build_review_context: str = Field(default="review_context_builder", alias="build-review-context")
    evaluation: str = "evaluator"
    deep_review: str = Field(default="evaluator", alias="deep-review")
    extract_state: str = Field(default="state_extractor", alias="extract-state")


class ReviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adaptive_deep_review: bool = True
    pass_score: float = Field(default=80, ge=0, le=100)
    rewrite_score: float = Field(default=70, ge=0, le=100)
    review_margin: float = Field(default=5, ge=0, le=100)
    confidence_threshold: float = Field(default=0.70, ge=0, le=1)
    max_rewrite_attempts: int = Field(default=2, ge=0, le=5)
    max_deep_reviews_per_attempt: int = Field(default=1, ge=0, le=1)
    require_structural_pass: bool = True
    block_on_critical_issue: bool = True

    @model_validator(mode="after")
    def validate_thresholds(self) -> ReviewConfig:
        if self.rewrite_score > self.pass_score:
            raise ValueError("rewrite_score must not exceed pass_score")
        return self


IssueSeverity = Literal["critical", "high", "medium", "low"]
IssueCategory = Literal[
    "prompt_fit",
    "plot_completeness",
    "character_consistency",
    "world_consistency",
    "logic",
    "pacing",
    "dialogue",
    "prose",
    "emotional_impact",
    "commercial_hook",
    "repetition",
    "format",
    "safety",
    "other",
]
VALID_ISSUE_CATEGORIES = {
    "prompt_fit",
    "plot_completeness",
    "character_consistency",
    "world_consistency",
    "logic",
    "pacing",
    "dialogue",
    "prose",
    "emotional_impact",
    "commercial_hook",
    "repetition",
    "format",
    "safety",
    "other",
}


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: IssueSeverity
    category: IssueCategory
    message: str
    evidence: str | None = None
    reason: str | None = None


class CritiqueIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    severity: IssueSeverity
    category: IssueCategory
    evidence: str
    reason: str
    suggestion: str


class RewritePriority(BaseModel):
    model_config = ConfigDict(extra="forbid")

    priority: int = Field(ge=1)
    issue_ids: list[str]
    instruction: str


class CritiqueResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    strengths: list[str]
    issues: list[CritiqueIssue]
    rewrite_priorities: list[RewritePriority]
    confidence: float = Field(ge=0, le=1)


def parse_critique(text: str) -> CritiqueResult:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("critique response is not strict JSON") from exc
    try:
        return CritiqueResult.model_validate(data)
    except ValidationError as exc:
        raise ValueError("critique response failed schema validation") from exc


class ConsistencyChecks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_consistent: bool
    timeline_consistent: bool
    world_state_consistent: bool
    chapter_goal_completed: bool


class ReviewEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weighted_total: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)
    issues: list[ReviewIssue] = Field(default_factory=list)
    consistency_checks: ConsistencyChecks

    @property
    def has_critical_issue(self) -> bool:
        return any(issue.severity == "critical" for issue in self.issues)

    @property
    def has_high_consistency_issue(self) -> bool:
        inconsistent = not all(self.consistency_checks.model_dump().values())
        return inconsistent or any(
            issue.severity in {"critical", "high"}
            and issue.category in {"character_consistency", "world_consistency", "logic"}
            for issue in self.issues
        )


class HybridGateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["pass", "targeted_rewrite", "full_rewrite", "needs_human_review"]
    reasons: list[str]


def needs_deep_review(evaluation: ReviewEvaluation, config: ReviewConfig) -> bool:
    return (
        evaluation.has_critical_issue
        or evaluation.has_high_consistency_issue
        or abs(evaluation.weighted_total - config.pass_score) <= config.review_margin
        or evaluation.confidence < config.confidence_threshold
    )


def decide_hybrid_gate(
    structural_pass: bool,
    evaluation: ReviewEvaluation | None,
    config: ReviewConfig,
    *,
    attempts_exhausted: bool,
) -> HybridGateDecision:
    if attempts_exhausted and (
        not structural_pass
        or evaluation is None
        or evaluation.has_critical_issue
        or evaluation.weighted_total < config.pass_score
    ):
        return HybridGateDecision(action="needs_human_review", reasons=["rewrite limit reached"])
    if not structural_pass:
        return HybridGateDecision(action="full_rewrite", reasons=["structural gate failed"])
    if evaluation is None:
        return HybridGateDecision(action="needs_human_review", reasons=["model evaluation unavailable"])
    if config.block_on_critical_issue and evaluation.has_critical_issue:
        return HybridGateDecision(action="full_rewrite", reasons=["critical evaluation issue"])
    if evaluation.weighted_total >= config.pass_score:
        return HybridGateDecision(action="pass", reasons=["model score passed"])
    if evaluation.weighted_total >= config.rewrite_score:
        return HybridGateDecision(action="targeted_rewrite", reasons=["score is in the targeted rewrite band"])
    return HybridGateDecision(action="full_rewrite", reasons=["score is below the rewrite threshold"])

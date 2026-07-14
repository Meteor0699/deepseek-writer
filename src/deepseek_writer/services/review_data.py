from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..pipeline import PipelineReport
from ..schemas import EvaluationIssue, EvaluationSuggestion


class ReviewDataError(ValueError):
    pass


class ReviewSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chapter_text: str
    score: float | None
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    critical_issues: list[EvaluationIssue] = Field(default_factory=list)
    high_issues: list[EvaluationIssue] = Field(default_factory=list)
    suggestions: list[EvaluationSuggestion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    approval_status: str


def load_review_snapshot(report_path: Path) -> ReviewSnapshot:
    try:
        report = PipelineReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError, ValueError) as exc:
        raise ReviewDataError("Pipeline report is missing or invalid") from exc
    polished = sorted(report_path.parent.glob("04-polish-attempt-*.md"))
    if not polished:
        failed = next((stage for stage in report.stages if stage.status == "failed" and stage.error_message), None)
        if failed is not None:
            skipped = [
                f"{stage.stage} skipped: {stage.skip_reason}"
                for stage in report.stages
                if stage.status == "skipped" and stage.skip_reason
            ]
            details = [f"{failed.stage} failed: {failed.error_message}", *skipped]
            raise ReviewDataError("; ".join(details))
        raise ReviewDataError("No polished chapter candidate exists")
    try:
        text = polished[-1].read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ReviewDataError("Polished chapter candidate is unreadable") from exc
    evaluations = sorted(report_path.parent.glob("05-eval-attempt-*.json"))
    candidate = None
    if evaluations:
        try:
            payload = json.loads(evaluations[-1].read_text(encoding="utf-8"))
            evaluation = payload.get("evaluation") if isinstance(payload, dict) else None
            candidates = evaluation.get("candidates") if isinstance(evaluation, dict) else None
            if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
                candidate = candidates[0]
        except (OSError, UnicodeError, json.JSONDecodeError):
            candidate = None
    issues: list[EvaluationIssue] = []
    suggestions: list[EvaluationSuggestion] = []
    dimension_scores: dict[str, float] = {}
    if candidate is not None:
        for raw in candidate.get("issues", []):
            try:
                issues.append(EvaluationIssue.model_validate(raw))
            except ValidationError:
                continue
        for raw in candidate.get("suggestions", []):
            try:
                suggestions.append(EvaluationSuggestion.model_validate(raw))
            except ValidationError:
                continue
        for raw in candidate.get("scores", []):
            if isinstance(raw, dict) and isinstance(raw.get("dimension"), str):
                score = raw.get("normalized_score")
                if isinstance(score, int | float):
                    dimension_scores[raw["dimension"]] = float(score)
    return ReviewSnapshot(
        chapter_text=text,
        score=report.weighted_total,
        dimension_scores=dimension_scores,
        critical_issues=[issue for issue in issues if issue.severity == "critical"],
        high_issues=[issue for issue in issues if issue.severity == "high"],
        suggestions=suggestions,
        warnings=report.warnings,
        approval_status=report.approval_status,
    )

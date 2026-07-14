from __future__ import annotations

import pytest
from pydantic import ValidationError

from deepseek_writer.review import (
    ConsistencyChecks,
    HybridGateDecision,
    ReviewConfig,
    ReviewEvaluation,
    ReviewIssue,
    decide_hybrid_gate,
    needs_deep_review,
)


def evaluation(
    score: float,
    *,
    confidence: float = 0.9,
    issues: list[ReviewIssue] | None = None,
    consistent: bool = True,
) -> ReviewEvaluation:
    return ReviewEvaluation(
        weighted_total=score,
        confidence=confidence,
        issues=issues or [],
        consistency_checks=ConsistencyChecks(
            character_consistent=consistent,
            timeline_consistent=True,
            world_state_consistent=True,
            chapter_goal_completed=True,
        ),
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [(85, "pass"), (75, "targeted_rewrite"), (60, "full_rewrite")],
)
def test_hybrid_gate_score_bands(score: float, expected: str) -> None:
    decision = decide_hybrid_gate(True, evaluation(score), ReviewConfig(), attempts_exhausted=False)

    assert decision.action == expected


def test_hybrid_gate_structural_or_critical_issue_blocks() -> None:
    structural = decide_hybrid_gate(False, None, ReviewConfig(), attempts_exhausted=False)
    critical = decide_hybrid_gate(
        True,
        evaluation(99, issues=[ReviewIssue(severity="critical", category="logic", message="conflict")]),
        ReviewConfig(),
        attempts_exhausted=False,
    )

    assert structural.action == "full_rewrite"
    assert critical.action == "full_rewrite"


def test_hybrid_gate_stops_at_human_review_after_attempt_limit() -> None:
    decision = decide_hybrid_gate(True, evaluation(60), ReviewConfig(), attempts_exhausted=True)

    assert decision == HybridGateDecision(action="needs_human_review", reasons=["rewrite limit reached"])


@pytest.mark.parametrize(
    "review",
    [
        evaluation(80),
        evaluation(90, confidence=0.5),
        evaluation(90, issues=[ReviewIssue(severity="critical", category="logic", message="conflict")]),
        evaluation(90, consistent=False),
    ],
)
def test_adaptive_deep_review_triggers(review: ReviewEvaluation) -> None:
    assert needs_deep_review(review, ReviewConfig()) is True


def test_high_score_high_confidence_does_not_trigger_deep_review() -> None:
    assert needs_deep_review(evaluation(90), ReviewConfig()) is False


def test_review_schema_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        evaluation(80, confidence=1.1)

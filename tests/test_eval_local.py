from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.evaluation import EvaluationError, evaluate_candidates, evaluate_local
from deepseek_writer.schemas import EvaluationCandidate, EvaluationRubric


def make_rubric() -> EvaluationRubric:
    return EvaluationRubric.model_validate(
        {
            "dimensions": [
                {
                    "name": "natural_language",
                    "description": "Natural language",
                    "weight": 3,
                    "min_score": 10,
                    "max_score": 20,
                },
                {"name": "novelty", "description": "Novelty", "weight": 1},
            ]
        }
    )


def test_local_evaluation_is_deterministic_bounded_and_weighted() -> None:
    candidates = [EvaluationCandidate(id="a", text="A coherent paragraph with enough detail. " * 4)]
    rubric = make_rubric()

    first = evaluate_local(candidates, rubric)
    second = evaluate_local(candidates, rubric)

    assert first == second
    evaluation = first.candidates[0]
    assert evaluation.scores[0].score == pytest.approx(16.8)
    assert evaluation.scores[0].normalized_score == 68
    assert evaluation.scores[1].normalized_score == 50
    assert evaluation.weighted_total == pytest.approx(63.5)
    assert all(0 <= item.normalized_score <= 100 for item in evaluation.scores)
    assert first.objective_truth is False


def test_local_unreliable_dimensions_are_low_confidence_heuristics() -> None:
    report = evaluate_local([EvaluationCandidate(id="a", text="short")], make_rubric())
    novelty = report.candidates[0].scores[1]
    assert novelty.heuristic is True
    assert novelty.confidence == 0.1
    assert any("human review" in warning.lower() for warning in report.warnings)


def test_local_ties_preserve_input_order_and_report_omits_candidate_text() -> None:
    text = "The exact same candidate text is intentionally used for a deterministic tie."
    candidates = [EvaluationCandidate(id="b", text=text), EvaluationCandidate(id="a", text=text)]
    report = evaluate_local(candidates, make_rubric())
    assert report.ranking == [["b", "a"]]
    assert text not in report.model_dump_json()


def test_local_structural_signals_can_lower_an_assessable_score() -> None:
    rubric = EvaluationRubric.model_validate(
        {"dimensions": [{"name": "logic", "description": "logic", "weight": 1}]}
    )
    clean = EvaluationCandidate(id="clean", text="A complete paragraph. " * 8)
    flagged = EvaluationCandidate(id="flagged", text="TODO (short")
    report = evaluate_local([clean, flagged], rubric)
    assert report.candidates[0].weighted_total > report.candidates[1].weighted_total
    assert report.ranking == [["clean"], ["flagged"]]


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    candidates = tmp_path / "candidates.jsonl"
    rubric = tmp_path / "rubric.json"
    candidates.write_text(json.dumps({"id": "a", "text": "text"}), encoding="utf-8")
    rubric.write_text(
        json.dumps({"dimensions": [{"name": "logic", "description": "logic", "weight": 1}]}), encoding="utf-8"
    )
    return candidates, rubric


def test_local_evaluate_candidates_does_not_read_api_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidates, rubric = write_inputs(tmp_path)
    monkeypatch.setattr(
        "deepseek_writer.evaluation.Settings.from_env",
        lambda: (_ for _ in ()).throw(AssertionError("local mode read API settings")),
    )
    assert evaluate_candidates(candidates, rubric, mode="local", model=None).evaluation_mode == "local_rules"


@pytest.mark.parametrize(
    ("mode", "model", "message"),
    [("model", None, "required"), ("invalid", None, "local or model")],
)
def test_evaluate_candidates_rejects_invalid_mode_combinations(
    tmp_path: Path, mode: str, model: str | None, message: str
) -> None:
    candidates, rubric = write_inputs(tmp_path)
    with pytest.raises(EvaluationError, match=message):
        evaluate_candidates(candidates, rubric, mode=mode, model=model)

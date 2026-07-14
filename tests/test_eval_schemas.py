from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from deepseek_writer.evaluation import EvaluationError, load_candidates, load_rubric
from deepseek_writer.schemas import EvaluationReport


def rubric_data() -> dict[str, object]:
    return {
        "dimensions": [
            {"name": "logic", "description": "Logical consistency", "weight": 2, "min_score": 0, "max_score": 10},
            {"name": "language", "description": "Language quality", "weight": 1, "threshold": 60},
        ]
    }


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
@pytest.mark.parametrize("bom", [False, True])
def test_load_rubric_formats_bom_and_weight_normalization(tmp_path: Path, suffix: str, bom: bool) -> None:
    path = tmp_path / f"rubric{suffix}"
    data = rubric_data()
    text = json.dumps(data) if suffix == ".json" else yaml.safe_dump(data)
    path.write_text(text, encoding="utf-8-sig" if bom else "utf-8")

    rubric = load_rubric(path)

    assert rubric.dimensions[0].weight == 2
    assert rubric.dimensions[0].normalized_weight == pytest.approx(2 / 3)
    assert sum(item.normalized_weight for item in rubric.dimensions) == pytest.approx(1)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"dimensions": []}, "dimensions"),
        ({"dimensions": [{"name": "x", "description": "a", "weight": 1}, {"name": "x", "description": "b", "weight": 1}]}, "unique"),
        ({"dimensions": [{"name": "x", "description": "a", "weight": 0}]}, "greater than zero"),
        ({"dimensions": [{"name": "x", "description": "a", "weight": -1}]}, "greater than or equal"),
        ({"dimensions": [{"name": "x", "description": "a", "weight": 1, "min_score": 5, "max_score": 5}]}, "less than"),
        ({"dimensions": [{"name": "x", "description": "a", "weight": 1, "threshold": 101}]}, "score range"),
        ({"dimensions": [{"name": " ", "description": "a", "weight": 1}]}, "blank"),
    ],
)
def test_invalid_rubric_schema_is_rejected(tmp_path: Path, data: dict[str, object], message: str) -> None:
    path = tmp_path / "rubric.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(EvaluationError, match=message):
        load_rubric(path)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("bad.yaml", "dimensions: [", "invalid YAML"),
        ("scalar.yaml", "- one\n- two", "top level"),
        ("unsafe.yaml", "!!python/object:builtins.str {}", "invalid YAML"),
        ("rubric.txt", "{}", "must use"),
    ],
)
def test_rubric_parser_rejects_invalid_or_unsafe_input(tmp_path: Path, name: str, content: str, message: str) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EvaluationError, match=message):
        load_rubric(path)


def test_load_candidates_validates_jsonl_bom_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "text": "first", "metadata": {"source": "mock"}}),
                json.dumps({"id": "b", "text": "second"}),
            ]
        ),
        encoding="utf-8-sig",
    )
    candidates = load_candidates(path)
    assert [item.id for item in candidates] == ["a", "b"]
    assert candidates[0].metadata == {"source": "mock"}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "empty"),
        ("not json", "line 1"),
        ("[]", "must be an object"),
        (json.dumps({"id": "a", "text": " "}), "blank"),
        (json.dumps({"id": "a", "text": "text", "unknown": 1}), "Extra inputs"),
        ("\n".join([json.dumps({"id": "a", "text": "one"}), json.dumps({"id": "a", "text": "two"})]), "duplicate"),
    ],
)
def test_invalid_candidates_are_rejected(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "candidates.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EvaluationError, match=message):
        load_candidates(path)


def test_report_schema_forbids_objective_truth_true() -> None:
    with pytest.raises(ValidationError):
        EvaluationReport.model_validate(
            {
                "evaluation_mode": "local_rules",
                "objective_truth": True,
                "rubric": rubric_data(),
                "candidates": [],
                "ranking": [],
                "warnings": [],
            }
        )

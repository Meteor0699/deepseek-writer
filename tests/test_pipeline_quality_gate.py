from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.pipeline import load_pipeline_config, run_pipeline
from deepseek_writer.schemas import EvaluationIssue

from pipeline_helpers import MockPipelineOperations, SAFE_CHAPTER_TEXT, base_config, write_config


def configured(tmp_path: Path, **updates: object):
    data = base_config()
    data.update(updates)
    return load_pipeline_config(write_config(tmp_path, data))


def test_local_auto_low_heuristic_score_without_blocker_passes_once(tmp_path: Path) -> None:
    config = configured(tmp_path)
    mock = MockPipelineOperations([52.666667, 52.666667])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert report.quality_gate_mode == "structural"
    assert report.weighted_total == 52.666667
    assert report.quality_gate_passed is True
    assert report.blocking_reasons == []
    assert mock.calls.count("rewrite") == 1
    assert mock.calls.count("eval:local:None") == 1
    assert "extract-state" in mock.calls


def test_local_auto_low_confidence_is_warning_not_blocker(tmp_path: Path) -> None:
    config = configured(tmp_path)
    mock = MockPipelineOperations([52.666667], low_confidence=True)

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert any("low-confidence" in warning for warning in report.warnings)
    assert report.blocking_reasons == []


def test_local_auto_nonblocking_warning_passes(tmp_path: Path) -> None:
    config = configured(tmp_path)
    mock = MockPipelineOperations([40], warnings=["Novelty and platform fit require human review."])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert "Novelty and platform fit require human review." in report.warnings


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "empty"),
        ("短章", "minimum structural length"),
        (SAFE_CHAPTER_TEXT + "TODO", "placeholder"),
        (("重复内容没有推进。\n" * 8), "repeated"),
        (SAFE_CHAPTER_TEXT + "（未闭合", "unbalanced"),
        (SAFE_CHAPTER_TEXT + " Authorization: Bearer token", "high-risk"),
    ],
)
def test_local_auto_structural_blockers_fail_without_state(tmp_path: Path, text: str, reason: str) -> None:
    config = configured(tmp_path, max_revisions=1)
    mock = MockPipelineOperations([52.666667], polished_text=text)

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "quality_gate_failed"
    assert any(reason in item for item in report.blocking_reasons)
    assert "extract-state" not in mock.calls


def test_local_auto_high_severity_issue_blocks(tmp_path: Path) -> None:
    config = configured(tmp_path, max_revisions=1)
    issue = EvaluationIssue(severity="high", message="deterministic structural failure")
    mock = MockPipelineOperations([80], issues=[issue])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "quality_gate_failed"
    assert "evaluation reported a high severity issue" in report.blocking_reasons


def test_blocking_warning_blocks_but_regular_warning_does_not(tmp_path: Path) -> None:
    config = configured(tmp_path, max_revisions=1)
    mock = MockPipelineOperations([80], warnings=["BLOCKING: deterministic unsafe structure", "human review needed"])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "quality_gate_failed"
    assert "evaluation reported a blocking warning" in report.blocking_reasons
    assert "human review needed" in report.warnings


def test_local_explicit_structural_ignores_min_score(tmp_path: Path) -> None:
    config = configured(tmp_path, quality_gate_mode="structural", min_score=100)

    report = run_pipeline(config, operations=MockPipelineOperations([1]).operations())

    assert report.status == "success"
    assert report.weighted_total == 1


def test_local_explicit_score_keeps_score_gate(tmp_path: Path) -> None:
    config = configured(tmp_path, quality_gate_mode="score", max_revisions=1)
    mock = MockPipelineOperations([52.666667])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "quality_gate_failed"
    assert report.quality_gate_mode == "score"
    assert report.blocking_reasons == []
    assert "extract-state" not in mock.calls


def test_model_auto_uses_hybrid_gate(tmp_path: Path) -> None:
    config = configured(
        tmp_path,
        evaluation_mode="model",
        evaluation_model="review-model",
        quality_gate_mode="auto",
        max_revisions=1,
    )

    report = run_pipeline(config, operations=MockPipelineOperations([74.99]).operations())

    assert report.status == "needs_human_review"
    assert report.quality_gate_mode == "hybrid"


def test_model_explicit_structural_obeys_user_choice(tmp_path: Path) -> None:
    config = configured(
        tmp_path,
        evaluation_mode="model",
        evaluation_model="review-model",
        quality_gate_mode="structural",
    )

    report = run_pipeline(config, operations=MockPipelineOperations([1]).operations())

    assert report.status == "success"
    assert report.quality_gate_mode == "structural"


def test_old_config_defaults_to_auto_and_local_structural(tmp_path: Path) -> None:
    data = base_config()
    assert "quality_gate_mode" not in data

    config = load_pipeline_config(write_config(tmp_path, data))

    assert config.quality_gate_mode == "auto"
    report = run_pipeline(config, operations=MockPipelineOperations([52.666667]).operations())
    assert report.status == "success"


def test_gate_details_are_written_to_report_and_checkpoint(tmp_path: Path) -> None:
    config = configured(tmp_path, max_revisions=1)
    mock = MockPipelineOperations([52.666667], polished_text=SAFE_CHAPTER_TEXT + "待续写")

    run_pipeline(config, operations=mock.operations())

    report = json.loads((config.output_dir / "pipeline-report.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((config.output_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert report["quality_gate_mode"] == "structural"
    assert report["weighted_total"] == 52.666667
    assert any("placeholder" in item for item in report["blocking_reasons"])
    assert checkpoint["gate_details"]["quality-gate-attempt-1"]["passed"] is False
    serialized = json.dumps({"report": report, "checkpoint": checkpoint}, ensure_ascii=False)
    assert SAFE_CHAPTER_TEXT not in serialized
    assert "sk-test-secret-key" not in serialized


def test_resume_reuses_structural_gate_result_without_reevaluation(tmp_path: Path) -> None:
    config = configured(tmp_path)
    first = MockPipelineOperations([52.666667], fail_stage="extract-state")
    with pytest.raises(Exception):
        run_pipeline(config, operations=first.operations())
    resumed = MockPipelineOperations([99])

    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert report.status == "success"
    assert report.quality_gate_mode == "structural"
    assert report.weighted_total == 52.666667
    assert resumed.calls == ["extract-state"]

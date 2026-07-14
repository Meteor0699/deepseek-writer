from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepseek_writer import cli
from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline

from pipeline_helpers import MockPipelineOperations, base_config, write_config


def test_pipeline_local_passes_once_in_fixed_order_and_writes_stable_outputs(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    mock = MockPipelineOperations([90])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert report.final_score == 90
    assert report.attempts == 1
    assert report.quality_gate_passed is True
    assert report.state_committed is False
    assert [stage.stage for stage in report.stages] == [
        "draft",
        "critique",
        "rewrite-attempt-1",
        "polish-attempt-1",
        "eval-attempt-1",
        "quality-gate-attempt-1",
        "extract-state",
    ]
    assert mock.calls == ["fiction-draft", "critique", "rewrite", "polish", "eval:local:None", "extract-state"]
    assert (config.output_dir / "01-draft.md").is_file()
    assert (config.output_dir / "03-rewrite-attempt-1.md").is_file()
    assert (config.output_dir / "04-polish-attempt-1.md").is_file()
    assert (config.output_dir / "05-eval-attempt-1.json").is_file()
    assert (config.output_dir / "proposed-state.json").is_file()
    assert (config.output_dir / "pipeline-report.json").is_file()
    assert (config.output_dir / "checkpoint.json").is_file()


def test_pipeline_model_eval_uses_explicit_model_without_switching(tmp_path: Path) -> None:
    data = base_config()
    data.update({"evaluation_mode": "model", "evaluation_model": "review-model", "model": "writer-model"})
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([80])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert "eval:model:review-model" in mock.calls
    assert mock.writer_models == ["writer-model"] * 5


def test_pipeline_revises_until_second_attempt_passes_without_overwriting_first(tmp_path: Path) -> None:
    data = base_config()
    data["quality_gate_mode"] = "score"
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([70, 85])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert report.attempts == 2
    assert report.final_score == 85
    assert (config.output_dir / "03-rewrite-attempt-1.md").is_file()
    assert (config.output_dir / "03-rewrite-attempt-2.md").is_file()
    assert mock.calls.count("rewrite") == 2
    assert mock.calls.count("polish") == 2


def test_pipeline_quality_gate_failure_stops_before_state(tmp_path: Path) -> None:
    data = base_config()
    data["quality_gate_mode"] = "score"
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([70, 74.99])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "quality_gate_failed"
    assert report.quality_gate_passed is False
    assert report.final_score == 74.99
    assert "extract-state" not in mock.calls
    assert not (config.output_dir / "proposed-state.json").exists()
    saved = json.loads((config.output_dir / "pipeline-report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "quality_gate_failed"


def test_pipeline_score_equal_to_threshold_passes(tmp_path: Path) -> None:
    data = base_config()
    data["quality_gate_mode"] = "score"
    config = load_pipeline_config(write_config(tmp_path, data))

    report = run_pipeline(config, operations=MockPipelineOperations([75]).operations())

    assert report.quality_gate_passed is True
    assert report.final_score == config.min_score
    assert config.min_score == 75


def test_pipeline_zero_revisions_polishes_and_evaluates_draft(tmp_path: Path) -> None:
    data = base_config()
    data["max_revisions"] = 0
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([80])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert "rewrite" not in mock.calls
    assert (config.output_dir / "04-polish-attempt-0.md").is_file()
    assert report.attempts == 0


@pytest.mark.parametrize("fail_stage", ["fiction-draft", "rewrite", "polish", "extract-state"])
def test_pipeline_stage_failure_writes_safe_report_and_checkpoint(tmp_path: Path, fail_stage: str) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    mock = MockPipelineOperations([90], fail_stage=fail_stage)

    with pytest.raises(PipelineError):
        run_pipeline(config, operations=mock.operations())

    report_text = (config.output_dir / "pipeline-report.json").read_text(encoding="utf-8")
    checkpoint_text = (config.output_dir / "checkpoint.json").read_text(encoding="utf-8")
    assert '"status": "failed"' in report_text
    assert "sk-test-secret-key" not in report_text + checkpoint_text
    assert "完整章节正文" not in report_text + checkpoint_text
    assert "完整提示词" not in report_text + checkpoint_text
    assert "Traceback" not in report_text + checkpoint_text


@pytest.mark.parametrize("fail_stage", ["critique", "eval"])
def test_review_stage_failure_stops_for_human_review(tmp_path: Path, fail_stage: str) -> None:
    config = load_pipeline_config(write_config(tmp_path))

    report = run_pipeline(config, operations=MockPipelineOperations([90], fail_stage=fail_stage).operations())

    assert report.status == "needs_human_review"
    assert report.approval_status == "needs_human_review"
    report_text = (config.output_dir / "pipeline-report.json").read_text(encoding="utf-8")
    assert "sk-test-secret-key" not in report_text
    assert "Traceback" not in report_text


def test_pipeline_report_contains_paths_not_chapter_body(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    report_text = (config.output_dir / "pipeline-report.json").read_text(encoding="utf-8")

    assert "fiction-draft mock output" not in report_text
    assert "01-draft.md" in report_text
    assert "api_key" not in report_text


def test_pipeline_preserves_safe_evaluation_warnings(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))

    report = run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    assert "mock evaluation" in report.warnings
    saved = json.loads((config.output_dir / "pipeline-report.json").read_text(encoding="utf-8"))
    assert "mock evaluation" in saved["warnings"]


def test_pipeline_cli_reports_progress_and_quality_gate_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    success_config = write_config(tmp_path / "success")
    success_mock = MockPipelineOperations([90])
    monkeypatch.setattr("deepseek_writer.pipeline._default_operations", success_mock.operations)

    success = CliRunner().invoke(cli.app, ["pipeline", "--config", str(success_config)])

    assert success.exit_code == 0
    assert "[pipeline] draft: success" in success.output
    assert "[pipeline] proposed state written" in success.output

    failed_data = base_config()
    failed_data["quality_gate_mode"] = "score"
    failed_config = write_config(tmp_path / "failed", failed_data)
    failed_mock = MockPipelineOperations([1, 2])
    monkeypatch.setattr("deepseek_writer.pipeline._default_operations", failed_mock.operations)

    failed = CliRunner().invoke(cli.app, ["pipeline", "--config", str(failed_config)])

    assert failed.exit_code == 3
    assert "quality gate failed" in failed.output


def test_pipeline_cli_resume_refusal_is_safe(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)

    result = CliRunner().invoke(cli.app, ["pipeline", "--config", str(config_path), "--resume"])

    assert result.exit_code == 2
    assert "Resume requires" in result.output
    assert "fix the reported mismatch" in result.output
    assert "Traceback" not in result.output

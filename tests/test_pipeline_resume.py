from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline

from pipeline_helpers import MockPipelineOperations, base_config, write_config


def failed_at_polish(tmp_path: Path):
    config = load_pipeline_config(write_config(tmp_path))
    first = MockPipelineOperations([90], fail_stage="polish")
    with pytest.raises(PipelineError):
        run_pipeline(config, operations=first.operations())
    return config, first


def test_resume_reuses_successful_stages_and_does_not_repeat_model_calls(tmp_path: Path) -> None:
    config, first = failed_at_polish(tmp_path)
    resumed = MockPipelineOperations([90])

    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert report.status == "success"
    assert [stage.stage for stage in report.stages[:3]] == ["draft", "critique", "rewrite-attempt-1"]
    assert all(stage.status == "reused" for stage in report.stages[:3])
    assert resumed.calls == ["polish", "eval:local:None", "extract-state"]
    assert first.calls == ["fiction-draft", "critique", "rewrite", "polish"]


def test_resume_rejects_config_change(tmp_path: Path) -> None:
    config, _ = failed_at_polish(tmp_path)
    changed = config.model_copy(update={"model": "different-model"})

    with pytest.raises(PipelineError, match="config changed"):
        run_pipeline(changed, resume=True, operations=MockPipelineOperations([90]).operations())


def test_resume_rejects_input_change(tmp_path: Path) -> None:
    config, _ = failed_at_polish(tmp_path)
    config.chapter_brief.write_text("changed brief", encoding="utf-8")

    with pytest.raises(PipelineError, match="input or rubric changed"):
        run_pipeline(config, resume=True, operations=MockPipelineOperations([90]).operations())


@pytest.mark.parametrize("change", ["missing", "tampered"])
def test_resume_rejects_missing_or_changed_completed_output(tmp_path: Path, change: str) -> None:
    config, _ = failed_at_polish(tmp_path)
    draft = config.output_dir / "01-draft.md"
    if change == "missing":
        draft.unlink()
    else:
        draft.write_text("tampered", encoding="utf-8")

    with pytest.raises(PipelineError, match="missing|changed"):
        run_pipeline(config, resume=True, operations=MockPipelineOperations([90]).operations())


def test_resume_rejects_invalid_checkpoint(tmp_path: Path) -> None:
    config, _ = failed_at_polish(tmp_path)
    (config.output_dir / "checkpoint.json").write_text("not json", encoding="utf-8")

    with pytest.raises(PipelineError, match="invalid"):
        run_pipeline(config, resume=True, operations=MockPipelineOperations([90]).operations())


def test_resume_rejects_completed_pipeline(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    run_pipeline(config, operations=MockPipelineOperations([90]).operations())
    resumed = MockPipelineOperations([90])

    with pytest.raises(PipelineError, match="no resumable stage"):
        run_pipeline(config, resume=True, operations=resumed.operations())
    assert resumed.calls == []


def test_resume_recovers_legacy_review_failure_without_polished_candidate(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    with pytest.raises(PipelineError):
        run_pipeline(config, operations=MockPipelineOperations([90], invalid_critique=True).operations())
    checkpoint_path = config.output_dir / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["status"] = "needs_human_review"
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    (config.output_dir / "02-critique.json").write_text("legacy invalid critique", encoding="utf-8")
    resumed = MockPipelineOperations([90])

    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert report.status == "success"
    assert report.stages[0].stage == "draft"
    assert report.stages[0].status == "reused"
    assert resumed.calls[0] == "critique"
    assert "fiction-draft" not in resumed.calls


def test_resume_after_evaluation_failure_reuses_polished_candidate(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    first = MockPipelineOperations([90], fail_stage="eval")
    report = run_pipeline(config, operations=first.operations())
    assert report.status == "needs_human_review"
    resumed = MockPipelineOperations([90])

    completed = run_pipeline(config, resume=True, operations=resumed.operations())

    assert completed.status == "success"
    assert resumed.calls == ["eval:local:None", "extract-state"]
    assert any(stage.stage == "polish-attempt-1" and stage.status == "reused" for stage in completed.stages)


def test_resume_rejects_quality_gate_exhausted_pipeline(tmp_path: Path) -> None:
    data = base_config()
    data["quality_gate_mode"] = "score"
    config = load_pipeline_config(write_config(tmp_path, data))
    run_pipeline(config, operations=MockPipelineOperations([1, 2]).operations())

    with pytest.raises(PipelineError, match="no resumable stage"):
        run_pipeline(config, resume=True, operations=MockPipelineOperations([90]).operations())


def test_resume_rejects_dry_run_combination(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))

    with pytest.raises(PipelineError, match="cannot be used together"):
        run_pipeline(config, dry_run=True, resume=True)


def test_checkpoint_records_hashes_without_sensitive_content(tmp_path: Path) -> None:
    config, _ = failed_at_polish(tmp_path)
    checkpoint_text = (config.output_dir / "checkpoint.json").read_text(encoding="utf-8")
    checkpoint = json.loads(checkpoint_text)

    assert checkpoint["config_hash"]
    assert set(checkpoint["input_hashes"]) == {"chapter_brief", "state_input", "rubric"}
    assert checkpoint["outputs"]["draft"]["sha256"]
    assert "sk-test-secret-key" not in checkpoint_text
    assert "完整章节正文" not in checkpoint_text

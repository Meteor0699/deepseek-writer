from __future__ import annotations

from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline
from deepseek_writer.state import load_chapter_state

from pipeline_helpers import MockPipelineOperations, base_config, valid_state_data, write_config


def test_pipeline_commit_false_only_writes_proposed_state(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))

    report = run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    assert load_chapter_state(config.output_dir / "proposed-state.json").locations == ["旧车站"]
    assert report.state_committed is False
    assert config.state_output is None


def test_pipeline_commit_true_atomically_writes_validated_state(tmp_path: Path) -> None:
    data = base_config()
    data.update({"commit_state": True, "state_output": "run/canon-state.json"})
    config = load_pipeline_config(write_config(tmp_path, data))

    report = run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    assert report.state_committed is True
    assert config.state_output is not None
    profiles = load_chapter_state(config.state_output).character_profiles
    assert {name: profile.identity for name, profile in profiles.items()} == valid_state_data()["character_profiles"]


def test_invalid_extracted_state_never_creates_proposed_or_committed_state(tmp_path: Path) -> None:
    data = base_config()
    data.update({"commit_state": True, "state_output": "run/canon-state.json"})
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([90], invalid_state=True)

    with pytest.raises(PipelineError):
        run_pipeline(config, operations=mock.operations())

    assert not (config.output_dir / "proposed-state.json").exists()
    assert config.state_output is not None
    assert not config.state_output.exists()


def test_commit_write_failure_preserves_existing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = base_config()
    data.update({"commit_state": True, "state_output": "run/canon-state.json"})
    config = load_pipeline_config(write_config(tmp_path, data))
    assert config.state_output is not None
    config.state_output.parent.mkdir(parents=True)
    original = (tmp_path / "state.json").read_bytes()
    config.state_output.write_bytes(original)

    def fail_write(*args: object, **kwargs: object) -> None:
        raise OSError("mock replace failure")

    monkeypatch.setattr("deepseek_writer.pipeline.write_chapter_state_atomic", fail_write)

    with pytest.raises(PipelineError):
        run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    assert config.state_output.read_bytes() == original

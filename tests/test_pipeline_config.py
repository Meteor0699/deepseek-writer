from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from deepseek_writer import cli
from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline

from pipeline_helpers import MockPipelineOperations, base_config, write_config


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
@pytest.mark.parametrize("bom", [False, True])
def test_load_pipeline_config_supports_json_yaml_yml_and_bom(tmp_path: Path, suffix: str, bom: bool) -> None:
    path = write_config(tmp_path, suffix=suffix, bom=bom)

    config = load_pipeline_config(path)

    assert config.project_name == "雾城档案"
    assert config.chapter_brief == (tmp_path / "brief.md").resolve()
    assert config.output_dir == (tmp_path / "run").resolve()


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"unknown": True}, "Extra inputs"),
        ({"chapter_id": " "}, "blank"),
        ({"project_name": ""}, "blank"),
        ({"min_score": -1}, "greater than or equal"),
        ({"min_score": 101}, "less than or equal"),
        ({"max_revisions": -1}, "greater than or equal"),
        ({"max_revisions": 6}, "less than or equal"),
        ({"evaluation_mode": "model", "evaluation_model": None}, "evaluation_model is required"),
        ({"evaluation_mode": "local", "evaluation_model": "model-x"}, "only valid"),
        ({"commit_state": True, "state_output": None}, "state_output is required"),
        ({"api_key": "sk-test-secret-key"}, "credential fields"),
    ],
)
def test_load_pipeline_config_rejects_invalid_schema(
    tmp_path: Path, update: dict[str, object], message: str
) -> None:
    data = base_config()
    data.update(update)
    path = write_config(tmp_path, data)

    with pytest.raises(PipelineError, match=message):
        load_pipeline_config(path)


def test_load_pipeline_config_rejects_missing_required_field_and_input(tmp_path: Path) -> None:
    missing_field = base_config()
    missing_field.pop("chapter_brief")
    path = write_config(tmp_path, missing_field)
    with pytest.raises(PipelineError, match="chapter_brief"):
        load_pipeline_config(path)

    missing_input = base_config()
    missing_input["chapter_brief"] = "missing.md"
    path = write_config(tmp_path, missing_input, suffix=".json")
    with pytest.raises(PipelineError, match="missing"):
        load_pipeline_config(path)


def test_load_pipeline_config_rejects_state_output_escape(tmp_path: Path) -> None:
    data = base_config()
    data.update({"commit_state": True, "state_output": "../canon.json"})
    path = write_config(tmp_path, data)

    with pytest.raises(PipelineError, match="within output_dir"):
        load_pipeline_config(path)


def test_load_pipeline_config_rejects_invalid_state_and_rubric(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    (tmp_path / "state.json").write_text("not json", encoding="utf-8")
    with pytest.raises(PipelineError, match="State JSON parsing failed"):
        load_pipeline_config(path)

    path = write_config(tmp_path)
    (tmp_path / "rubric.yaml").write_text("dimensions: []", encoding="utf-8")
    with pytest.raises(PipelineError, match="invalid rubric"):
        load_pipeline_config(path)


def test_dry_run_validates_plan_without_client_outputs_or_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_config(tmp_path)
    config = load_pipeline_config(config_path)
    operations = MockPipelineOperations([90])
    monkeypatch.setattr(
        "deepseek_writer.pipeline._default_operations",
        lambda: pytest.fail("dry-run constructed pipeline operations"),
    )

    report = run_pipeline(config, dry_run=True, operations=operations.operations())

    assert report.status == "dry_run"
    assert [stage.stage for stage in report.stages] == [
        "draft",
        "critique",
        "rewrite-attempt-1",
        "polish-attempt-1",
        "eval-attempt-1",
        "quality-gate-attempt-1",
        "rewrite-attempt-2",
        "polish-attempt-2",
        "eval-attempt-2",
        "quality-gate-attempt-2",
        "extract-state",
    ]
    assert operations.calls == []
    assert not config.output_dir.exists()


def test_pipeline_cli_dry_run_without_api_key_is_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = write_config(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(
        "deepseek_writer.pipeline._default_operations",
        lambda: pytest.fail("dry-run constructed a client boundary"),
    )

    result = CliRunner().invoke(cli.app, ["pipeline", "--config", str(config_path), "--dry-run"])

    assert result.exit_code == 0
    assert "dry-run plan" in result.output
    assert "extract-state: pending" in result.output
    assert "commit_state=false" in result.output
    assert not (tmp_path / "run").exists()


def test_pipeline_config_rejects_non_object_invalid_and_unsupported_files(tmp_path: Path) -> None:
    for name, text in (("scalar.yaml", "- one\n- two"), ("bad.json", "{"), ("config.txt", "{}")):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(PipelineError):
            load_pipeline_config(path)


def test_config_serialization_never_contains_key(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    config = load_pipeline_config(path)

    serialized = json.dumps(config.model_dump(mode="json"))

    assert "sk-" not in serialized
    assert "api_key" not in serialized

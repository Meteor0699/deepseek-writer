import json

from typer.testing import CliRunner

from deepseek_writer.cli import app


def test_local_eval_cli_writes_unified_non_objective_report(tmp_path, monkeypatch):
    candidates = tmp_path / "items.jsonl"
    rubric = tmp_path / "rubric.json"
    output = tmp_path / "report.json"
    candidates.write_text(json.dumps({"id": "a", "text": "A complete deterministic sample paragraph."}), encoding="utf-8")
    rubric.write_text(
        json.dumps({"dimensions": [{"name": "logic", "description": "Logical consistency", "weight": 2}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "deepseek_writer.evaluation.DeepSeekClient",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("local mode constructed a client")),
    )

    result = CliRunner().invoke(
        app, ["eval", "--input", str(candidates), "--rubric", str(rubric), "--output", str(output)]
    )

    assert result.exit_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["evaluation_mode"] == "local_rules"
    assert report["objective_truth"] is False
    assert "A complete deterministic sample paragraph." not in output.read_text(encoding="utf-8")


def test_eval_cli_rejects_model_parameter_in_local_mode(tmp_path):
    candidates = tmp_path / "items.jsonl"
    rubric = tmp_path / "rubric.json"
    candidates.write_text(json.dumps({"id": "a", "text": "text"}), encoding="utf-8")
    rubric.write_text(
        json.dumps({"dimensions": [{"name": "logic", "description": "logic", "weight": 1}]}), encoding="utf-8"
    )

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "--input",
            str(candidates),
            "--rubric",
            str(rubric),
            "--output",
            str(tmp_path / "out.json"),
            "--model",
            "deepseek-v4-flash",
        ],
    )

    assert result.exit_code != 0
    assert "only valid" in result.output


def test_eval_model_mode_without_key_fails_safely_before_network(tmp_path):
    candidates = tmp_path / "items.jsonl"
    rubric = tmp_path / "rubric.json"
    candidates.write_text(json.dumps({"id": "a", "text": "text"}), encoding="utf-8")
    rubric.write_text(
        json.dumps({"dimensions": [{"name": "logic", "description": "logic", "weight": 1}]}), encoding="utf-8"
    )

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "--input",
            str(candidates),
            "--rubric",
            str(rubric),
            "--output",
            str(tmp_path / "out.json"),
            "--mode",
            "model",
            "--model",
            "deepseek-v4-flash",
        ],
    )

    assert result.exit_code != 0
    assert "DEEPSEEK_API_KEY is not set" in result.output
    assert "Traceback" not in result.output

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from deepseek_writer import cli
from deepseek_writer.config import Settings
from deepseek_writer.state import StateWriteError, load_chapter_state


def valid_state_json() -> str:
    return json.dumps(
        {
            "world_settings": ["沿海小城"],
            "character_profiles": {"林夏": "档案员", "周明": "调查员"},
            "character_relationships": ["林夏与周明是调查搭档"],
            "events": ["车站时钟停止"],
            "timeline": ["第一天夜间"],
            "locations": ["旧车站"],
            "foreshadows": ["停止的时钟"],
            "resolved_foreshadows": [],
            "unresolved_foreshadows": ["停止的时钟"],
            "character_goals": {"林夏": "查明异常"},
            "character_known_information": {"林夏": ["时钟停在十二点"]},
            "character_unknown_information": {"林夏": ["幕后人物身份"]},
            "protected_facts": ["林夏不知道幕后人物身份"],
            "next_chapter_beats": ["核对值班记录"],
        },
        ensure_ascii=False,
    )


def structured_state_json() -> str:
    data = json.loads(valid_state_json())
    data["character_profiles"] = {
        "沈砚": {
            "identity": "城市数据修复员",
            "personality": ["谨慎"],
            "motivation": "查清死亡证明异常",
            "knowledge": ["档案元数据损坏"],
            "relationships": {"林若华": "母亲"},
            "current_state": {"location": "城市档案馆", "condition": "疲惫"},
            "items": ["死亡证明"],
        }
    }
    data["character_relationships"] = []
    data["character_goals"] = {"沈砚": "查清异常"}
    data["character_known_information"] = {"沈砚": ["档案存在损坏"]}
    data["character_unknown_information"] = {"沈砚": ["签名来源"]}
    return json.dumps(data, ensure_ascii=False)


def generation(raw: str) -> cli.GenerationResult:
    return cli.GenerationResult(
        raw,
        SimpleNamespace(usage=None),
        Settings("mock-key", "https://mock.invalid", "deepseek-v4-flash"),
        0.0,
    )


def source_files(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "chapter.md"
    schema = tmp_path / "schema.json"
    source.write_text("章节正文", encoding="utf-8")
    schema.write_text("{}", encoding="utf-8")
    return source, schema


def test_extract_state_validates_then_atomically_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation(valid_state_json()))

    result = CliRunner().invoke(cli.app, ["extract-state", str(source), str(schema), str(output)])

    assert result.exit_code == 0
    assert load_chapter_state(output).locations == ["旧车站"]
    assert not output.with_suffix(".json.metadata.json").exists()


def test_extract_state_keeps_thinking_with_expanded_json_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    captured: list[tuple[str, int, bool]] = []

    def capture_request(*args: object, **kwargs: object) -> cli.GenerationResult:
        captured.append((str(args[2]), int(args[3]), bool(args[7])))
        return generation(valid_state_json())

    monkeypatch.setattr(cli, "request_generation", capture_request)

    result = cli.run_extract_state(source, schema, output, raise_errors=True)

    assert result.text == valid_state_json()
    assert captured == [("thinking", cli.STATE_EXTRACTION_MAX_TOKENS, True)]
    assert cli.STATE_EXTRACTION_MAX_TOKENS == 40960


def test_extract_state_reports_truncated_model_json_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    response = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(finish_reason="length")],
    )
    truncated = cli.GenerationResult(
        '{"world_settings": ["沿海小城"]',
        response,
        Settings("mock-key", "https://mock.invalid", "deepseek-v4-flash"),
        0.0,
    )
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: truncated)

    result = CliRunner().invoke(cli.app, ["extract-state", str(source), str(schema), str(output)])

    assert result.exit_code == 2
    assert "model response was truncated" in result.output
    assert not output.exists()


def test_extract_state_accepts_complex_model_character_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation(structured_state_json()))

    result = CliRunner().invoke(cli.app, ["extract-state", str(source), str(schema), str(output)])

    assert result.exit_code == 0
    profile = load_chapter_state(output).character_profiles["沈砚"]
    assert profile.identity == "城市数据修复员"
    assert profile.current_state == {"location": "城市档案馆", "condition": "疲惫"}
    assert profile.items == ["死亡证明"]


@pytest.mark.parametrize("existing", [False, True])
def test_extract_state_invalid_response_never_creates_or_changes_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    original = (valid_state_json() + "\n").encode()
    if existing:
        output.write_bytes(original)
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation("not json SECRET PROMPT"))

    result = CliRunner().invoke(cli.app, ["extract-state", str(source), str(schema), str(output)])

    assert result.exit_code == 2
    assert "SECRET PROMPT" not in result.output
    assert output.read_bytes() == original if existing else not output.exists()
    assert list(tmp_path.glob(".chapter-state-*.tmp")) == []


def test_extract_state_write_error_is_safe_and_preserves_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    output = tmp_path / "state.json"
    original = (valid_state_json() + "\n").encode()
    output.write_bytes(original)
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation(valid_state_json()))

    def fail_write(*args: object, **kwargs: object) -> None:
        try:
            raise OSError("secret raw response")
        except OSError as exc:
            raise StateWriteError("Safe state write failed.") from exc

    monkeypatch.setattr(cli, "write_chapter_state_atomic", fail_write)

    result = CliRunner().invoke(cli.app, ["extract-state", str(source), str(schema), str(output)])

    assert result.exit_code == 2
    assert "secret raw response" not in result.output
    assert output.read_bytes() == original


def test_batch_extract_state_uses_validation_and_continue_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "command": "extract-state",
                        "input": source.name,
                        "output": "bad-state.json",
                        "parameters": {"schema": schema.name},
                    }
                ),
                json.dumps({"command": "generate", "input": "safe", "output": "later.md"}),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation("invalid raw secret"))

    def fake_invoke(*args: object, **kwargs: object) -> None:
        output = args[3]
        assert isinstance(output, Path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("later", encoding="utf-8")

    monkeypatch.setattr(cli, "invoke", fake_invoke)

    stopped = tmp_path / "stopped"
    stopped_result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(stopped)])
    continued = tmp_path / "continued"
    continued_result = CliRunner().invoke(
        cli.app, ["batch", str(tasks), str(continued), "--continue-on-error"]
    )

    assert stopped_result.exit_code == 1
    assert continued_result.exit_code == 1
    stopped_report = json.loads((stopped / "batch-report.json").read_text(encoding="utf-8"))
    continued_report = json.loads((continued / "batch-report.json").read_text(encoding="utf-8"))
    assert [item["status"] for item in stopped_report["results"]] == ["failed", "skipped"]
    assert [item["status"] for item in continued_report["results"]] == ["failed", "success"]
    assert "invalid raw secret" not in json.dumps(continued_report)
    assert not (continued / "bad-state.json").exists()
    assert (continued / "later.md").read_text(encoding="utf-8") == "later"


def test_batch_extract_state_dry_run_does_not_call_model_or_write_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "command": "extract-state",
                "input": source.name,
                "output": "state.json",
                "parameters": {"schema": schema.name},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "request_generation",
        lambda *args, **kwargs: pytest.fail("model called during dry-run"),
    )
    output_dir = tmp_path / "out"

    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(output_dir), "--dry-run"])

    assert result.exit_code == 0
    assert not (output_dir / "state.json").exists()
    report = json.loads((output_dir / "batch-report.json").read_text(encoding="utf-8"))
    assert report["results"][0]["status"] == "dry_run"


def test_single_and_batch_extract_state_share_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, schema = source_files(tmp_path)
    original_parser = cli.parse_chapter_state
    parsed_responses: list[str] = []

    def tracking_parser(raw_text: str):
        parsed_responses.append(raw_text)
        return original_parser(raw_text)

    monkeypatch.setattr(cli, "parse_chapter_state", tracking_parser)
    monkeypatch.setattr(cli, "request_generation", lambda *args, **kwargs: generation(valid_state_json()))

    single = CliRunner().invoke(
        cli.app,
        ["extract-state", str(source), str(schema), str(tmp_path / "single-state.json")],
    )
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "command": "extract-state",
                "input": source.name,
                "output": "batch-state.json",
                "parameters": {"schema": schema.name},
            }
        ),
        encoding="utf-8",
    )
    batch_output = tmp_path / "batch"
    batch = CliRunner().invoke(cli.app, ["batch", str(tasks), str(batch_output)])

    assert single.exit_code == 0
    assert batch.exit_code == 0
    assert parsed_responses == [valid_state_json(), valid_state_json()]
    assert load_chapter_state(batch_output / "batch-state.json").locations == ["旧车站"]

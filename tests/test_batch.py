from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from deepseek_writer import cli
from deepseek_writer.config import Settings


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


def fake_state_generation(*args: object, **kwargs: object) -> cli.GenerationResult:
    return cli.GenerationResult(
        valid_state_json(),
        SimpleNamespace(usage=None),
        Settings("mock-key", "https://mock.invalid", "deepseek-v4-flash"),
        0.0,
    )


def write_tasks(path: Path, rows: list[dict[str, object]], *, bom: bool = False) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8-sig" if bom else "utf-8")


def read_report(output_dir: Path) -> dict[str, object]:
    return json.loads((output_dir / "batch-report.json").read_text(encoding="utf-8"))


def fixture_files(tmp_path: Path) -> dict[str, str]:
    files = {
        "brief": "brief.md",
        "bible": "bible.md",
        "plan": "plan.md",
        "summary": "summary.md",
        "style": "style.md",
        "draft": "draft.md",
        "rubric": "rubric.md",
        "instructions": "instructions.md",
        "facts": "facts.md",
        "candidate_a": "candidate-a.md",
        "candidate_b": "candidate-b.md",
        "schema": "schema.json",
    }
    for name in files.values():
        (tmp_path / name).write_text(name, encoding="utf-8")
    return files


def fake_invoke(*args: object, **kwargs: object) -> None:
    output = args[3]
    assert isinstance(output, Path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("mock output", encoding="utf-8")
    metadata = kwargs.get("metadata_output")
    if isinstance(metadata, Path):
        metadata.write_text("{}", encoding="utf-8")


def test_batch_dispatches_every_supported_command_with_shared_core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = fixture_files(tmp_path)
    tasks = tmp_path / "tasks.jsonl"
    out = tmp_path / "out"
    write_tasks(
        tasks,
        [
            {"id": "generate", "command": "generate", "input": "write a safe scene", "output": "generate.md"},
            {
                "id": "outline",
                "command": "fiction-outline",
                "input": files["brief"],
                "output": "outline.json",
                "parameters": {"story_bible": files["bible"]},
            },
            {
                "id": "draft",
                "command": "fiction-draft",
                "input": files["bible"],
                "output": "draft-output.md",
                "parameters": {
                    "chapter_plan": files["plan"],
                    "recent_summary": files["summary"],
                    "style_profile": files["style"],
                },
            },
            {
                "id": "critique",
                "command": "critique",
                "input": files["draft"],
                "output": "critique.json",
                "parameters": {"rubric": files["rubric"]},
            },
            {
                "id": "rewrite",
                "command": "rewrite",
                "input": files["draft"],
                "output": "rewrite.md",
                "parameters": {"instructions": files["instructions"], "protected_facts": files["facts"]},
            },
            {
                "id": "polish",
                "command": "polish",
                "input": files["draft"],
                "output": "polish.md",
                "parameters": {"profile": "natural-web-fiction"},
            },
            {
                "id": "compare",
                "command": "compare",
                "output": "compare.json",
                "parameters": {"inputs": [files["candidate_a"], files["candidate_b"]], "rubric": files["rubric"]},
            },
            {
                "id": "state",
                "command": "extract-state",
                "input": files["draft"],
                "output": "state.json",
                "parameters": {"schema": files["schema"]},
            },
        ],
    )
    monkeypatch.setattr(cli, "invoke", fake_invoke)
    monkeypatch.setattr(cli, "request_generation", fake_state_generation)

    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(out), "--continue-on-error"])

    assert result.exit_code == 0
    report = read_report(out)
    assert report["succeeded"] == 8
    assert [item["command"] for item in report["results"]] == [
        "generate",
        "fiction-outline",
        "fiction-draft",
        "critique",
        "rewrite",
        "polish",
        "compare",
        "extract-state",
    ]
    assert all((out / name).is_file() for name in ("generate.md", "outline.json", "state.json"))


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"command": "unknown", "input": "x"}, "unsupported batch command"),
        ({"command": "generate"}, "generate requires"),
        ({"command": "generate", "input": "x", "parameters": {"unexpected": 1}}, "does not accept parameter"),
        ({"command": "generate", "input": "x", "unknown": 1}, "Extra inputs are not permitted"),
    ],
)
def test_batch_rejects_invalid_task_shapes(tmp_path: Path, row: dict[str, object], expected: str) -> None:
    tasks = tmp_path / "tasks.jsonl"
    out = tmp_path / "out"
    write_tasks(tasks, [row])

    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(out)])

    assert result.exit_code == 1
    report = read_report(out)
    assert expected in report["results"][0]["error_message"]


def test_batch_rejects_invalid_jsonl_empty_file_and_accepts_bom(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jsonl"
    empty = tmp_path / "empty.jsonl"
    bom = tmp_path / "bom.jsonl"
    invalid.write_text("not json", encoding="utf-8")
    empty.write_text("\n\n", encoding="utf-8")
    write_tasks(bom, [{"command": "generate", "input": "safe"}], bom=True)

    assert CliRunner().invoke(cli.app, ["batch", str(invalid), str(tmp_path / "invalid-out")]).exit_code != 0
    assert CliRunner().invoke(cli.app, ["batch", str(empty), str(tmp_path / "empty-out")]).exit_code != 0
    result = CliRunner().invoke(cli.app, ["batch", str(bom), str(tmp_path / "bom-out"), "--dry-run"])
    assert result.exit_code == 0
    assert read_report(tmp_path / "bom-out")["results"][0]["status"] == "dry_run"


def test_batch_rejects_duplicate_id_duplicate_output_traversal_and_absolute_output(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.jsonl"
    out = tmp_path / "out"
    write_tasks(
        tasks,
        [
            {"id": "duplicate", "command": "generate", "input": "one", "output": "same.md"},
            {"id": "duplicate", "command": "generate", "input": "two", "output": "other.md"},
            {"id": "third", "command": "generate", "input": "three", "output": "same.md"},
            {"id": "fourth", "command": "generate", "input": "four", "output": "../escape.md"},
            {"id": "fifth", "command": "generate", "input": "five", "output": str(tmp_path / "outside.md")},
        ],
    )

    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(out), "--dry-run"])

    assert result.exit_code == 1
    report = read_report(out)
    assert [item["status"] for item in report["results"]] == ["dry_run", "failed", "failed", "failed", "failed"]
    assert [item["error_type"] for item in report["results"][1:]] == ["BatchTaskError"] * 4


def test_batch_stops_by_default_and_continue_on_error_processes_later_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = tmp_path / "tasks.jsonl"
    write_tasks(
        tasks,
        [
            {"command": "unknown", "input": "bad"},
            {"command": "generate", "input": "good", "output": "good.md"},
        ],
    )
    monkeypatch.setattr(cli, "invoke", fake_invoke)

    stopped_out = tmp_path / "stopped"
    stopped = CliRunner().invoke(cli.app, ["batch", str(tasks), str(stopped_out)])
    assert stopped.exit_code == 1
    assert [item["status"] for item in read_report(stopped_out)["results"]] == ["failed", "skipped"]

    continued_out = tmp_path / "continued"
    continued = CliRunner().invoke(cli.app, ["batch", str(tasks), str(continued_out), "--continue-on-error"])
    assert continued.exit_code == 1
    assert [item["status"] for item in read_report(continued_out)["results"]] == ["failed", "success"]
    assert (continued_out / "good.md").is_file()


def test_batch_dry_run_never_invokes_client_or_writes_text_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = tmp_path / "tasks.jsonl"
    out = tmp_path / "out"
    write_tasks(
        tasks,
        [
            {"command": "generate", "input": "safe", "output": "safe.md"},
            {"command": "generate", "input": "unsafe", "output": "../unsafe.md"},
        ],
    )
    monkeypatch.setattr(cli, "invoke", lambda *args, **kwargs: pytest.fail("client was invoked during dry-run"))

    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(out), "--dry-run"])

    assert result.exit_code == 1
    assert not (out / "safe.md").exists()
    report = read_report(out)
    assert [item["status"] for item in report["results"]] == ["dry_run", "failed"]
    assert report["total"] == 2 and report["failed"] == 1


def test_batch_report_redacts_unexpected_execution_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = tmp_path / "tasks.jsonl"
    out = tmp_path / "out"
    write_tasks(tasks, [{"command": "generate", "input": "完整用户提示词"}])

    def unsafe_invoke(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Authorization: Bearer sk-test-secret-key; 完整用户提示词")

    monkeypatch.setattr(cli, "invoke", unsafe_invoke)
    result = CliRunner().invoke(cli.app, ["batch", str(tasks), str(out)])

    assert result.exit_code == 1
    encoded_report = (out / "batch-report.json").read_text(encoding="utf-8")
    assert "sk-test-secret-key" not in encoded_report
    assert "Authorization: Bearer" not in encoded_report
    assert "完整用户提示词" not in encoded_report

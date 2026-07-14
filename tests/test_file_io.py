import json

from deepseek_writer.cli import write_atomic


def test_atomic_write_creates_parent_and_safe_metadata(tmp_path):
    output = tmp_path / "nested" / "draft.md"
    write_atomic(output, "text", {"api_key": "must-not-be-supplied", "task_type": "test"})
    assert output.read_text(encoding="utf-8") == "text"
    assert json.loads(output.with_suffix(".md.metadata.json").read_text())["task_type"] == "test"

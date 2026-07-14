from typer.testing import CliRunner

from deepseek_writer import cli


def test_fiction_outline_uses_mock_invoke(tmp_path, monkeypatch):
    brief = tmp_path / "brief.md"
    bible = tmp_path / "bible.md"
    output = tmp_path / "outline.json"
    brief.write_text("brief")
    bible.write_text("bible")
    calls = []
    monkeypatch.setattr(cli, "invoke", lambda *args, **kwargs: calls.append(args))
    result = CliRunner().invoke(cli.app, ["fiction-outline", str(brief), str(bible), str(output)])
    assert result.exit_code == 0 and calls[0][0] == "fiction-outline"

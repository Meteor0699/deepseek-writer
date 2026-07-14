from typer.testing import CliRunner

from deepseek_writer.cli import app


def test_help_has_core_commands():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "batch" in result.output and "eval" in result.output


def test_generate_requires_prompt():
    result = CliRunner().invoke(app, ["generate"])
    assert result.exit_code != 0

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import deepseek_writer
from deepseek_writer.app.main import main


def test_packaged_script_can_run_without_package_context() -> None:
    studio_script = Path(deepseek_writer.__file__).parent / "studio.py"

    runpy.run_path(str(studio_script), run_name="packaged_studio_entry")


def test_smoke_mode_exits_before_gui_or_credential_access(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["DeepSeekWriterStudio.exe", "--smoke-test"])

    assert main() == 0

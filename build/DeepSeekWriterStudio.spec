# -*- mode: python ; coding: utf-8 -*-

import os
from pathlib import Path

project_root = Path(SPEC).resolve().parent.parent
executable_name = os.environ.get("DEEPSEEK_WRITER_EXE_NAME", "DeepSeekWriterStudio")

analysis = Analysis(
    [str(project_root / "src" / "deepseek_writer" / "studio.py")],
    pathex=[str(project_root / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "deepseek_writer.app.main",
        "deepseek_writer.app.main_window",
        "deepseek_writer.services.api_configuration",
        "deepseek_writer.services.credentials",
        "deepseek_writer.services.workflow",
        "deepseek_writer.project.repository",
        "docx",
        "keyring",
        "keyring.backends.Windows",
        "lxml.etree",
        "win32ctypes.pywin32",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name=executable_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=executable_name,
)

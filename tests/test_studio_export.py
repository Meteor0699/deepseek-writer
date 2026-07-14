from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest
from docx import Document

from deepseek_writer.services.backup import backup_project, create_project_snapshot
from deepseek_writer.services.exporter import ExportError, export_novel_docx

from studio_helpers import create_studio_project


def test_word_export_contains_cover_toc_and_chapters(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    (project_path / "chapters" / "chapter-001.md").write_text("第一段。\n\n第二段。", encoding="utf-8")
    (project_path / "chapters" / "chapter-002.md").write_text("下一章正文。", encoding="utf-8")

    output = export_novel_docx(repository, project_path, tmp_path / "exports" / "雨夜时钟.docx")

    assert output.is_file()
    document = Document(output)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "雨夜时钟" in text
    assert "目录" in text
    assert "第一段。" in text
    assert "下一章正文。" in text


def test_export_requires_human_approved_chapter(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)

    with pytest.raises(ExportError, match="human-approved"):
        export_novel_docx(repository, project_path, tmp_path / "book.docx")


def test_project_backup_is_readable_zip(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)

    backup = backup_project(repository, project_path, tmp_path / "exports" / "backups")

    assert backup.is_file()
    with ZipFile(backup) as archive:
        assert "project.yaml" in archive.namelist()


def test_project_snapshot_preserves_state_and_configuration(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)

    snapshot = create_project_snapshot(repository, project_path)

    assert (snapshot / "project.yaml").is_file()
    assert (snapshot / "states" / "current.json").is_file()

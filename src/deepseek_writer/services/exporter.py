from __future__ import annotations

import re
from pathlib import Path

from ..project.repository import ProjectRepository


class ExportError(ValueError):
    pass


def _chapter_number(path: Path) -> int:
    match = re.fullmatch(r"chapter-(\d+)\.md", path.name)
    return int(match.group(1)) if match else 0


def export_novel_docx(repository: ProjectRepository, project_path: Path, output: Path) -> Path:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError as exc:
        raise ExportError("Word export requires the desktop dependency group") from exc
    project = repository.load(project_path)
    chapters = sorted(project_path.glob("chapters/chapter-*.md"), key=_chapter_number)
    if not chapters:
        raise ExportError("No human-approved chapters are available for export")
    document = Document()
    title = document.add_heading(project.title, 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph(f"类型：{project.genre}\n目标读者：{project.audience}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()
    document.add_heading("目录", level=1)
    for index, _ in enumerate(chapters, start=1):
        document.add_paragraph(f"第{index}章", style="List Number")
    document.add_page_break()
    for index, chapter in enumerate(chapters, start=1):
        document.add_heading(f"第{index}章", level=1)
        try:
            text = chapter.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ExportError(f"Chapter file is unreadable: {chapter.name}") from exc
        for block in re.split(r"\n\s*\n", text.strip()):
            if block.strip():
                document.add_paragraph(block.strip())
        if index != len(chapters):
            document.add_page_break()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        document.save(str(temporary))
        temporary.replace(output)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ExportError("Could not safely write Word export") from exc
    return output

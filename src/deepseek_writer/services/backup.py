from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from ..project.repository import ProjectRepository


class BackupError(ValueError):
    pass


def backup_project(repository: ProjectRepository, project_path: Path, backup_root: Path) -> Path:
    project = repository.load(project_path)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    backup_root.mkdir(parents=True, exist_ok=True)
    target = backup_root / f"{project.title}-{timestamp}"
    try:
        archive = shutil.make_archive(str(target), "zip", root_dir=project_path)
    except OSError as exc:
        raise BackupError("Could not create project backup") from exc
    return Path(archive)


def create_project_snapshot(repository: ProjectRepository, project_path: Path) -> Path:
    project = repository.load(project_path)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    target = project_path / "backups" / f"snapshot-{timestamp}"
    target.mkdir(parents=True, exist_ok=False)
    candidates = [
        project_path / "project.yaml",
        project_path / "brief.md",
        project_path / "states" / "current.json",
        project_path / "world" / "world.md",
        project_path / "characters" / "characters.md",
        project_path / "outline" / "story-outline.json",
    ]
    try:
        for source in candidates:
            if not source.is_file():
                continue
            relative = source.relative_to(project_path)
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    except OSError as exc:
        raise BackupError(f"Could not create snapshot for {project.title}") from exc
    return target

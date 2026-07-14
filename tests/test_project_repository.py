from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from deepseek_writer.project.repository import PROJECT_DIRECTORIES, ProjectError, ProjectRepository
from deepseek_writer.state import load_chapter_state


def test_create_project_builds_safe_complete_layout(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects")

    project, paths = repository.create("雨夜:时钟", "调查停止的时钟", genre="悬疑")

    assert paths.root.name == "雨夜_时钟"
    assert project.title == "雨夜:时钟"
    assert all((paths.root / name).is_dir() for name in PROJECT_DIRECTORIES)
    assert paths.config.is_file()
    assert paths.brief.is_file()
    assert load_chapter_state(paths.state).events == []
    assert "api_key" not in paths.config.read_text(encoding="utf-8").lower()


def test_save_load_and_list_project(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects")
    project, paths = repository.create("项目甲", "故事创意")

    updated = repository.save(project.model_copy(update={"status": "writing", "current_chapter": 2}), paths.root)
    loaded = repository.load(paths.root)

    assert loaded == updated
    summaries = repository.list_projects()
    assert [(item.title, item.current_chapter) for item in summaries] == [("项目甲", 2)]


def test_duplicate_or_external_project_path_is_rejected(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects")
    repository.create("项目甲", "故事创意")

    with pytest.raises(ProjectError, match="already exists"):
        repository.create("项目甲", "另一个创意")
    with pytest.raises(ProjectError, match="inside"):
        repository.load(tmp_path / "outside")


def test_invalid_project_yaml_is_rejected(tmp_path: Path) -> None:
    repository = ProjectRepository(tmp_path / "projects")
    _, paths = repository.create("项目甲", "故事创意")
    paths.config.write_text(yaml.safe_dump({"title": "missing fields"}), encoding="utf-8")

    with pytest.raises(ProjectError, match="schema"):
        repository.load(paths.root)

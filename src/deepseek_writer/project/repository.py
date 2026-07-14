from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from ..schemas import ChapterState
from ..state import write_chapter_state_atomic
from .models import NovelProject, ProjectSummary, utc_now


class ProjectError(ValueError):
    """Safe project creation, loading, or persistence failure."""


PROJECT_DIRECTORIES = (
    "characters",
    "world",
    "outline",
    "chapters",
    "states",
    "evaluations",
    "tasks",
    "backups",
)
WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "project.yaml"

    @property
    def brief(self) -> Path:
        return self.root / "brief.md"

    @property
    def world(self) -> Path:
        return self.root / "world" / "world.md"

    @property
    def characters(self) -> Path:
        return self.root / "characters" / "characters.md"

    @property
    def outline(self) -> Path:
        return self.root / "outline" / "story-outline.json"

    @property
    def state(self) -> Path:
        return self.root / "states" / "current.json"

    @property
    def rubric(self) -> Path:
        return self.root / "evaluation-rubric.yaml"

    @property
    def style_profile(self) -> Path:
        return self.root / "style-profile.md"


def _empty_state() -> ChapterState:
    return ChapterState(
        world_settings=[],
        character_profiles={},
        character_relationships=[],
        events=[],
        timeline=[],
        locations=[],
        foreshadows=[],
        resolved_foreshadows=[],
        unresolved_foreshadows=[],
        character_goals={},
        character_known_information={},
        character_unknown_information={},
        protected_facts=[],
        next_chapter_beats=[],
    )


def safe_project_directory_name(title: str) -> str:
    candidate = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title.strip()).rstrip(" .")
    if not candidate:
        raise ProjectError("Project title does not contain a usable directory name")
    if candidate.upper() in WINDOWS_RESERVED:
        candidate = f"_{candidate}"
    return candidate[:80]


def _write_text_atomic(path: Path, text: str) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise ProjectError(f"Could not safely write {path.name}") from exc


class ProjectRepository:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _require_managed(self, path: Path) -> Path:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ProjectError("Project path must stay inside the configured projects directory") from exc
        return resolved

    def create(
        self,
        title: str,
        premise: str,
        *,
        genre: str = "未分类",
        audience: str = "通用",
        target_words: int = 200_000,
    ) -> tuple[NovelProject, ProjectPaths]:
        directory = self._require_managed(self.root / safe_project_directory_name(title))
        if directory.exists():
            raise ProjectError("A project with this title already exists")
        project = NovelProject(
            project_id=str(uuid.uuid4()),
            title=title,
            premise=premise,
            genre=genre,
            audience=audience,
            target_words=target_words,
        )
        paths = ProjectPaths(directory)
        try:
            directory.mkdir(parents=False)
            for name in PROJECT_DIRECTORIES:
                (directory / name).mkdir()
            self.save(project, directory)
            _write_text_atomic(
                paths.brief,
                f"# {project.title}\n\n## 创意\n\n{project.premise}\n\n## 类型\n\n{project.genre}\n",
            )
            _write_text_atomic(paths.style_profile, "自然、清晰、节奏稳定；不得模仿特定在世作者。\n")
            _write_text_atomic(
                paths.rubric,
                yaml.safe_dump(
                    {
                        "dimensions": [
                            {"name": "prompt_fit", "description": "题意符合度", "weight": 2},
                            {"name": "plot_completeness", "description": "情节完整度", "weight": 2},
                            {"name": "character_consistency", "description": "人物一致性", "weight": 2},
                            {"name": "logic", "description": "逻辑一致性", "weight": 2},
                            {"name": "pacing", "description": "节奏", "weight": 1},
                            {"name": "prose", "description": "语言自然度", "weight": 1},
                        ]
                    },
                    allow_unicode=True,
                    sort_keys=False,
                ),
            )
            write_chapter_state_atomic(_empty_state(), paths.state)
        except Exception:
            if directory.exists() and not any(directory.iterdir()):
                directory.rmdir()
            raise
        return project, paths

    def save(self, project: NovelProject, directory: Path) -> NovelProject:
        managed = self._require_managed(directory)
        updated = project.model_copy(update={"updated_at": utc_now()})
        payload = yaml.safe_dump(updated.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
        _write_text_atomic(managed / "project.yaml", payload)
        return updated

    def load(self, directory: Path) -> NovelProject:
        managed = self._require_managed(directory)
        try:
            raw = yaml.safe_load((managed / "project.yaml").read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ProjectError("Project configuration is missing, unreadable, or invalid") from exc
        try:
            return NovelProject.model_validate(raw)
        except ValidationError as exc:
            raise ProjectError("Project configuration failed schema validation") from exc

    def list_projects(self) -> list[ProjectSummary]:
        projects: list[ProjectSummary] = []
        for config in self.root.glob("*/project.yaml"):
            try:
                project = self.load(config.parent)
            except ProjectError:
                continue
            projects.append(
                ProjectSummary(
                    title=project.title,
                    path=config.parent,
                    status=project.status,
                    current_chapter=project.current_chapter,
                    updated_at=project.updated_at,
                )
            )
        return sorted(projects, key=lambda item: item.updated_at, reverse=True)

    def write_task_checkpoint(self, directory: Path, payload: dict[str, object]) -> Path:
        managed = self._require_managed(directory)
        checkpoint = managed / "tasks" / "studio-task.json"
        _write_text_atomic(checkpoint, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return checkpoint

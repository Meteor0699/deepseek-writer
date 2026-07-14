from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class NovelProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    project_id: str
    title: str
    premise: str
    genre: str = "未分类"
    audience: str = "通用"
    target_words: int = Field(default=200_000, ge=1_000, le=20_000_000)
    writing_model: str = "deepseek-v4-flash"
    review_model: str = "deepseek-v4-pro"
    cache_enabled: bool = True
    max_revisions: int = Field(default=2, ge=0, le=5)
    current_chapter: int = Field(default=0, ge=0)
    status: Literal["planning", "writing", "review", "paused", "completed", "error"] = "planning"
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    @field_validator("project_id", "title", "premise", "writing_model", "review_model")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class ProjectSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    path: Path
    status: str
    current_chapter: int
    updated_at: str


class StudioSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projects_root: Path
    exports_root: Path
    last_project: Path | None = None
    theme: Literal["system", "light", "dark"] = "system"

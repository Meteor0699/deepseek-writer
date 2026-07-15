from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class OutlineChapter(BaseModel):
    """Required chapter spine; richer model-generated planning fields are preserved."""

    model_config = ConfigDict(extra="allow", strict=True)

    chapter: int | str
    beat: str
    title: str | None = None

    @field_validator("chapter", "beat", "title")
    @classmethod
    def nonblank_text(cls, value: int | str | None) -> int | str | None:
        if isinstance(value, str) and not value.strip():
            raise ValueError("must not be blank")
        return value


class OutlineVolume(BaseModel):
    """A named volume with at least one planned chapter."""

    model_config = ConfigDict(extra="allow", strict=True)

    name: str
    chapters: list[OutlineChapter] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class NovelOutline(BaseModel):
    """Validated outline core while allowing explicit, richer planning metadata."""

    model_config = ConfigDict(extra="allow", strict=True)

    title: str
    volumes: list[OutlineVolume] = Field(min_length=1)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class OutlineParseError(ValueError):
    """Safe structured-output failure that never embeds the model response."""

    def __init__(
        self,
        category: Literal["JSON decode error", "schema validation error", "missing field"],
        detail: str,
    ) -> None:
        self.category = category
        self.detail = detail
        super().__init__(f"{category}: {detail}")


def outline_json_schema_text() -> str:
    return json.dumps(NovelOutline.model_json_schema(), ensure_ascii=False, separators=(",", ":"))


def outline_generation_instruction(*, retry: bool = False) -> str:
    retry_prefix = (
        "Previous output was not valid strict JSON. Return ONLY valid JSON matching schema. No explanation.\n"
        if retry
        else ""
    )
    return (
        retry_prefix
        + "Create an original novel outline with a main storyline, volume structure, and chapter beats. "
        "Do not write full chapter prose.\n"
        "Return ONLY one JSON object. Do not output Markdown. Do not use ```json or any code fence. "
        "Do not include explanations, prefixes, suffixes, or commentary. The JSON must match the supplied schema.\n"
        "If the output is not valid JSON, the request is considered failed.\n"
        f"JSON Schema: {outline_json_schema_text()}"
    )


def _remove_outer_code_fence(text: str) -> str:
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def parse_outline_response(raw_response: str) -> NovelOutline:
    """Extract the first syntactically valid JSON object, then enforce the outline schema."""

    text = _remove_outer_code_fence(raw_response.lstrip("\ufeff").strip())
    if not text:
        raise OutlineParseError("JSON decode error", "response is empty")

    decoder = json.JSONDecoder()
    payload: object | None = None
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        payload = candidate
        break
    if payload is None:
        raise OutlineParseError("JSON decode error", "no readable JSON object was found")
    if not isinstance(payload, dict):
        raise OutlineParseError("schema validation error", "root must be a JSON object")

    try:
        return NovelOutline.model_validate(payload)
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        location = ".".join(str(part) for part in first["loc"]) or "root"
        if first["type"] == "missing":
            raise OutlineParseError("missing field", location) from exc
        raise OutlineParseError("schema validation error", f"{location}: {first['msg']}") from exc

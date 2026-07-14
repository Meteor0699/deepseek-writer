from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import NoReturn

from pydantic import ValidationError

from .client import DeepSeekWriterError
from .schemas import ChapterState, CharacterProfile


class StateValidationError(DeepSeekWriterError):
    """A safe JSON, Schema, or state-consistency validation failure."""


class StateWriteError(DeepSeekWriterError):
    """A safe failure while atomically replacing a validated state file."""


def _reject_constant(value: str) -> NoReturn:
    raise StateValidationError(f"State JSON parsing failed: non-standard constant {value} is not allowed.")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise StateValidationError("State JSON parsing failed: duplicate object key.")
        result[key] = value
    return result


def _validation_error(exc: ValidationError) -> StateValidationError:
    error = exc.errors(include_input=False)[0]
    location = ".".join(str(part) for part in error["loc"]) or "root"
    return StateValidationError(f"ChapterState Schema validation failed at {location}: {error['msg']}")


def _normalized(value: str) -> str:
    return value.strip()


def _require_nonblank(values: list[str], field: str) -> None:
    if any(not _normalized(value) for value in values):
        raise StateValidationError(f"State consistency validation failed: {field} contains a blank item.")


def _require_unique(values: list[str], field: str) -> None:
    normalized = [_normalized(value) for value in values]
    if len(normalized) != len(set(normalized)):
        raise StateValidationError(f"State consistency validation failed: {field} contains duplicate items.")


def _validate_mapping(mapping: dict[str, str], field: str) -> None:
    keys = [_normalized(key) for key in mapping]
    if any(not key for key in keys) or any(not _normalized(value) for value in mapping.values()):
        raise StateValidationError(f"State consistency validation failed: {field} contains a blank identifier or value.")
    if len(keys) != len(set(keys)):
        raise StateValidationError(f"State consistency validation failed: {field} contains duplicate identifiers.")


def _validate_character_profiles(mapping: dict[str, CharacterProfile]) -> None:
    keys = [_normalized(key) for key in mapping]
    if any(not key for key in keys):
        raise StateValidationError(
            "State consistency validation failed: character_profiles contains a blank character name."
        )
    if len(keys) != len(set(keys)):
        raise StateValidationError(
            "State consistency validation failed: character_profiles contains duplicate identifiers."
        )
    for profile in mapping.values():
        for field, value in (("identity", profile.identity), ("motivation", profile.motivation)):
            if value is not None and not _normalized(value):
                raise StateValidationError(
                    f"State consistency validation failed: character_profiles.{field} contains a blank value."
                )
        for field, values in (
            ("personality", profile.personality),
            ("knowledge", profile.knowledge),
            ("items", profile.items),
        ):
            qualified_field = f"character_profiles.{field}"
            _require_nonblank(values, qualified_field)
            _require_unique(values, qualified_field)
        _validate_mapping(profile.relationships, "character_profiles.relationships")
        _validate_mapping(profile.current_state, "character_profiles.current_state")


def _validate_knowledge(mapping: dict[str, list[str]], field: str, characters: set[str]) -> None:
    keys = {_normalized(key) for key in mapping}
    if "" in keys:
        raise StateValidationError(f"State consistency validation failed: {field} contains a blank character name.")
    unknown = keys - characters
    if unknown:
        raise StateValidationError(f"State consistency validation failed: {field} references an unknown character.")
    for values in mapping.values():
        _require_nonblank(values, field)
        _require_unique(values, field)


def validate_chapter_state_consistency(state: ChapterState) -> ChapterState:
    list_fields = {
        "world_settings": state.world_settings,
        "character_relationships": state.character_relationships,
        "events": state.events,
        "timeline": state.timeline,
        "locations": state.locations,
        "foreshadows": state.foreshadows,
        "resolved_foreshadows": state.resolved_foreshadows,
        "unresolved_foreshadows": state.unresolved_foreshadows,
        "protected_facts": state.protected_facts,
        "next_chapter_beats": state.next_chapter_beats,
    }
    for field, values in list_fields.items():
        _require_nonblank(values, field)

    for field in ("locations", "events", "timeline", "next_chapter_beats"):
        _require_unique(list_fields[field], field)

    _validate_character_profiles(state.character_profiles)
    _validate_mapping(state.character_goals, "character_goals")
    characters = {_normalized(name) for name in state.character_profiles}

    goal_characters = {_normalized(name) for name in state.character_goals}
    if not goal_characters <= characters:
        raise StateValidationError("State consistency validation failed: character_goals references an unknown character.")

    _validate_knowledge(state.character_known_information, "character_known_information", characters)
    _validate_knowledge(state.character_unknown_information, "character_unknown_information", characters)

    for relationship in state.character_relationships:
        referenced = {name for name in characters if name in relationship}
        if len(referenced) < 2:
            raise StateValidationError(
                "State consistency validation failed: character_relationships must reference existing characters."
            )

    resolved = {_normalized(item) for item in state.resolved_foreshadows}
    unresolved = {_normalized(item) for item in state.unresolved_foreshadows}
    if resolved & unresolved:
        raise StateValidationError(
            "State consistency validation failed: a foreshadow cannot be both resolved and unresolved."
        )
    return state


def parse_chapter_state(raw_text: str) -> ChapterState:
    """Parse one strict JSON object, then apply Pydantic and deterministic consistency checks."""
    if not raw_text.strip():
        raise StateValidationError("State JSON parsing failed: response is empty.")
    try:
        data = json.loads(raw_text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except StateValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise StateValidationError("State JSON parsing failed: response must contain one strict JSON object.") from exc
    if not isinstance(data, dict):
        raise StateValidationError("State JSON parsing failed: top level must be an object.")
    try:
        state = ChapterState.model_validate(data)
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    return validate_chapter_state_consistency(state)


def load_chapter_state(path: Path) -> ChapterState:
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise StateValidationError("State file is missing or unreadable.") from exc
    except UnicodeError as exc:
        raise StateValidationError("State file must use UTF-8 encoding.") from exc
    return parse_chapter_state(raw_text)


def write_chapter_state_atomic(state: ChapterState, output_path: Path) -> None:
    """Serialize a validated state and atomically replace the destination."""
    serialized = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=output_path.parent,
            prefix=".chapter-state-",
            suffix=".tmp",
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, output_path)
        temporary_path = None
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise StateWriteError(f"Safe state write failed for {output_path}.") from exc

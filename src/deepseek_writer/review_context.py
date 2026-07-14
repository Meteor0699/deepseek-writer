from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .schemas import ChapterState


class ReviewContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model_role: str | None = None
    required_for_evaluation: bool = False
    max_retries: int = Field(default=1, ge=0, le=1)
    validate_source_hash: bool = True
    include_scene_summary: bool = True
    include_character_summary: bool = True
    include_timeline: bool = True
    include_causal_chain: bool = True
    include_foreshadowing: bool = True
    include_state_changes: bool = True

    @field_validator("model_role")
    @classmethod
    def nonblank_optional_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("model_role must not be blank")
        return value


class InferredClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str | None
    confidence_category: Literal["explicit", "strongly_implied", "uncertain"]
    confidence: float = Field(ge=0, le=1)


class EmotionalArc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str | None
    middle: str | None
    end: str | None


class ReviewScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: str
    location: str | None
    time_reference: str | None
    participants: list[str]
    scene_goal: str | None
    main_conflict: str | None
    outcome: str | None
    key_events: list[str]

    @field_validator("scene_id")
    @classmethod
    def nonblank_scene_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("scene_id must not be blank")
        return value.strip()


class ReviewCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str
    name: str
    appears: bool
    chapter_goal: str | None
    motivation: InferredClaim
    actions: list[str]
    emotional_arc: EmotionalArc
    knowledge: list[str]
    items: list[str]
    physical_changes: list[str]
    relations: list[str]
    risks: list[str]


class PlotEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    order: int = Field(strict=True, ge=1)
    event: str
    cause: str | None
    effect: str | None
    participants: list[str]
    importance: Literal["major", "supporting", "minor"]

    @field_validator("event_id")
    @classmethod
    def nonblank_event_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("event_id must not be blank")
        return value.strip()


class CausalLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cause_event_id: str
    effect_event_id: str
    relation: Literal["direct", "indirect", "motivational", "coincidental", "unclear"]
    explanation: str


class TimelineEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    explicit_time: str | None
    relative_order: int = Field(strict=True, ge=0)
    duration: str | None
    time_uncertainty: str | None


class ReviewLocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    new_details: list[str]
    state_changes: list[str]


class ForeshadowingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    evidence: str
    expected_payoff: str | None
    confidence: float = Field(ge=0, le=1)


class UnresolvedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    introduced_in_this_chapter: bool
    reader_visibility: Literal["explicit", "implied", "hidden"]


class ChapterGoalStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str
    status: Literal["completed", "partially_completed", "not_completed", "unclear"]
    evidence: str | None


class EndingHook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["mystery", "danger", "revelation", "decision", "emotion", "none", "other"]
    description: str | None
    question_created: str | None
    strength_claim: Literal["none", "weak", "moderate", "strong", "uncertain"]


class PossibleConsistencyRisk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "character",
        "timeline",
        "location",
        "world_rule",
        "knowledge",
        "item",
        "relationship",
        "foreshadowing",
        "other",
    ]
    severity: Literal["low", "medium", "high"] = "low"
    description: str
    evidence: str
    confidence: float = Field(ge=0, le=1)


class ReviewContext(BaseModel):
    """Fact-only navigation material bound to one exact polished chapter."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["1"] = "1"
    chapter_id: str
    source_text_sha256: str
    chapter_summary: str
    scenes: list[ReviewScene]
    characters: list[ReviewCharacter]
    plot_events: list[PlotEvent]
    causal_chain: list[CausalLink]
    timeline: list[TimelineEntry]
    locations: list[ReviewLocation]
    world_rules_used: list[str]
    relationship_changes: list[str]
    new_facts: list[str]
    state_changes: list[str]
    foreshadowing_planted: list[ForeshadowingItem]
    foreshadowing_advanced: list[ForeshadowingItem]
    foreshadowing_resolved: list[ForeshadowingItem]
    unresolved_questions: list[UnresolvedQuestion]
    chapter_goal_status: ChapterGoalStatus
    ending_hook: EndingHook
    possible_consistency_risks: list[PossibleConsistencyRisk]

    @field_validator("chapter_id", "chapter_summary")
    @classmethod
    def nonblank_identity_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("source_text_sha256")
    @classmethod
    def valid_source_hash(cls, value: str) -> str:
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("source_text_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def validate_ids_and_references(self) -> ReviewContext:
        scene_ids = [scene.scene_id for scene in self.scenes]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("duplicate scene_id")
        event_ids = [event.event_id for event in self.plot_events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("duplicate event_id")
        character_ids = [character.character_id for character in self.characters]
        if len(character_ids) != len(set(character_ids)):
            raise ValueError("duplicate character_id")
        event_set = set(event_ids)
        if any(
            link.cause_event_id not in event_set or link.effect_event_id not in event_set
            for link in self.causal_chain
        ):
            raise ValueError("causal reference points to an unknown event_id")
        if any(entry.event_id not in event_set for entry in self.timeline):
            raise ValueError("timeline reference points to an unknown event_id")
        if any(event_id not in event_set for scene in self.scenes for event_id in scene.key_events):
            raise ValueError("scene key event reference points to an unknown event_id")
        event_orders = [event.order for event in self.plot_events]
        if event_orders != sorted(event_orders):
            raise ValueError("plot event order must be stable and ascending")
        timeline_orders = [entry.relative_order for entry in self.timeline]
        if timeline_orders != sorted(timeline_orders):
            raise ValueError("timeline relative_order must be stable and ascending")
        return self


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_review_context(
    text: str,
    *,
    chapter_id: str,
    source_text_sha256: str,
    canonical_state: ChapterState | None = None,
) -> ReviewContext:
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("review context is not strict JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("review context top level must be an object")
    try:
        context = ReviewContext.model_validate(data)
    except ValidationError as exc:
        raise ValueError("review context failed schema validation") from exc
    if context.chapter_id != chapter_id:
        raise ValueError("review context chapter_id does not match the pipeline chapter")
    if context.source_text_sha256 != source_text_sha256:
        raise ValueError("review context source_text_sha256 does not match the polished chapter")
    if canonical_state is not None:
        known_names = set(canonical_state.character_profiles)
        extracted_names = [character.name for character in context.characters]
        if len(extracted_names) != len(set(extracted_names)):
            raise ValueError("review context contains duplicate character names")
        for character in context.characters:
            if not character.appears and character.actions:
                raise ValueError("review context assigns actions to a character marked absent")
            if character.name in known_names and not character.character_id.strip():
                raise ValueError("review context known character has no stable character_id")
    return context


def load_review_context(
    path: Path,
    *,
    chapter_id: str,
    source_text_sha256: str,
    canonical_state: ChapterState | None = None,
) -> ReviewContext:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError("review context file is missing, unreadable, or not UTF-8") from exc
    return parse_review_context(
        text,
        chapter_id=chapter_id,
        source_text_sha256=source_text_sha256,
        canonical_state=canonical_state,
    )

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .review import CritiqueResult
from .review_context import ReviewContext
from .schemas import ChapterState

PROMPT_PROTOCOL_VERSION = "1"
PromptRole = Literal[
    "writer",
    "critic",
    "evaluator",
    "deep_review",
    "review_context_builder",
    "state_extractor",
]


class StablePromptContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    writer_protocol_version: str = PROMPT_PROTOCOL_VERSION
    project_name: str
    chapter_id: str
    writing_rules: str
    world_state: ChapterState
    platform_rules: str | None = None


class StagePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chapter_brief: str
    stage_input: str
    critique_input: str = "NONE"
    rubric: str = "NONE"
    output_contract: str


class StagePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    system_message: str
    user_message: str
    stable_prefix_sha256: str


def normalize_prompt_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.rstrip("\n")


def canonical_state_json(state: ChapterState) -> str:
    return json.dumps(
        state.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def build_stable_system_prefix(
    context: StablePromptContext,
    *,
    role: PromptRole = "writer",
) -> str:
    role_text = {
        "writer": "You are a careful external writing executor. Preserve supplied canon and never imitate a living author.",
        "critic": (
            "You are a revision critic. Return actionable evidence-based JSON findings, but never score or approve the text."
        ),
        "evaluator": (
            "You are an independent evaluator. Apply only the supplied rubric and return judgments without hidden "
            "reasoning. A supplied review context is fallible navigation material: independently verify it against "
            "the full chapter text, treat the full chapter text as the highest-priority evidence, and record a context "
            "mismatch when they conflict. High or critical issues require evidence from the full chapter text."
        ),
        "deep_review": (
            "You are an independent second evaluator. Reassess the source strictly without using any earlier score or "
            "verdict. Treat review context only as fallible navigation and independently verify the full chapter text."
        ),
        "review_context_builder": (
            "You extract a factual review navigation record from the final chapter. Do not rewrite, score, approve, "
            "defend, or invent any fact. Use null, empty arrays, and uncertainty when the text does not support a claim."
        ),
        "state_extractor": (
            "You extract only facts explicitly supported by the final prose into the required state JSON schema."
        ),
    }[role]
    role_contract = {
        "writer": "Return only the requested writing artifact.",
        "critic": (
            "Return only one strict CritiqueResult JSON object matching this schema: "
            + json.dumps(
                CritiqueResult.model_json_schema(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        "evaluator": "Return only the evaluator JSON contract; include evidence and no hidden reasoning.",
        "deep_review": "Return only the evaluator JSON contract from an independent reassessment.",
        "review_context_builder": (
            "Return only one strict ReviewContext JSON object matching this schema: "
            + json.dumps(ReviewContext.model_json_schema(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ),
        "state_extractor": (
            "Return only one strict ChapterState JSON object matching this schema: "
            + json.dumps(ChapterState.model_json_schema(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + " Do not infer unsupported facts."
        ),
    }[role]
    platform_rules = normalize_prompt_text(context.platform_rules) if context.platform_rules else "NONE"
    sections = [
        f"DSWRITER_PROMPT_PROTOCOL={context.writer_protocol_version}",
        "[ROLE_AND_SAFETY]",
        role_text,
        "[WRITING_RULES]",
        normalize_prompt_text(context.writing_rules),
        "[OUTPUT_RULES]",
        role_contract,
        "Follow the stage output contract exactly. Do not expose credentials, hidden reasoning, or unsupported facts.",
        "[PROJECT]",
        f"project_name={normalize_prompt_text(context.project_name)}\nchapter_id={normalize_prompt_text(context.chapter_id)}",
        "[CHAPTER_STATE]",
        canonical_state_json(context.world_state),
        "[PLATFORM_RULES]",
        platform_rules,
    ]
    return "\n".join(sections) + "\n"


def stable_prefix_sha256(prefix: str) -> str:
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()


def build_stage_prompt(
    context: StablePromptContext,
    *,
    stage: str,
    stage_payload: StagePayload,
    role: PromptRole = "writer",
) -> StagePrompt:
    system_message = build_stable_system_prefix(context, role=role)
    user_message = "\n".join(
        [
            "[STAGE]",
            normalize_prompt_text(stage),
            "[CHAPTER_BRIEF]",
            normalize_prompt_text(stage_payload.chapter_brief),
            "[STAGE_INPUT]",
            normalize_prompt_text(stage_payload.stage_input),
            "[CRITIQUE_INPUT]",
            normalize_prompt_text(stage_payload.critique_input),
            "[RUBRIC]",
            normalize_prompt_text(stage_payload.rubric),
            "[OUTPUT_CONTRACT]",
            normalize_prompt_text(stage_payload.output_contract),
        ]
    ) + "\n"
    return StagePrompt(
        stage=stage,
        system_message=system_message,
        user_message=user_message,
        stable_prefix_sha256=stable_prefix_sha256(system_message),
    )

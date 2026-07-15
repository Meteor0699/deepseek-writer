from __future__ import annotations

from copy import deepcopy

from deepseek_writer.prompts import (
    PROMPT_PROTOCOL_VERSION,
    StablePromptContext,
    StagePayload,
    build_stage_prompt,
    canonical_state_json,
)
from deepseek_writer.schemas import ChapterState

from pipeline_helpers import valid_state_data


def context() -> StablePromptContext:
    return StablePromptContext(
        project_name="project",
        chapter_id="chapter-001",
        writing_rules="rule one\r\nrule two\r\n",
        world_state=ChapterState.model_validate(valid_state_data()),
    )


def payload(text: str) -> StagePayload:
    return StagePayload(chapter_brief="chapter goal", stage_input=text, output_contract="return prose")


def test_writer_stages_share_identical_stable_system_prefix() -> None:
    first = build_stage_prompt(context(), stage="draft", stage_payload=payload("draft input"))
    second = build_stage_prompt(context(), stage="critique", stage_payload=payload("critique input"))

    assert first.system_message == second.system_message
    assert first.stable_prefix_sha256 == second.stable_prefix_sha256
    assert first.user_message != second.user_message


def test_attempt_and_dynamic_inputs_stay_out_of_stable_prefix() -> None:
    prompt = build_stage_prompt(context(), stage="rewrite-attempt-2", stage_payload=payload("dynamic prose"))

    assert "rewrite-attempt-2" not in prompt.system_message
    assert "dynamic prose" not in prompt.system_message
    assert "rewrite-attempt-2" in prompt.user_message
    assert "dynamic prose" in prompt.user_message


def test_stable_prefix_excludes_runtime_identifiers_paths_and_time() -> None:
    prompt = build_stage_prompt(context(), stage="draft", stage_payload=payload("body"))

    assert "pipeline_id" not in prompt.system_message
    assert "2026-07-15" not in prompt.system_message
    assert "D:\\solo proj" not in prompt.system_message
    assert f"DSWRITER_PROMPT_PROTOCOL={PROMPT_PROTOCOL_VERSION}" in prompt.system_message


def test_canonical_state_is_repeatable_and_preserves_list_order() -> None:
    state = ChapterState.model_validate(valid_state_data())

    assert canonical_state_json(state) == canonical_state_json(state)
    assert canonical_state_json(state).index(state.events[0]) < canonical_state_json(state).index(state.timeline[0])


def test_changed_state_changes_prefix_hash() -> None:
    original = context()
    changed_data = deepcopy(valid_state_data())
    changed_data["events"] = ["changed event"]
    changed = original.model_copy(update={"world_state": ChapterState.model_validate(changed_data)})

    original_prompt = build_stage_prompt(original, stage="draft", stage_payload=payload("body"))
    changed_prompt = build_stage_prompt(changed, stage="draft", stage_payload=payload("body"))

    assert original_prompt.stable_prefix_sha256 != changed_prompt.stable_prefix_sha256


def test_evaluator_uses_separate_stable_prefix() -> None:
    writer = build_stage_prompt(context(), stage="draft", stage_payload=payload("body"))
    evaluator = build_stage_prompt(context(), stage="eval", stage_payload=payload("body"), role="evaluator")

    assert writer.system_message != evaluator.system_message
    assert writer.stable_prefix_sha256 != evaluator.stable_prefix_sha256


def test_critic_prefix_contains_complete_critique_result_schema() -> None:
    critic = build_stage_prompt(
        context(),
        stage="critique",
        stage_payload=payload("chapter"),
        role="critic",
    )

    assert "CritiqueResult" in critic.system_message
    assert '"rewrite_priorities"' in critic.system_message
    assert '"issue_ids"' in critic.system_message
    assert '"suggestion"' in critic.system_message


def test_state_extractor_prefix_contains_structured_character_profile_schema() -> None:
    extractor = build_stage_prompt(
        context(),
        stage="extract-state",
        stage_payload=payload("chapter"),
        role="state_extractor",
    )

    assert "CharacterProfile" in extractor.system_message
    assert '"personality"' in extractor.system_message
    assert '"relationships"' in extractor.system_message
    assert '"current_state"' in extractor.system_message
    assert '"items"' in extractor.system_message


def test_all_dynamic_sections_are_present_in_fixed_order() -> None:
    prompt = build_stage_prompt(context(), stage="rewrite", stage_payload=payload("body")).user_message
    headings = ["[STAGE]", "[CHAPTER_BRIEF]", "[STAGE_INPUT]", "[CRITIQUE_INPUT]", "[RUBRIC]", "[OUTPUT_CONTRACT]"]

    assert [prompt.index(heading) for heading in headings] == sorted(prompt.index(heading) for heading in headings)
    assert "[CRITIQUE_INPUT]\nNONE" in prompt
    assert "[RUBRIC]\nNONE" in prompt

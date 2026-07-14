from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from deepseek_writer.evaluation import EvaluationError, evaluate_model_with_response
from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline
from deepseek_writer.review_context import ReviewContext, load_review_context
from deepseek_writer.schemas import EvaluationCandidate, EvaluationRubric

from pipeline_helpers import MockPipelineOperations, SAFE_CHAPTER_TEXT, base_config, write_config


def review_context_data(
    *,
    text: str = SAFE_CHAPTER_TEXT,
    chapter_id: str = "chapter-001",
) -> dict[str, object]:
    return {
        "protocol_version": "1",
        "chapter_id": chapter_id,
        "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chapter_summary": "林夏和周明在旧车站调查停摆时钟。",
        "scenes": [
            {
                "scene_id": "scene-1",
                "location": "旧车站",
                "time_reference": "夜间",
                "participants": ["林夏", "周明"],
                "scene_goal": "调查异常",
                "main_conflict": "证据不足",
                "outcome": "发现断电线索",
                "key_events": ["event-1"],
            }
        ],
        "characters": [
            {
                "character_id": "lin-xia",
                "name": "林夏",
                "appears": True,
                "chapter_goal": "查明异常",
                "motivation": {
                    "value": "保护现场并查明原因",
                    "confidence_category": "explicit",
                    "confidence": 0.9,
                },
                "actions": ["记录线索"],
                "emotional_arc": {"start": "警惕", "middle": "专注", "end": "克制"},
                "knowledge": ["时钟被断电"],
                "items": ["调查日志"],
                "physical_changes": [],
                "relations": ["与周明是搭档"],
                "risks": [],
            }
        ],
        "plot_events": [
            {
                "event_id": "event-1",
                "order": 1,
                "event": "发现时钟被人为断电",
                "cause": "检查电缆",
                "effect": "调查转向监控和交接记录",
                "participants": ["林夏", "周明"],
                "importance": "major",
            }
        ],
        "causal_chain": [],
        "timeline": [
            {
                "event_id": "event-1",
                "explicit_time": None,
                "relative_order": 1,
                "duration": None,
                "time_uncertainty": "只知道发生在夜间",
            }
        ],
        "locations": [{"name": "旧车站", "new_details": ["电缆被断开"], "state_changes": []}],
        "world_rules_used": [],
        "relationship_changes": [],
        "new_facts": ["时钟被人为断电"],
        "state_changes": [],
        "foreshadowing_planted": [],
        "foreshadowing_advanced": [
            {
                "description": "停摆时钟",
                "evidence": "电缆被人为断开",
                "expected_payoff": "幕后人物身份",
                "confidence": 0.8,
            }
        ],
        "foreshadowing_resolved": [],
        "unresolved_questions": [
            {
                "question": "谁切断了电缆",
                "introduced_in_this_chapter": True,
                "reader_visibility": "explicit",
            }
        ],
        "chapter_goal_status": {
            "goal": "调查停止的时钟",
            "status": "partially_completed",
            "evidence": "确认人为断电但未找到幕后人物",
        },
        "ending_hook": {
            "type": "mystery",
            "description": "封闭候车室传来声音",
            "question_created": "候车室里是谁",
            "strength_claim": "moderate",
        },
        "possible_consistency_risks": [],
    }


def enabled_config(*, evaluation_mode: str = "model") -> dict[str, object]:
    data = base_config()
    data.update(
        {
            "model": None,
            "models": {
                "writer": {"provider": "deepseek", "model": "flash-test", "thinking": "off"},
                "critic": {"provider": "deepseek", "model": "pro-test", "thinking": "off"},
                "evaluator": {"provider": "deepseek", "model": "pro-test", "thinking": "adaptive"},
                "review_context_builder": {
                    "provider": "deepseek",
                    "model": "flash-test",
                    "thinking": "off",
                },
                "state_extractor": {"provider": "deepseek", "model": "flash-test", "thinking": "off"},
            },
            "evaluation_mode": evaluation_mode,
            "evaluation_model": None,
            "quality_gate_mode": "hybrid" if evaluation_mode == "model" else "structural",
            "review_context": {"enabled": True},
        }
    )
    return data


def test_review_context_schema_accepts_complete_fact_record() -> None:
    context = ReviewContext.model_validate(review_context_data())

    assert context.scenes[0].scene_id == "scene-1"
    assert context.characters[0].motivation.confidence_category == "explicit"
    assert context.plot_events[0].importance == "major"


@pytest.mark.parametrize(
    ("field", "mutate"),
    [
        ("scene_id", lambda data: data["scenes"].append(dict(data["scenes"][0]))),
        ("event_id", lambda data: data["plot_events"].append(dict(data["plot_events"][0]))),
        (
            "causal reference",
            lambda data: data["causal_chain"].append(
                {
                    "cause_event_id": "missing",
                    "effect_event_id": "event-1",
                    "relation": "direct",
                    "explanation": "invalid reference",
                }
            ),
        ),
        (
            "timeline reference",
            lambda data: data["timeline"].append(
                {
                    "event_id": "missing",
                    "explicit_time": None,
                    "relative_order": 2,
                    "duration": None,
                    "time_uncertainty": None,
                }
            ),
        ),
        ("confidence", lambda data: data["characters"][0]["motivation"].update({"confidence": 1.1})),
    ],
)
def test_review_context_schema_rejects_invalid_references_and_confidence(
    field: str,
    mutate: object,
) -> None:
    data = review_context_data()
    mutate(data)  # type: ignore[operator]

    with pytest.raises(ValidationError, match=field):
        ReviewContext.model_validate(data)


def test_review_context_loader_binds_chapter_and_source_hash(tmp_path: Path) -> None:
    path = tmp_path / "review-context.json"
    path.write_text(json.dumps(review_context_data(), ensure_ascii=False), encoding="utf-8")
    expected_hash = hashlib.sha256(SAFE_CHAPTER_TEXT.encode("utf-8")).hexdigest()

    loaded = load_review_context(path, chapter_id="chapter-001", source_text_sha256=expected_hash)

    assert loaded.source_text_sha256 == expected_hash
    with pytest.raises(ValueError, match="chapter_id"):
        load_review_context(path, chapter_id="chapter-002", source_text_sha256=expected_hash)
    with pytest.raises(ValueError, match="source_text_sha256"):
        load_review_context(path, chapter_id="chapter-001", source_text_sha256="0" * 64)


def test_enabled_pipeline_builds_context_after_polish_and_routes_flash(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    mock = MockPipelineOperations([90], review_context=review_context_data())

    report = run_pipeline(config, operations=mock.operations())

    build_index = mock.calls.index("build-review-context")
    assert mock.calls[build_index - 1] == "polish"
    assert mock.calls[build_index + 1].startswith("eval:model")
    stage = next(item for item in report.stages if item.stage == "review-context-attempt-1")
    assert stage.model == "flash-test"
    assert stage.role == "review_context_builder"
    assert report.review_context_status == "available"


def test_local_pipeline_can_enable_or_disable_review_context(tmp_path: Path) -> None:
    disabled = load_pipeline_config(write_config(tmp_path / "disabled", base_config()))
    disabled_mock = MockPipelineOperations([52.666667])
    run_pipeline(disabled, operations=disabled_mock.operations())
    assert "build-review-context" not in disabled_mock.calls

    enabled = load_pipeline_config(write_config(tmp_path / "enabled", enabled_config(evaluation_mode="local")))
    enabled_mock = MockPipelineOperations([52.666667], review_context=review_context_data())
    run_pipeline(enabled, operations=enabled_mock.operations())
    assert "build-review-context" in enabled_mock.calls


def test_structural_failure_skips_context_and_pro_evaluator(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    mock = MockPipelineOperations([90], polished_text="TODO")

    report = run_pipeline(config, operations=mock.operations())

    assert "build-review-context" not in mock.calls
    assert not any(call.startswith("eval:model") for call in mock.calls)
    assert report.review_context_status == "skipped"


def test_context_is_separate_from_prose_and_bound_to_polished_text(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    report = run_pipeline(
        config,
        operations=MockPipelineOperations([90], review_context=review_context_data()).operations(),
    )

    prose = (config.output_dir / "04-polish-attempt-1.md").read_text(encoding="utf-8")
    context_path = config.output_dir / "05-review-context-attempt-1.json"
    context = ReviewContext.model_validate_json(context_path.read_text(encoding="utf-8"))
    assert context.chapter_summary not in prose
    assert "chapter_summary" not in prose
    assert context.source_text_sha256 == hashlib.sha256(prose.encode("utf-8")).hexdigest()
    assert report.review_context_path == "05-review-context-attempt-1.json"


def test_model_evaluator_receives_context_and_text_first_instruction(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    mock = MockPipelineOperations([90], review_context=review_context_data())

    report = run_pipeline(config, operations=mock.operations())

    assert mock.evaluation_review_contexts[0]["chapter_summary"]
    assert "full chapter text" in mock.evaluation_system_prompts[0].lower()
    assert "context mismatch" in mock.evaluation_system_prompts[0].lower()
    assert report.evaluator_stable_prefix_sha256 is not None


def test_model_evaluator_records_context_mismatch_and_requires_text_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chapter = EvaluationCandidate(id="chapter-001", text=SAFE_CHAPTER_TEXT)
    rubric = EvaluationRubric.model_validate(
        {"dimensions": [{"name": "logic", "description": "logic", "weight": 1}]}
    )
    response = {
        "candidates": [
            {
                "candidate_id": "chapter-001",
                "scores": [
                    {
                        "dimension": "logic",
                        "score": 80,
                        "confidence": 0.8,
                        "rationale": "正文证据可核验",
                    }
                ],
                "strengths": [],
                "weaknesses": [],
                "issues": [
                    {
                        "dimension": "logic",
                        "severity": "high",
                        "message": "证据与摘要不一致",
                        "evidence": "现有证据只能说明时钟被人为断电",
                    }
                ],
                "suggestions": [],
            }
        ],
        "review_context_validation": {
            "usable": True,
            "mismatches": [
                {
                    "field": "chapter_summary",
                    "context_claim": "已经确认幕后人物",
                    "text_evidence": "尚不足以确认幕后人物身份",
                    "severity": "high",
                }
            ],
        },
    }

    class FakeClient:
        def __init__(self, settings: object) -> None:
            self.settings = settings

        def generate(self, *args: object) -> tuple[str, object]:
            return json.dumps(response, ensure_ascii=False), object()

    monkeypatch.setattr("deepseek_writer.evaluation.DeepSeekClient", FakeClient)
    report, _ = evaluate_model_with_response(
        [chapter],
        rubric,
        "pro-test",
        review_context=review_context_data(),
    )

    assert report.review_context_validation is not None
    assert report.review_context_validation.mismatches[0].severity == "high"

    response["candidates"][0]["issues"][0]["evidence"] = "只存在于审核摘要的断言"  # type: ignore[index]
    with pytest.raises(EvaluationError, match="not found in the full chapter text"):
        evaluate_model_with_response(
            [chapter],
            rubric,
            "pro-test",
            review_context=review_context_data(),
        )


def test_optional_context_failure_retries_once_then_evaluator_uses_text(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    mock = MockPipelineOperations([90], fail_stage="build-review-context")

    report = run_pipeline(config, operations=mock.operations())

    assert mock.calls.count("build-review-context") == 2
    assert any(call.startswith("eval:model") for call in mock.calls)
    assert mock.evaluation_review_contexts == [None]
    assert report.review_context_status == "unavailable"
    assert report.status == "success"


def test_required_context_failure_stops_before_evaluation(tmp_path: Path) -> None:
    data = enabled_config()
    data["review_context"] = {"enabled": True, "required_for_evaluation": True, "max_retries": 1}
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([90], fail_stage="build-review-context")

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "needs_human_review"
    assert not any(call.startswith("eval:") for call in mock.calls)
    assert report.review_context_status == "unavailable"


def test_resume_reuses_unchanged_valid_context(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    first = MockPipelineOperations(
        [90],
        review_context=review_context_data(),
        fail_stage="extract-state",
    )
    with pytest.raises(PipelineError, match="extract-state"):
        run_pipeline(config, operations=first.operations())

    resumed = MockPipelineOperations([99], review_context=review_context_data())
    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert "build-review-context" not in resumed.calls
    assert next(item for item in report.stages if item.stage == "review-context-attempt-1").status == "reused"


def test_resume_does_not_regenerate_context_after_evaluation_completed_without_it(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    first = MockPipelineOperations(
        [90],
        fail_stage="build-review-context",
        invalid_state=True,
    )
    with pytest.raises(PipelineError):
        run_pipeline(config, operations=first.operations())

    resumed = MockPipelineOperations([99], review_context=review_context_data())
    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert "build-review-context" not in resumed.calls
    assert resumed.calls == ["extract-state"]
    assert report.review_context_status == "unavailable"


def test_review_context_prefix_is_stable_across_dynamic_prose(tmp_path: Path) -> None:
    first_config = load_pipeline_config(write_config(tmp_path / "first", enabled_config()))
    second_config = load_pipeline_config(write_config(tmp_path / "second", enabled_config()))
    first = run_pipeline(
        first_config,
        operations=MockPipelineOperations([90], review_context=review_context_data()).operations(),
    )
    changed_text = SAFE_CHAPTER_TEXT + "他们随后封存了现场记录。"
    second = run_pipeline(
        second_config,
        operations=MockPipelineOperations(
            [90],
            polished_text=changed_text,
            review_context=review_context_data(text=changed_text),
        ).operations(),
    )

    assert first.review_context_stable_prefix_sha256 == second.review_context_stable_prefix_sha256
    assert first.review_context_stable_prefix_sha256 is not None


def test_review_context_never_enters_canon_or_sensitive_report_fields(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    report = run_pipeline(
        config,
        operations=MockPipelineOperations([90], review_context=review_context_data()).operations(),
    )

    state = json.loads((config.output_dir / "proposed-state.json").read_text(encoding="utf-8"))
    serialized = report.model_dump_json()
    assert "chapter_summary" not in state
    assert "review_context" not in state
    assert SAFE_CHAPTER_TEXT not in serialized
    assert "reasoning_content" not in serialized
    assert report.state_committed is False


def test_review_context_usage_is_counted_as_flash_role(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, enabled_config()))
    usage = {
        "prompt_tokens": 10,
        "prompt_cache_hit_tokens": 4,
        "prompt_cache_miss_tokens": 6,
        "completion_tokens": 2,
        "total_tokens": 12,
    }
    report = run_pipeline(
        config,
        operations=MockPipelineOperations(
            [90],
            review_context=review_context_data(),
            usages=[usage.copy() for _ in range(7)],
        ).operations(),
    )

    assert report.cache_by_role["review_context_builder"].prompt_tokens == 10
    assert report.api_request_count == 7
    assert report.review_context_stable_prefix_sha256 is not None

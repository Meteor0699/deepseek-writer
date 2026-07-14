from __future__ import annotations

from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineError, load_pipeline_config, resolved_quality_gate_mode, run_pipeline
from deepseek_writer.schemas import EvaluationSuggestion

from pipeline_helpers import MockPipelineOperations, base_config, write_config


def dual_config() -> dict[str, object]:
    data = base_config()
    data.update(
        {
            "model": None,
            "models": {
                "writer": {"provider": "deepseek", "model": "flash-test", "thinking": "off"},
                "critic": {"provider": "deepseek", "model": "pro-test", "thinking": "off"},
                "evaluator": {"provider": "deepseek", "model": "pro-test", "thinking": "adaptive"},
                "state_extractor": {"provider": "deepseek", "model": "flash-test", "thinking": "off"},
            },
            "evaluation_mode": "model",
            "evaluation_model": None,
            "quality_gate_mode": "hybrid",
            "review": {"adaptive_deep_review": False, "pass_score": 80, "rewrite_score": 70},
        }
    )
    return data


def test_dual_model_stage_routing(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))
    mock = MockPipelineOperations([90])

    report = run_pipeline(config, operations=mock.operations())

    stage_models = {stage.stage: stage.model for stage in report.stages}
    assert stage_models["draft"] == "flash-test"
    assert stage_models["critique"] == "pro-test"
    assert stage_models["rewrite-attempt-1"] == "flash-test"
    assert stage_models["polish-attempt-1"] == "flash-test"
    assert stage_models["eval-attempt-1"] == "pro-test"
    assert stage_models["extract-state"] == "flash-test"
    assert mock.extract_state_modes == ["thinking"]


def test_state_extractor_keeps_thinking_for_legacy_off_configuration(tmp_path: Path) -> None:
    data = dual_config()
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([90])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert mock.extract_state_modes == ["thinking"]


def test_passing_model_review_feedback_gets_one_bounded_writer_revision(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))
    suggestion = EvaluationSuggestion(
        dimension="logic",
        priority="high",
        message="Clarify the seven-minute system log gap.",
    )
    mock = MockPipelineOperations([94.4, 96.0], suggestions=[suggestion])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert report.attempts == 2
    assert mock.calls.count("rewrite") == 2
    assert mock.calls.count("eval:model:pro-test") == 2
    assert any("Clarify the seven-minute system log gap." in message for message in mock.user_messages)
    assert sum(stage.stage.startswith("rewrite-attempt-") for stage in report.stages) == 2


def test_passing_model_review_without_feedback_does_not_add_empty_revision(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))
    mock = MockPipelineOperations([94.4])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert mock.calls.count("rewrite") == 1
    assert mock.calls.count("eval:model:pro-test") == 1


def test_model_feedback_revision_never_exceeds_configured_limit(tmp_path: Path) -> None:
    data = dual_config()
    data["review"] = {
        "adaptive_deep_review": False,
        "pass_score": 80,
        "rewrite_score": 70,
        "max_rewrite_attempts": 1,
    }
    config = load_pipeline_config(write_config(tmp_path, data))
    suggestion = EvaluationSuggestion(
        dimension="logic",
        priority="high",
        message="Clarify the seven-minute system log gap.",
    )
    mock = MockPipelineOperations([94.4], suggestions=[suggestion])

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "success"
    assert mock.calls.count("rewrite") == 1
    assert any("rewrite limit" in warning for warning in report.warnings)


def test_custom_stage_role_mapping_overrides_default(tmp_path: Path) -> None:
    data = dual_config()
    data["stage_model_roles"] = {
        "draft": "critic",
        "critique": "critic",
        "rewrite": "writer",
        "polish": "writer",
        "evaluation": "evaluator",
        "deep-review": "evaluator",
        "extract-state": "state_extractor",
    }
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([90])

    report = run_pipeline(config, operations=mock.operations())

    assert next(stage for stage in report.stages if stage.stage == "draft").model == "pro-test"


def test_old_local_config_remains_structural_and_skips_evaluator(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    mock = MockPipelineOperations([52.666667])

    report = run_pipeline(config, operations=mock.operations())

    assert resolved_quality_gate_mode(config) == "structural"
    assert report.status == "success"
    assert not any(call.startswith("eval:model") for call in mock.calls)


def test_model_auto_resolves_to_hybrid(tmp_path: Path) -> None:
    data = dual_config()
    data["quality_gate_mode"] = "auto"
    config = load_pipeline_config(write_config(tmp_path, data))

    assert resolved_quality_gate_mode(config) == "hybrid"


def test_role_model_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_CRITIC_MODEL", "pro-from-env")

    config = load_pipeline_config(write_config(tmp_path, dual_config()))

    assert config.models is not None
    assert config.models["critic"].model == "pro-from-env"


def test_deep_review_uses_pro_and_is_bounded_to_one_per_attempt(tmp_path: Path) -> None:
    data = dual_config()
    data["review"] = {"adaptive_deep_review": True, "pass_score": 80, "rewrite_score": 70}
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([79, 85])

    report = run_pipeline(config, operations=mock.operations())

    deep = [stage for stage in report.stages if stage.stage.startswith("deep-review-")]
    assert len(deep) == 1
    assert deep[0].model == "pro-test"
    assert report.weighted_total == 85


def test_pipeline_never_produces_human_approved(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))

    report = run_pipeline(config, operations=MockPipelineOperations([90]).operations())

    assert report.approval_status == "ai_gate_passed"
    assert "human_approved" not in report.model_dump_json()


def test_structural_failure_skips_pro_evaluator(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))
    mock = MockPipelineOperations([90], polished_text="TODO")

    report = run_pipeline(config, operations=mock.operations())

    assert report.status == "needs_human_review"
    assert not any(call.startswith("eval:model") for call in mock.calls)


def test_invalid_critique_schema_stops_pipeline(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))

    with pytest.raises(PipelineError, match="Critique output failed strict schema validation"):
        run_pipeline(config, operations=MockPipelineOperations([90], invalid_critique=True).operations())

    report_text = (config.output_dir / "pipeline-report.json").read_text(encoding="utf-8")
    assert '"status": "failed"' in report_text
    assert '"stage": "rewrite-attempt-1"' in report_text
    assert '"status": "skipped"' in report_text


def test_evaluator_and_deep_review_use_independent_prefixes(tmp_path: Path) -> None:
    data = dual_config()
    data["review"] = {"adaptive_deep_review": True, "pass_score": 80, "rewrite_score": 70}
    config = load_pipeline_config(write_config(tmp_path, data))
    mock = MockPipelineOperations([79, 85])

    report = run_pipeline(config, operations=mock.operations())

    assert len(mock.evaluation_system_prompts) == 2
    assert mock.evaluation_system_prompts[0] != mock.evaluation_system_prompts[1]
    assert report.evaluator_stable_prefix_sha256 != report.deep_review_stable_prefix_sha256


def test_deep_review_failure_never_auto_passes(tmp_path: Path) -> None:
    data = dual_config()
    data["review"] = {"adaptive_deep_review": True, "pass_score": 80, "rewrite_score": 70}
    config = load_pipeline_config(write_config(tmp_path, data))

    report = run_pipeline(
        config,
        operations=MockPipelineOperations([79], fail_evaluation_call=2).operations(),
    )

    assert report.status == "needs_human_review"
    assert report.quality_gate_passed is False


def test_usage_is_grouped_by_role_and_counts_requests(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path, dual_config()))
    usage = {
        "prompt_tokens": 10,
        "prompt_cache_hit_tokens": 4,
        "prompt_cache_miss_tokens": 6,
        "completion_tokens": 2,
        "total_tokens": 12,
    }
    mock = MockPipelineOperations([90], usages=[usage.copy() for _ in range(6)])

    report = run_pipeline(config, operations=mock.operations())

    assert report.api_request_count == 6
    assert report.cache_by_role["writer"].prompt_tokens == 30
    assert report.cache_by_role["critic"].prompt_tokens == 10
    assert report.cache_by_role["evaluator"].prompt_tokens == 10
    assert report.cache_by_role["state_extractor"].prompt_tokens == 10
    assert set(report.cache_summary.by_model) == {"flash-test", "pro-test"}


def test_resume_separates_historical_and_current_usage(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    usage = {
        "prompt_tokens": 10,
        "prompt_cache_hit_tokens": 4,
        "prompt_cache_miss_tokens": 6,
    }
    first = MockPipelineOperations([90], fail_stage="polish", usages=[usage.copy() for _ in range(3)])
    with pytest.raises(PipelineError):
        run_pipeline(config, operations=first.operations())

    resumed = MockPipelineOperations([52.666667], usages=[usage.copy() for _ in range(2)])
    report = run_pipeline(config, resume=True, operations=resumed.operations())

    assert report.cache_summary.historical.prompt_tokens == 30
    assert report.cache_summary.current.prompt_tokens == 20
    assert report.api_request_count == 2

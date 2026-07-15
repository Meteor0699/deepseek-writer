from __future__ import annotations

from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineError, load_pipeline_config, run_pipeline
from deepseek_writer.prompts import PROMPT_PROTOCOL_VERSION

from pipeline_helpers import MockPipelineOperations, base_config, write_config


def usage(hit: int, miss: int) -> dict[str, int]:
    return {
        "prompt_tokens": hit + miss,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": miss,
        "completion_tokens": 2,
        "total_tokens": hit + miss + 2,
    }


def test_pipeline_records_stage_usage_summary_hashes_and_stable_prompts(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    mock = MockPipelineOperations([52.666667], usages=[usage(0, 10), usage(4, 6), usage(5, 5), usage(8, 2)])

    report = run_pipeline(config, operations=mock.operations())

    stable_systems = [message for message in mock.system_messages if message is not None]
    assert len(set(stable_systems)) == 3
    assert report.writer_stable_prefix_sha256
    assert report.critic_stable_prefix_sha256
    assert report.state_extractor_stable_prefix_sha256
    assert report.evaluator_stable_prefix_sha256 is None
    assert report.cache_summary.prompt_tokens == 40
    assert report.cache_summary.cache_hit_tokens == 17
    assert report.cache_summary.by_model[config.model].cache_miss_tokens == 23
    assert all(stage.token_usage is None for stage in report.stages if stage.stage.startswith("eval-"))


def test_pipeline_dynamic_stage_payloads_keep_required_content(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    mock = MockPipelineOperations([52.666667])

    run_pipeline(config, operations=mock.operations())

    combined = "\n".join(mock.user_messages)
    assert config.chapter_brief.read_text(encoding="utf-8") in combined
    assert "[STAGE_INPUT]" in combined
    assert "[CRITIQUE_INPUT]" in combined
    assert "[OUTPUT_CONTRACT]" in combined


def test_dry_run_reports_strategy_protocol_and_hash_without_usage(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))

    report = run_pipeline(config, dry_run=True)

    assert report.prompt_cache_strategy == "stable_prefix"
    assert report.prompt_protocol_version == PROMPT_PROTOCOL_VERSION
    assert report.writer_stable_prefix_sha256
    assert report.cache_summary.reported is False
    assert any(item.startswith("writer_stable_prefix_sha256=") for item in report.warnings)


def test_old_config_defaults_to_stable_prefix_and_off_mode_still_runs(tmp_path: Path) -> None:
    default = load_pipeline_config(write_config(tmp_path / "default"))
    off_data = base_config()
    off_data["output_dir"] = "off-run"
    off_data["prompt_cache_strategy"] = "off"
    off = load_pipeline_config(write_config(tmp_path / "off", off_data))

    assert default.prompt_cache_strategy == "stable_prefix"
    report = run_pipeline(off, operations=MockPipelineOperations([52.666667]).operations())
    assert report.status == "success"
    assert report.writer_stable_prefix_sha256 is None


def test_unknown_cache_strategy_is_rejected(tmp_path: Path) -> None:
    data = base_config()
    data["prompt_cache_strategy"] = "cache_key"

    with pytest.raises(PipelineError, match="prompt_cache_strategy"):
        load_pipeline_config(write_config(tmp_path, data))


def test_report_contains_no_prompt_or_secret(tmp_path: Path) -> None:
    config = load_pipeline_config(write_config(tmp_path))
    report = run_pipeline(config, operations=MockPipelineOperations([52.666667]).operations())
    serialized = report.model_dump_json()

    assert "DSWRITER_PROMPT_PROTOCOL" not in serialized
    assert "Authorization: Bearer" not in serialized
    assert "sk-" not in serialized

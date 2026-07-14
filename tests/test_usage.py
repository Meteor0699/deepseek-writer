from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from deepseek_writer.usage import parse_token_usage, summarize_usage


@pytest.mark.parametrize(
    ("hit", "miss", "rate"),
    [(0, 10, 0.0), (4, 6, 0.4), (10, 0, 1.0), (0, 0, 0.0)],
)
def test_parse_cache_usage_rates(hit: int, miss: int, rate: float) -> None:
    response = SimpleNamespace(
        usage={
            "prompt_tokens": hit + miss,
            "prompt_cache_hit_tokens": hit,
            "prompt_cache_miss_tokens": miss,
            "completion_tokens": 3,
            "total_tokens": hit + miss + 3,
        }
    )

    usage = parse_token_usage(response)

    assert usage.reported is True
    assert usage.cache_reported is True
    assert usage.cache_hit_rate == rate


def test_missing_usage_is_not_reported_instead_of_zero_hit() -> None:
    usage = parse_token_usage(SimpleNamespace(usage=None))

    assert usage.reported is False
    assert usage.cache_reported is False
    assert usage.cache_hit_rate is None


def test_usage_without_cache_fields_is_distinct_from_reported_zero() -> None:
    usage = parse_token_usage(SimpleNamespace(usage={"prompt_tokens": 10, "total_tokens": 12}))

    assert usage.reported is True
    assert usage.cache_reported is False
    assert usage.cache_hit_rate is None


def test_invalid_prompt_token_relationship_is_rejected() -> None:
    with pytest.raises(ValidationError, match="prompt_tokens must equal"):
        parse_token_usage(
            SimpleNamespace(
                usage={
                    "prompt_tokens": 99,
                    "prompt_cache_hit_tokens": 4,
                    "prompt_cache_miss_tokens": 6,
                }
            )
        )


def test_usage_summary_separates_origin_and_model() -> None:
    writer = parse_token_usage(
        SimpleNamespace(usage={"prompt_tokens": 10, "prompt_cache_hit_tokens": 4, "prompt_cache_miss_tokens": 6})
    )
    evaluator = parse_token_usage(
        SimpleNamespace(usage={"prompt_tokens": 5, "prompt_cache_hit_tokens": 5, "prompt_cache_miss_tokens": 0})
    )

    summary = summarize_usage([(writer, "writer", "historical"), (evaluator, "evaluator", "current")])

    assert summary.cache_hit_tokens == 9
    assert summary.current.cache_hit_tokens == 5
    assert summary.historical.cache_miss_tokens == 6
    assert set(summary.by_model) == {"writer", "evaluator"}

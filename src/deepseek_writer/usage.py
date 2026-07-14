from __future__ import annotations

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reported: bool
    cache_reported: bool
    prompt_tokens: int | None = Field(default=None, ge=0)
    prompt_cache_hit_tokens: int | None = Field(default=None, ge=0)
    prompt_cache_miss_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cache_hit_rate: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_prompt_token_relationship(self) -> TokenUsage:
        if self.cache_reported:
            if self.prompt_cache_hit_tokens is None or self.prompt_cache_miss_tokens is None:
                raise ValueError("cache-reported usage requires hit and miss token fields")
            if self.prompt_tokens is not None:
                expected = self.prompt_cache_hit_tokens + self.prompt_cache_miss_tokens
                if self.prompt_tokens != expected:
                    raise ValueError("prompt_tokens must equal cache hit plus cache miss tokens")
            denominator = self.prompt_cache_hit_tokens + self.prompt_cache_miss_tokens
            self.cache_hit_rate = self.prompt_cache_hit_tokens / denominator if denominator else 0.0
        else:
            self.cache_hit_rate = None
        return self


class CacheTotals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reported: bool = False
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cache_hit_rate: float = Field(default=0.0, ge=0, le=1)

    @model_validator(mode="after")
    def calculate_cache_hit_rate(self) -> CacheTotals:
        denominator = self.cache_hit_tokens + self.cache_miss_tokens
        self.cache_hit_rate = self.cache_hit_tokens / denominator if denominator else 0.0
        return self


class CacheSummary(CacheTotals):
    current: CacheTotals = Field(default_factory=CacheTotals)
    historical: CacheTotals = Field(default_factory=CacheTotals)
    by_model: dict[str, CacheTotals] = Field(default_factory=dict)


def _usage_value(usage: object, name: str) -> int | None:
    if isinstance(usage, dict):
        value = usage.get(name)
    else:
        value = getattr(usage, name, None)
        if value is None:
            model_extra = getattr(usage, "model_extra", None)
            if isinstance(model_extra, dict):
                value = model_extra.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_token_usage(response: object | None) -> TokenUsage:
    usage = getattr(response, "usage", None) if response is not None else None
    if usage is None:
        return TokenUsage(reported=False, cache_reported=False)
    hit = _usage_value(usage, "prompt_cache_hit_tokens")
    miss = _usage_value(usage, "prompt_cache_miss_tokens")
    completion_details = (
        usage.get("completion_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "completion_tokens_details", None)
    )
    return TokenUsage(
        reported=True,
        cache_reported=hit is not None and miss is not None,
        prompt_tokens=_usage_value(usage, "prompt_tokens"),
        prompt_cache_hit_tokens=hit,
        prompt_cache_miss_tokens=miss,
        completion_tokens=_usage_value(usage, "completion_tokens"),
        reasoning_tokens=_usage_value(completion_details, "reasoning_tokens") if completion_details else None,
        total_tokens=_usage_value(usage, "total_tokens"),
    )


def _totals(records: Iterable[TokenUsage]) -> CacheTotals:
    usages = list(records)
    cache_usages = [usage for usage in usages if usage.cache_reported]
    return CacheTotals(
        reported=bool(cache_usages),
        prompt_tokens=sum(usage.prompt_tokens or 0 for usage in cache_usages),
        cache_hit_tokens=sum(usage.prompt_cache_hit_tokens or 0 for usage in cache_usages),
        cache_miss_tokens=sum(usage.prompt_cache_miss_tokens or 0 for usage in cache_usages),
    )


def summarize_usage(records: Sequence[tuple[TokenUsage, str, str]]) -> CacheSummary:
    overall = _totals(usage for usage, _, _ in records)
    current = _totals(usage for usage, _, origin in records if origin == "current")
    historical = _totals(usage for usage, _, origin in records if origin == "historical")
    by_model: dict[str, CacheTotals] = {}
    for model in dict.fromkeys(model for _, model, _ in records):
        by_model[model] = _totals(usage for usage, item_model, _ in records if item_model == model)
    return CacheSummary(
        reported=overall.reported,
        prompt_tokens=overall.prompt_tokens,
        cache_hit_tokens=overall.cache_hit_tokens,
        cache_miss_tokens=overall.cache_miss_tokens,
        current=current,
        historical=historical,
        by_model=by_model,
    )

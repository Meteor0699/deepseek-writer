from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
LEGACY_MODELS = {"deepseek-chat", "deepseek-reasoner"}

_runtime_settings: ContextVar[Settings | None]


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "Settings":
        runtime = _runtime_settings.get()
        if runtime is not None:
            return runtime
        return cls(
            os.getenv("DEEPSEEK_API_KEY"),
            os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
            os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        )


_runtime_settings = ContextVar("deepseek_writer_runtime_settings", default=None)


@contextmanager
def use_runtime_settings(settings: Settings) -> Iterator[None]:
    """Temporarily provide credentials without mutating the process environment."""
    token = _runtime_settings.set(settings)
    try:
        yield
    finally:
        _runtime_settings.reset(token)

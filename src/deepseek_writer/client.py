from __future__ import annotations

import re
from collections.abc import Iterable

from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError as OpenAIAuthenticationError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError as OpenAIRateLimitError,
)

from .config import LEGACY_MODELS, Settings


class DeepSeekWriterError(RuntimeError):
    """Safe user-facing base error for the DeepSeek adapter."""


class ConfigurationError(DeepSeekWriterError):
    pass


class AuthenticationError(DeepSeekWriterError):
    pass


class ModelUnavailableError(DeepSeekWriterError):
    pass


class RateLimitError(DeepSeekWriterError):
    pass


class ServiceError(DeepSeekWriterError):
    pass


class NetworkError(DeepSeekWriterError):
    pass


class RequestTimeoutError(NetworkError):
    pass


class InvalidResponseError(DeepSeekWriterError):
    pass


WriterError = DeepSeekWriterError
_SECRET_PATTERN = re.compile(
    r"(?:sk-[A-Za-z0-9_-]+|Authorization:\s*Bearer\s+\S+|api[_-]?key\s*[:=]\s*\S+)",
    re.IGNORECASE,
)


def redact_error(value: object, *, secrets: Iterable[str] = ()) -> str:
    """Keep exception summaries useful without exposing credentials or prompt data."""
    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = _SECRET_PATTERN.sub("[redacted]", text)
    return text[:160]


class DeepSeekClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise ConfigurationError("DEEPSEEK_API_KEY is not set. Configure it in the environment, not in a file.")
        if settings.model in LEGACY_MODELS:
            raise ConfigurationError(f"{settings.model} is deprecated; configure deepseek-v4-flash instead.")
        self.settings = settings
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=60.0, max_retries=0)

    def _translate_error(self, exc: Exception) -> DeepSeekWriterError:
        if isinstance(exc, OpenAIAuthenticationError):
            return AuthenticationError("DeepSeek authentication failed.")
        if isinstance(exc, PermissionDeniedError):
            return AuthenticationError("DeepSeek access was denied.")
        if isinstance(exc, OpenAIRateLimitError):
            return RateLimitError("DeepSeek rate limit reached. Try again later.")
        if isinstance(exc, APITimeoutError):
            return RequestTimeoutError("DeepSeek network request timed out.")
        if isinstance(exc, APIConnectionError):
            return NetworkError("DeepSeek network request failed.")
        if isinstance(exc, APIResponseValidationError):
            return InvalidResponseError("DeepSeek returned an invalid response.")
        if isinstance(exc, APIStatusError):
            return ServiceError(f"DeepSeek service error (HTTP {exc.status_code}).")
        return ServiceError(f"DeepSeek request failed: {redact_error(exc)}")

    def models(self) -> list[str]:
        try:
            data = self.client.models.list().data
        except Exception as exc:
            raise self._translate_error(exc) from exc
        valid = [item.id for item in data if isinstance(item.id, str) and item.id.strip()]
        unique = list(dict.fromkeys(valid))
        if not unique:
            raise InvalidResponseError("DeepSeek returned no valid models.")
        return unique

    def generate(
        self,
        messages: list[dict[str, str]],
        mode: str,
        max_tokens: int,
        temperature: float | None,
        top_p: float | None,
        response_format: str | None = None,
    ) -> tuple[str, object]:
        available = self.models()
        if self.settings.model not in available:
            raise ModelUnavailableError(
                f"Configured model {self.settings.model!r} is unavailable. Available: {', '.join(available)}"
            )
        kwargs: dict[str, object] = {"model": self.settings.model, "messages": messages, "max_tokens": max_tokens}
        if mode == "thinking":
            kwargs.update({"reasoning_effort": "high", "extra_body": {"thinking": {"type": "enabled"}}})
        else:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            if temperature is not None:
                kwargs["temperature"] = temperature
            if top_p is not None:
                kwargs["top_p"] = top_p
        if response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self.client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        except Exception as exc:
            raise self._translate_error(exc) from exc
        if getattr(response, "model", self.settings.model) != self.settings.model:
            raise InvalidResponseError("DeepSeek response model does not match the requested model.")
        choices = getattr(response, "choices", None)
        if not isinstance(choices, Iterable) or isinstance(choices, (str, bytes)):
            raise InvalidResponseError("DeepSeek response has invalid choices.")
        choices = list(choices)
        if not choices:
            raise InvalidResponseError("DeepSeek response has no choices.")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise InvalidResponseError("DeepSeek response has no usable content.")
        return content, response

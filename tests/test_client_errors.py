from __future__ import annotations

import pytest
import httpx
from openai import APIStatusError, APITimeoutError

from deepseek_writer.client import (
    DeepSeekClient,
    InvalidResponseError,
    NetworkError,
    ServiceError,
    redact_error,
)
from deepseek_writer.config import Settings


def client() -> DeepSeekClient:
    return DeepSeekClient(Settings("test-key", "https://api.deepseek.com", "deepseek-v4-flash"))


def make_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.deepseek.com/chat/completions", headers={"content-type": "application/json"})


def make_status_error(status_code: int) -> APIStatusError:
    body = {"error": {"message": f"Mock HTTP {status_code}", "type": "mock_error"}}
    response = httpx.Response(
        status_code=status_code,
        request=make_request(),
        headers={"content-type": "application/json", "x-request-id": "req-test"},
        json=body,
    )
    return APIStatusError(f"Mock HTTP {status_code}", response=response, body=body)


@pytest.mark.parametrize(
    ("status", "error"),
    [(400, ServiceError), (404, ServiceError), (408, ServiceError), (409, ServiceError), (422, ServiceError), (500, ServiceError), (502, ServiceError), (503, ServiceError), (504, ServiceError)],
)
def test_status_errors_are_safe(monkeypatch, status, error) -> None:
    item = client()
    exc = make_status_error(status)
    monkeypatch.setattr(item.client.models, "list", lambda: (_ for _ in ()).throw(exc))
    with pytest.raises(error) as raised:
        item.models()
    assert "sk-test-secret-key" not in str(raised.value)


def test_network_error_is_safe(monkeypatch) -> None:
    item = client()
    exc = APITimeoutError(request=object())
    monkeypatch.setattr(item.client.models, "list", lambda: (_ for _ in ()).throw(exc))
    with pytest.raises(NetworkError):
        item.models()


def test_invalid_models_are_rejected(monkeypatch) -> None:
    item = client()
    monkeypatch.setattr(item.client.models, "list", lambda: type("R", (), {"data": []})())
    with pytest.raises(InvalidResponseError):
        item.models()


def test_redaction_hides_key_and_header() -> None:
    value = redact_error("Authorization: Bearer sk-test-secret-key prompt text")
    assert "sk-test-secret-key" not in value

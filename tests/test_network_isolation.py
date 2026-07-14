from __future__ import annotations

import socket

import httpx
import pytest
import respx


def test_unmocked_socket_fails() -> None:
    with pytest.raises(RuntimeError, match="Real network access is forbidden during tests"):
        socket.create_connection(("api.deepseek.com", 443))


def test_mock_transport_succeeds() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
    with httpx.Client(transport=transport) as client:
        assert client.get("https://api.deepseek.com/models").json() == {"ok": True}


@respx.mock
def test_respx_models_mock_succeeds() -> None:
    route = respx.get("https://api.deepseek.com/models").mock(return_value=httpx.Response(200, json={"data": []}))
    assert httpx.get("https://api.deepseek.com/models").status_code == 200
    assert route.called

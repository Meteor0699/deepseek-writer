from __future__ import annotations

import pytest
from keyring.errors import PasswordDeleteError

from deepseek_writer.services.credentials import (
    ACCOUNT_NAME,
    SERVICE_NAME,
    CredentialStoreError,
    DesktopCredentialProvider,
    KeyringCredentialStore,
    MissingCredentialError,
)


class FakeKeyring:
    def __init__(self) -> None:
        self.passwords: dict[tuple[str, str], str] = {}
        self.get_calls = 0
        self.set_calls = 0
        self.delete_calls = 0

    def get_password(self, service_name: str, username: str) -> str | None:
        self.get_calls += 1
        return self.passwords.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.set_calls += 1
        self.passwords[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self.delete_calls += 1
        try:
            del self.passwords[(service_name, username)]
        except KeyError as exc:
            raise PasswordDeleteError("not found") from exc


def test_keyring_store_uses_stable_windows_credential_identifiers() -> None:
    backend = FakeKeyring()
    store = KeyringCredentialStore(backend)

    assert store.get_secret() is None
    store.set_secret("mock-secret")
    assert backend.passwords == {(SERVICE_NAME, ACCOUNT_NAME): "mock-secret"}
    assert store.get_secret() == "mock-secret"
    store.delete_secret()
    assert store.get_secret() is None


def test_keyring_store_rejects_blank_and_friendly_deletes_missing_secret() -> None:
    backend = FakeKeyring()
    store = KeyringCredentialStore(backend)

    with pytest.raises(CredentialStoreError, match="cannot be blank"):
        store.set_secret("   ")
    store.delete_secret()
    assert backend.delete_calls == 0


def test_credential_provider_priority_and_session_clear() -> None:
    backend = FakeKeyring()
    store = KeyringCredentialStore(backend)
    store.set_secret("saved-key")
    provider = DesktopCredentialProvider(store, {"DEEPSEEK_API_KEY": "environment-key"})
    provider.set_session_api_key("session-key")

    assert provider.get_deepseek_api_key() == "session-key"
    provider.clear_session_api_key()
    assert provider.get_deepseek_api_key() == "saved-key"
    store.delete_secret()
    assert provider.get_deepseek_api_key() == "environment-key"


def test_session_mode_never_calls_keyring_set_password() -> None:
    backend = FakeKeyring()
    provider = DesktopCredentialProvider(KeyringCredentialStore(backend), {})

    provider.set_session_api_key("session-key")

    assert provider.get_deepseek_api_key() == "session-key"
    assert backend.set_calls == 0


def test_persistent_mode_calls_keyring_and_drops_session_reference() -> None:
    backend = FakeKeyring()
    provider = DesktopCredentialProvider(KeyringCredentialStore(backend), {})
    provider.set_session_api_key("old-session-key")

    provider.save_api_key("saved-key")

    assert backend.set_calls == 1
    assert provider.has_session_api_key() is False
    assert provider.get_deepseek_api_key() == "saved-key"


def test_missing_all_credential_sources_has_safe_actionable_error() -> None:
    provider = DesktopCredentialProvider(KeyringCredentialStore(FakeKeyring()), {})

    with pytest.raises(MissingCredentialError, match="设置 → 模型与 API") as caught:
        provider.get_deepseek_api_key()

    assert "api_key" not in str(caught.value).lower()

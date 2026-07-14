from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Protocol

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

SERVICE_NAME = "DeepSeekWriterStudio"
ACCOUNT_NAME = "deepseek_api_key"
MISSING_KEY_MESSAGE = '尚未配置 DeepSeek API Key，请前往“设置 → 模型与 API”完成配置。'


class CredentialStoreError(RuntimeError):
    """Safe error raised when the operating-system credential store is unavailable."""


class MissingCredentialError(CredentialStoreError):
    pass


class CredentialStore(Protocol):
    def get_secret(self) -> str | None: ...

    def set_secret(self, secret: str) -> None: ...

    def delete_secret(self) -> None: ...


class CredentialProvider(Protocol):
    def get_deepseek_api_key(self) -> str: ...


class KeyringBackend(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...

    def delete_password(self, service_name: str, username: str) -> None: ...


class KeyringCredentialStore:
    """Persist the API Key through keyring's Windows Credential Manager backend."""

    def __init__(
        self,
        backend: KeyringBackend = keyring,
        *,
        service_name: str = SERVICE_NAME,
        account_name: str = ACCOUNT_NAME,
    ) -> None:
        if backend is keyring and sys.platform == "win32":
            selected = keyring.get_keyring()
            if type(selected).__module__ != "keyring.backends.Windows":
                raise CredentialStoreError("keyring is not using the Windows Credential Manager backend.")
        self.backend = backend
        self.service_name = service_name
        self.account_name = account_name

    def get_secret(self) -> str | None:
        try:
            value = self.backend.get_password(self.service_name, self.account_name)
        except KeyringError as exc:
            raise CredentialStoreError("Windows Credential Manager could not read the API Key.") from exc
        return value if value else None

    def set_secret(self, secret: str) -> None:
        value = secret.strip()
        if not value:
            raise CredentialStoreError("API Key cannot be blank.")
        try:
            self.backend.set_password(self.service_name, self.account_name, value)
        except KeyringError as exc:
            raise CredentialStoreError("Windows Credential Manager could not save the API Key.") from exc

    def delete_secret(self) -> None:
        try:
            if self.backend.get_password(self.service_name, self.account_name) is None:
                return
            self.backend.delete_password(self.service_name, self.account_name)
        except PasswordDeleteError:
            return
        except KeyringError as exc:
            raise CredentialStoreError("Windows Credential Manager could not delete the API Key.") from exc


class InMemoryCredentialStore:
    """Deterministic credential store for tests; never persists secrets."""

    def __init__(self, secret: str | None = None) -> None:
        self._secret = secret

    def get_secret(self) -> str | None:
        return self._secret

    def set_secret(self, secret: str) -> None:
        if not secret.strip():
            raise CredentialStoreError("API Key cannot be blank.")
        self._secret = secret.strip()

    def delete_secret(self) -> None:
        self._secret = None


class DesktopCredentialProvider:
    """Resolve one secret centrally without exposing it to individual pipeline stages."""

    def __init__(
        self,
        credential_store: CredentialStore,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.credential_store = credential_store
        self._environ = os.environ if environ is None else environ
        self._session_api_key: str | None = None

    @staticmethod
    def _validated(api_key: str) -> str:
        value = api_key.strip()
        if not value:
            raise CredentialStoreError("API Key cannot be blank.")
        return value

    def set_session_api_key(self, api_key: str) -> None:
        self._session_api_key = self._validated(api_key)

    def clear_session_api_key(self) -> None:
        self._session_api_key = None

    def save_api_key(self, api_key: str) -> None:
        self.credential_store.set_secret(self._validated(api_key))
        self.clear_session_api_key()

    def delete_api_key(self) -> None:
        self.credential_store.delete_secret()
        self.clear_session_api_key()

    def has_session_api_key(self) -> bool:
        return self._session_api_key is not None

    def has_saved_api_key(self) -> bool:
        return self.credential_store.get_secret() is not None

    def get_deepseek_api_key(self) -> str:
        if self._session_api_key:
            return self._session_api_key
        saved = self.credential_store.get_secret()
        if saved:
            return saved
        environment_value = self._environ.get("DEEPSEEK_API_KEY")
        if environment_value:
            return environment_value
        raise MissingCredentialError(MISSING_KEY_MESSAGE)


WindowsCredentialStore = KeyringCredentialStore

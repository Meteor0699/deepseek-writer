from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..client import (
    AuthenticationError,
    ConfigurationError,
    DeepSeekClient,
    DeepSeekWriterError,
    NetworkError,
    RateLimitError,
    RequestTimeoutError,
    ServiceError,
    redact_error,
)
from ..config import DEFAULT_BASE_URL, DEFAULT_MODEL, LEGACY_MODELS, Settings
from .credentials import CredentialStore, CredentialStoreError, DesktopCredentialProvider, MissingCredentialError


class ApiConfigurationError(RuntimeError):
    """Safe user-facing API configuration error."""


class ApiModelConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    writer: str = DEFAULT_MODEL
    critic: str = "deepseek-v4-pro"
    evaluator: str = "deepseek-v4-pro"
    review_context_builder: str = DEFAULT_MODEL
    state_extractor: str = DEFAULT_MODEL

    @field_validator("writer", "critic", "evaluator", "review_context_builder", "state_extractor")
    @classmethod
    def valid_model_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model name must not be blank")
        if value in LEGACY_MODELS:
            raise ValueError(f"legacy model {value!r} is not supported")
        return value


class ApiConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    base_url: str = DEFAULT_BASE_URL
    models: ApiModelConfiguration = Field(default_factory=ApiModelConfiguration)
    cache_enabled: bool = True
    max_revisions: int = Field(default=2, ge=0, le=5)
    deep_review_enabled: bool = False

    @field_validator("base_url")
    @classmethod
    def valid_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("base_url must be an HTTP(S) URL without embedded credentials")
        return value


class ConnectivityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: bool
    message: str
    available_models: list[str]
    missing_models: list[str]
    actual_model: str | None = None


class ModelsClient(Protocol):
    def models(self) -> list[str]: ...


ClientFactory = Callable[[Settings], ModelsClient]


class ApiConfigurationService:
    def __init__(
        self,
        path: Path,
        credentials: CredentialStore,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.path = path.resolve()
        self.credentials = credentials
        self.credential_provider = DesktopCredentialProvider(credentials, environ)

    def load(self) -> ApiConfiguration:
        if not self.path.is_file():
            return ApiConfiguration()
        try:
            payload = yaml.safe_load(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ApiConfigurationError("API configuration must be a YAML object.")
            return ApiConfiguration.model_validate(payload)
        except ApiConfigurationError:
            raise
        except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
            raise ApiConfigurationError("API configuration is invalid or unreadable.") from exc

    def save(self, configuration: ApiConfiguration) -> None:
        payload = configuration.model_dump(mode="json")
        temporary_path: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                delete=False,
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
            ) as temporary:
                temporary_path = Path(temporary.name)
                yaml.safe_dump(payload, temporary, allow_unicode=True, sort_keys=False)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, self.path)
            temporary_path = None
        except OSError as exc:
            raise ApiConfigurationError("Could not save API configuration.") from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def has_api_key(self) -> bool:
        try:
            self.credential_provider.get_deepseek_api_key()
            return True
        except MissingCredentialError:
            return False
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc

    def has_saved_api_key(self) -> bool:
        try:
            return self.credential_provider.has_saved_api_key()
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc

    def has_session_api_key(self) -> bool:
        return self.credential_provider.has_session_api_key()

    def set_session_api_key(self, api_key: str) -> None:
        try:
            self.credential_provider.set_session_api_key(api_key)
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc

    def clear_session_api_key(self) -> None:
        self.credential_provider.clear_session_api_key()

    def set_api_key(self, api_key: str) -> None:
        try:
            self.credential_provider.save_api_key(api_key)
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc

    def delete_api_key(self) -> None:
        try:
            self.credential_provider.delete_api_key()
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc

    def runtime_settings(self, model: str) -> Settings:
        try:
            api_key = self.credential_provider.get_deepseek_api_key()
        except CredentialStoreError as exc:
            raise ConfigurationError(str(exc)) from exc
        configuration = self.load()
        return Settings(api_key=api_key, base_url=configuration.base_url, model=model)

    def test_connection(
        self,
        configuration: ApiConfiguration | None = None,
        api_key: str | None = None,
        client_factory: ClientFactory = DeepSeekClient,
    ) -> ConnectivityResult:
        configuration = configuration or self.load()
        try:
            resolved_key = api_key.strip() if api_key is not None else self.credential_provider.get_deepseek_api_key()
            if not resolved_key:
                raise CredentialStoreError('尚未配置 DeepSeek API Key，请前往“设置 → 模型与 API”完成配置。')
            settings = Settings(resolved_key, configuration.base_url, configuration.models.writer)
            available = client_factory(settings).models()
        except CredentialStoreError as exc:
            raise ApiConfigurationError(str(exc)) from exc
        except AuthenticationError as exc:
            raise ApiConfigurationError("认证失败，请检查 DeepSeek API Key。") from exc
        except RequestTimeoutError as exc:
            raise ApiConfigurationError("连接超时，请检查网络或 API 地址。") from exc
        except NetworkError as exc:
            raise ApiConfigurationError("网络连接失败或 API 地址不可用。") from exc
        except RateLimitError as exc:
            raise ApiConfigurationError("DeepSeek 服务限流，请稍后重试。") from exc
        except ServiceError as exc:
            raise ApiConfigurationError("DeepSeek 服务暂时不可用。") from exc
        except DeepSeekWriterError as exc:
            raise ApiConfigurationError(redact_error(exc, secrets=[resolved_key])) from exc
        except Exception as exc:
            raise ApiConfigurationError(f"连接测试失败：{redact_error(exc, secrets=[resolved_key])}") from exc
        configured = list(dict.fromkeys(configuration.models.model_dump().values()))
        missing = [model for model in configured if model not in available]
        if missing:
            return ConnectivityResult(
                success=False,
                message="API connected, but one or more configured models are unavailable.",
                available_models=available,
                missing_models=missing,
                actual_model=configuration.models.writer if configuration.models.writer in available else None,
            )
        return ConnectivityResult(
            success=True,
            message="API connection and configured models verified.",
            available_models=available,
            missing_models=[],
            actual_model=configuration.models.writer,
        )


def default_api_config_path() -> Path:
    appdata = os.getenv("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return (base / "DeepSeekWriterStudio" / "config.yaml").resolve()

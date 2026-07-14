from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from deepseek_writer.client import (
    AuthenticationError,
    ConfigurationError,
    NetworkError,
    RateLimitError,
    RequestTimeoutError,
)
from deepseek_writer.config import Settings, use_runtime_settings
from deepseek_writer.cli import request_generation
from deepseek_writer.pipeline import PipelineReport
from deepseek_writer.services.api_configuration import (
    ApiConfiguration,
    ApiConfigurationError,
    ApiConfigurationService,
    ApiModelConfiguration,
    default_api_config_path,
)
from deepseek_writer.services.credentials import InMemoryCredentialStore
from deepseek_writer.services.workflow import DeepSeekWorkflowBackend
import deepseek_writer.services.workflow as workflow_module


class FakeModelsClient:
    def __init__(self, settings: Settings, models: list[str]) -> None:
        self.settings = settings
        self._models = models

    def models(self) -> list[str]:
        return self._models


def service(tmp_path: Path, secret: str | None = None) -> ApiConfigurationService:
    return ApiConfigurationService(
        tmp_path / "config" / "api.yaml",
        InMemoryCredentialStore(secret),
        environ={},
    )


def test_yaml_round_trip_excludes_api_key(tmp_path: Path) -> None:
    configuration_service = service(tmp_path)
    configuration = ApiConfiguration(
        base_url="https://gateway.example.test/",
        models=ApiModelConfiguration(
            writer="writer-model",
            critic="critic-model",
            evaluator="evaluator-model",
            review_context_builder="context-model",
            state_extractor="state-model",
        ),
    )

    configuration_service.save(configuration)
    configuration_service.set_api_key("mock-secret-key")

    saved_text = configuration_service.path.read_text(encoding="utf-8")
    assert "mock-secret-key" not in saved_text
    assert "api_key" not in saved_text.lower()
    assert configuration_service.load() == configuration.model_copy(update={"base_url": "https://gateway.example.test"})
    assert configuration_service.has_api_key() is True


def test_api_key_can_be_deleted_without_changing_yaml(tmp_path: Path) -> None:
    configuration_service = service(tmp_path, "mock-secret-key")
    configuration_service.save(ApiConfiguration())
    original = configuration_service.path.read_bytes()

    configuration_service.delete_api_key()

    assert configuration_service.has_api_key() is False
    assert configuration_service.path.read_bytes() == original


def test_runtime_settings_require_credential_and_do_not_mutate_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-key")
    configuration_service = service(tmp_path, "credential-key")
    configuration_service.save(ApiConfiguration(base_url="https://gateway.example.test"))
    runtime = configuration_service.runtime_settings("writer-model")

    with use_runtime_settings(runtime):
        assert Settings.from_env() == Settings("credential-key", "https://gateway.example.test", "writer-model")

    assert Settings.from_env().api_key == "environment-key"

    empty_service = service(tmp_path / "empty")
    with pytest.raises(ConfigurationError, match="设置 → 模型与 API"):
        empty_service.runtime_settings("writer-model")


def test_desktop_backend_injects_credential_only_for_core_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    configuration_service = service(tmp_path, "credential-key")
    configuration_service.save(ApiConfiguration(base_url="https://gateway.example.test"))
    captured: list[Settings] = []

    def fake_file_task(*args: object, **kwargs: object) -> None:
        captured.append(Settings.from_env())

    monkeypatch.setattr(workflow_module, "file_task", fake_file_task)
    backend = DeepSeekWorkflowBackend(configuration_service)

    backend.generate_artifact(
        "draft",
        [tmp_path / "input.md"],
        tmp_path / "output.md",
        instruction="mock instruction",
        model="writer-model",
    )

    assert captured == [Settings("credential-key", "https://gateway.example.test", "writer-model")]
    assert Settings.from_env().api_key is None


def test_stage_model_override_preserves_configured_api_endpoint_and_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[Settings] = []

    class FakeClient:
        def __init__(self, settings: Settings) -> None:
            captured.append(settings)

        def generate(self, *args: object) -> tuple[str, object]:
            return "mock output", object()

    monkeypatch.setattr("deepseek_writer.cli.DeepSeekClient", FakeClient)
    runtime = Settings("provided-key", "https://provided-api.example.test", "writer-model")

    with use_runtime_settings(runtime):
        result = request_generation(
            "system",
            "prompt",
            "non-thinking",
            128,
            0.7,
            0.9,
            "critic-model",
            False,
        )

    assert result.text == "mock output"
    assert captured == [Settings("provided-key", "https://provided-api.example.test", "critic-model")]
    assert Settings.from_env() != runtime


def test_desktop_pipeline_uses_credential_context_without_writing_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    configuration_service = service(tmp_path, "credential-key")
    configuration_service.save(ApiConfiguration(base_url="https://gateway.example.test"))
    config = SimpleNamespace(
        output_dir=tmp_path / "pipeline-output",
        models={"writer": SimpleNamespace(model="writer-model")},
        model=None,
    )
    captured: list[Settings] = []
    sentinel = cast(PipelineReport, object())

    def fake_run_pipeline(*args: object, **kwargs: object) -> PipelineReport:
        captured.append(Settings.from_env())
        return sentinel

    monkeypatch.setattr(workflow_module, "load_pipeline_config", lambda path: config)
    monkeypatch.setattr(workflow_module, "run_pipeline", fake_run_pipeline)
    backend = DeepSeekWorkflowBackend(configuration_service)
    progress = SimpleNamespace(log=lambda message: None)

    result = backend.run_chapter(tmp_path / "pipeline.yaml", progress=progress)

    assert result is sentinel
    assert captured == [Settings("credential-key", "https://gateway.example.test", "writer-model")]
    assert Settings.from_env().api_key is None


def test_connectivity_checks_all_configured_models_without_fallback(tmp_path: Path) -> None:
    configuration_service = service(tmp_path, "credential-key")
    configuration = ApiConfiguration(
        models=ApiModelConfiguration(
            writer="writer-model",
            critic="review-model",
            evaluator="review-model",
            review_context_builder="writer-model",
            state_extractor="writer-model",
        )
    )
    configuration_service.save(configuration)
    captured: list[Settings] = []

    def available_factory(settings: Settings) -> FakeModelsClient:
        captured.append(settings)
        return FakeModelsClient(settings, ["writer-model", "review-model"])

    passed = configuration_service.test_connection(client_factory=available_factory)

    assert passed.success is True
    assert passed.missing_models == []
    assert captured[0].model == "writer-model"

    failed = configuration_service.test_connection(
        client_factory=lambda settings: FakeModelsClient(settings, ["writer-model"])
    )
    assert failed.success is False
    assert failed.missing_models == ["review-model"]


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (AuthenticationError("unsafe"), "认证失败"),
        (RequestTimeoutError("unsafe"), "连接超时"),
        (NetworkError("unsafe"), "网络连接失败"),
        (RateLimitError("unsafe"), "服务限流"),
    ],
)
def test_connectivity_errors_are_categorized_and_redacted(
    tmp_path: Path, error: Exception, message: str
) -> None:
    configuration_service = service(tmp_path, "credential-key")

    def failing_factory(settings: Settings) -> FakeModelsClient:
        raise error

    with pytest.raises(ApiConfigurationError, match=message) as caught:
        configuration_service.test_connection(client_factory=failing_factory)

    assert "credential-key" not in str(caught.value)


def test_connectivity_uses_unsaved_key_and_configuration_without_persisting_them(tmp_path: Path) -> None:
    configuration_service = service(tmp_path)
    configuration = ApiConfiguration(
        base_url="https://unsaved.example.test",
        models=ApiModelConfiguration(writer="unsaved-writer"),
    )
    captured: list[Settings] = []

    def factory(settings: Settings) -> FakeModelsClient:
        captured.append(settings)
        return FakeModelsClient(settings, list(dict.fromkeys(configuration.models.model_dump().values())))

    result = configuration_service.test_connection(configuration, "unsaved-key", factory)

    assert result.success is True
    assert result.actual_model == "unsaved-writer"
    assert captured == [Settings("unsaved-key", "https://unsaved.example.test", "unsaved-writer")]
    assert configuration_service.has_saved_api_key() is False
    assert configuration_service.path.exists() is False


def test_unexpected_connectivity_error_redacts_current_key_and_authorization_header(tmp_path: Path) -> None:
    configuration_service = service(tmp_path)
    secret = "arbitrary-test-secret"

    def failing_factory(settings: Settings) -> FakeModelsClient:
        raise RuntimeError(f"Authorization: Bearer {secret}; api_key={secret}")

    with pytest.raises(ApiConfigurationError) as caught:
        configuration_service.test_connection(
            ApiConfiguration(),
            secret,
            failing_factory,
        )

    message = str(caught.value)
    assert secret not in message
    assert "Authorization" not in message


def test_default_api_configuration_path_uses_appdata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))

    assert default_api_config_path() == (tmp_path / "DeepSeekWriterStudio" / "config.yaml").resolve()


@pytest.mark.parametrize(
    "payload",
    [
        "- not-an-object\n",
        "base_url: ftp://example.test\n",
        "base_url: https://user:secret@example.test\n",
        "models:\n  writer: deepseek-chat\n",
    ],
)
def test_invalid_yaml_configuration_is_rejected(tmp_path: Path, payload: str) -> None:
    configuration_service = service(tmp_path)
    configuration_service.path.parent.mkdir(parents=True)
    configuration_service.path.write_text(payload, encoding="utf-8")

    with pytest.raises(ApiConfigurationError, match="invalid|object"):
        configuration_service.load()

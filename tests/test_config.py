from deepseek_writer.config import DEFAULT_BASE_URL, Settings


def test_settings_use_environment(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.test")
    assert Settings.from_env().api_key == "test-key"
    assert Settings.from_env().base_url == "https://example.test"


def test_default_base_url(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    assert Settings.from_env().base_url == DEFAULT_BASE_URL

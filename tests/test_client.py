import pytest

from deepseek_writer.client import DeepSeekClient, WriterError
from deepseek_writer.config import Settings


def test_missing_key_is_explicit():
    with pytest.raises(WriterError, match="DEEPSEEK_API_KEY"):
        DeepSeekClient(Settings(None, "https://example.test", "deepseek-v4-flash"))


@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-reasoner"])
def test_legacy_models_are_rejected(model):
    with pytest.raises(WriterError, match="deprecated"):
        DeepSeekClient(Settings("test", "https://example.test", model))

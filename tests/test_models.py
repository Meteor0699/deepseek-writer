from deepseek_writer.client import DeepSeekClient


def test_model_list_is_mapped_without_network(monkeypatch):
    client = object.__new__(DeepSeekClient)
    client.client = type(
        "Client",
        (),
        {
            "models": type(
                "Models",
                (),
                {"list": lambda self: type("R", (), {"data": [type("M", (), {"id": "deepseek-v4-flash"})()]})()},
            )()
        },
    )()
    assert client.models() == ["deepseek-v4-flash"]

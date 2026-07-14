from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from deepseek_writer import client as client_module
from deepseek_writer.client import ModelUnavailableError
from deepseek_writer.config import Settings, use_runtime_settings
from deepseek_writer.evaluation import EvaluationError, evaluate_model
from deepseek_writer.schemas import EvaluationCandidate, EvaluationRubric


def make_rubric() -> EvaluationRubric:
    return EvaluationRubric.model_validate(
        {
            "dimensions": [
                {"name": "logic", "description": "Logical consistency", "weight": 3},
                {"name": "language", "description": "Natural language", "weight": 1},
            ]
        }
    )


def make_candidates() -> list[EvaluationCandidate]:
    return [
        EvaluationCandidate(id="candidate-a", text="Candidate A complete private body text."),
        EvaluationCandidate(id="candidate-b", text="Candidate B complete private body text."),
    ]


def score(dimension: str, value: float, confidence: float = 0.8, rationale: str = "brief rationale") -> dict[str, object]:
    return {
        "dimension": dimension,
        "score": value,
        "confidence": confidence,
        "rationale": rationale,
        "heuristic": False,
    }


def candidate_result(candidate_id: str, logic: float, language: float) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "scores": [score("logic", logic), score("language", language)],
        "weighted_total": 0,
        "strengths": ["focused"],
        "weaknesses": ["needs review"],
        "issues": [],
        "suggestions": [{"priority": "medium", "message": "revise carefully"}],
    }


def valid_response() -> dict[str, object]:
    return {
        "candidates": [candidate_result("candidate-a", 90, 70), candidate_result("candidate-b", 50, 90)],
        "ranking": [["candidate-b"], ["candidate-a"]],
    }


class FakeDeepSeekClient:
    response_text = json.dumps(valid_response())
    calls: list[tuple[object, ...]] = []
    settings_calls: list[Settings] = []

    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings_calls.append(settings)

    def generate(self, *args: object) -> tuple[str, object]:
        self.calls.append(args)
        return self.response_text, object()


def install_fake(monkeypatch: pytest.MonkeyPatch, response: object) -> None:
    FakeDeepSeekClient.response_text = response if isinstance(response, str) else json.dumps(response)
    FakeDeepSeekClient.calls = []
    FakeDeepSeekClient.settings_calls = []
    monkeypatch.setattr("deepseek_writer.evaluation.DeepSeekClient", FakeDeepSeekClient)


def test_model_evaluation_validates_json_and_recomputes_totals_and_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake(monkeypatch, valid_response())
    report = evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash")
    assert report.evaluation_mode == "model"
    assert report.objective_truth is False
    assert report.candidates[0].weighted_total == 85
    assert report.candidates[1].weighted_total == 60
    assert report.ranking == [["candidate-a"], ["candidate-b"]]
    assert FakeDeepSeekClient.calls[0][1:] == ("thinking", 4096, None, None, "json")


def test_model_evaluation_request_includes_complete_response_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake(monkeypatch, valid_response())

    evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash")

    messages = FakeDeepSeekClient.calls[0][0]
    assert isinstance(messages, list)
    request = json.loads(messages[1]["content"])
    schema = request["response_contract"]["json_schema"]
    assert set(schema["properties"]) == {"candidates", "ranking", "review_context_validation"}
    assert "ModelCandidateEvaluation" in schema["$defs"]


def test_model_evaluation_preserves_configured_api_when_selecting_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake(monkeypatch, valid_response())
    runtime = Settings("provided-key", "https://provided-api.example.test", "writer-model")

    with use_runtime_settings(runtime):
        evaluate_model(make_candidates(), make_rubric(), "evaluator-model")

    assert FakeDeepSeekClient.settings_calls == [
        Settings("provided-key", "https://provided-api.example.test", "evaluator-model")
    ]


def test_model_tie_is_computed_locally_and_preserves_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    response = {
        "candidates": [candidate_result("candidate-a", 80, 80), candidate_result("candidate-b", 80, 80)],
        "ranking": [["candidate-b"], ["candidate-a"]],
    }
    install_fake(monkeypatch, response)
    assert evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash").ranking == [
        ["candidate-a", "candidate-b"]
    ]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("not json", "strict JSON"),
        ("", "strict JSON"),
        ("```json\n{}\n```", "strict JSON"),
        ([], "top level"),
        ({}, "schema validation"),
        ({"candidates": [candidate_result("candidate-a", 90, 70)]}, "candidate set"),
        (
            {
                "candidates": [
                    candidate_result("candidate-a", 90, 70),
                    candidate_result("candidate-b", 50, 90),
                    candidate_result("candidate-extra", 50, 50),
                ]
            },
            "candidate set",
        ),
        (
            {"candidates": [candidate_result("candidate-a", 90, 70), candidate_result("candidate-a", 50, 90)]},
            "candidate set",
        ),
        (
            {
                "candidates": [
                    {**candidate_result("candidate-a", 90, 70), "scores": [score("logic", 90)]},
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "do not match rubric",
        ),
        (
            {
                "candidates": [
                    {**candidate_result("candidate-a", 90, 70), "scores": [score("logic", 90), score("logic", 70)]},
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "duplicate dimensions",
        ),
        (
            {
                "candidates": [
                    {**candidate_result("candidate-a", 90, 70), "scores": [score("logic", 90), score("unknown", 70)]},
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "do not match rubric",
        ),
        (
            {
                "candidates": [
                    {
                        **candidate_result("candidate-a", 90, 70),
                        "issues": [{"dimension": "unknown", "severity": "low", "message": "brief"}],
                    },
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "unknown review dimension",
        ),
        (
            {
                "candidates": [
                    {**candidate_result("candidate-a", 90, 70), "scores": [score("logic", 101), score("language", 70)]},
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "outside the rubric range",
        ),
        (
            {
                "candidates": [
                    {**candidate_result("candidate-a", 90, 70), "scores": [score("logic", 90, 2), score("language", 70)]},
                    candidate_result("candidate-b", 50, 90),
                ]
            },
            "schema validation",
        ),
    ],
)
def test_model_response_validation_rejects_invalid_results(
    monkeypatch: pytest.MonkeyPatch, response: object, message: str
) -> None:
    install_fake(monkeypatch, response)
    with pytest.raises(EvaluationError, match=message):
        evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash")


def test_model_report_redacts_credentials_and_candidate_bodies(monkeypatch: pytest.MonkeyPatch) -> None:
    candidates = make_candidates()
    response = valid_response()
    first = response["candidates"][0]
    assert isinstance(first, dict)
    first["strengths"] = ["Authorization: Bearer sk-test-secret-key"]
    scores = first["scores"]
    assert isinstance(scores, list) and isinstance(scores[0], dict)
    scores[0]["rationale"] = candidates[0].text
    install_fake(monkeypatch, response)
    encoded = evaluate_model(candidates, make_rubric(), "deepseek-v4-flash").model_dump_json()
    assert "sk-test-secret-key" not in encoded
    assert "Authorization: Bearer" not in encoded
    assert candidates[0].text not in encoded


def test_model_mode_uses_mocked_client_models_validation_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_text = json.dumps(valid_response())
    calls = {"models": 0, "chat": 0}

    class Models:
        def list(self) -> object:
            calls["models"] += 1
            return SimpleNamespace(data=[SimpleNamespace(id="deepseek-v4-flash")])

    class Completions:
        def create(self, **kwargs: object) -> object:
            calls["chat"] += 1
            return SimpleNamespace(
                model="deepseek-v4-flash",
                choices=[SimpleNamespace(message=SimpleNamespace(content=response_text))],
            )

    class FakeOpenAI:
        def __init__(self, **kwargs: Any):
            assert kwargs["max_retries"] == 0
            self.models = Models()
            self.chat = SimpleNamespace(completions=Completions())

    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-only-key")
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)

    report = evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash")

    assert report.evaluation_mode == "model"
    assert calls == {"models": 1, "chat": 1}


def test_model_unavailable_fails_without_chat_or_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"models": 0, "chat": 0}

    class Models:
        def list(self) -> object:
            calls["models"] += 1
            return SimpleNamespace(data=[SimpleNamespace(id="another-model")])

    class Completions:
        def create(self, **kwargs: object) -> object:
            calls["chat"] += 1
            raise AssertionError("chat must not run for an unavailable model")

    class FakeOpenAI:
        def __init__(self, **kwargs: Any):
            self.models = Models()
            self.chat = SimpleNamespace(completions=Completions())

    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-only-key")
    monkeypatch.setattr(client_module, "OpenAI", FakeOpenAI)

    with pytest.raises(ModelUnavailableError, match="unavailable"):
        evaluate_model(make_candidates(), make_rubric(), "deepseek-v4-flash")
    assert calls == {"models": 1, "chat": 0}

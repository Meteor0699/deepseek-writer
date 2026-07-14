from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.schemas import ChapterState
from deepseek_writer.state import (
    StateValidationError,
    StateWriteError,
    load_chapter_state,
    parse_chapter_state,
    write_chapter_state_atomic,
)


def valid_state_data() -> dict[str, object]:
    return {
        "world_settings": ["沿海小城"],
        "character_profiles": {"林夏": "档案员", "周明": "调查员"},
        "character_relationships": ["林夏与周明是调查搭档"],
        "events": ["车站时钟停止"],
        "timeline": ["第一天夜间"],
        "locations": ["旧车站"],
        "foreshadows": ["停止的时钟"],
        "resolved_foreshadows": [],
        "unresolved_foreshadows": ["停止的时钟"],
        "character_goals": {"林夏": "查明异常"},
        "character_known_information": {"林夏": ["时钟停在十二点"]},
        "character_unknown_information": {"林夏": ["幕后人物身份"]},
        "protected_facts": ["林夏不知道幕后人物身份"],
        "next_chapter_beats": ["核对值班记录"],
    }


def encode(data: object) -> str:
    return json.dumps(data, ensure_ascii=False)


def test_parse_chapter_state_upgrades_legacy_string_profiles() -> None:
    state = parse_chapter_state(encode(valid_state_data()))

    profile = state.character_profiles["林夏"]
    assert profile.identity == "档案员"
    assert profile.personality == []
    assert profile.current_state == {}


def test_parse_chapter_state_accepts_structured_character_profiles() -> None:
    data = valid_state_data()
    data["character_profiles"] = {
        "沈砚": {
            "identity": "城市数据修复员",
            "personality": ["谨慎", "固执"],
            "motivation": "查清档案异常",
            "knowledge": ["死亡证明的元数据损坏"],
            "relationships": {"林若华": "母亲"},
            "current_state": {"location": "城市档案馆", "condition": "疲惫"},
            "items": ["死亡证明"],
        }
    }
    data["character_relationships"] = []
    data["character_goals"] = {"沈砚": "查清异常"}
    data["character_known_information"] = {"沈砚": ["档案存在损坏"]}
    data["character_unknown_information"] = {"沈砚": ["签名来源"]}

    state = parse_chapter_state(encode(data))

    profile = state.character_profiles["沈砚"]
    assert profile.identity == "城市数据修复员"
    assert profile.personality == ["谨慎", "固执"]
    assert profile.relationships == {"林若华": "母亲"}
    assert profile.current_state["location"] == "城市档案馆"
    assert profile.items == ["死亡证明"]


def test_structured_character_profile_schema_error_has_precise_location() -> None:
    data = valid_state_data()
    data["character_profiles"] = {"沈砚": {"personality": "谨慎"}}

    with pytest.raises(
        StateValidationError,
        match=r"ChapterState Schema validation failed at character_profiles\.沈砚\.personality",
    ):
        parse_chapter_state(encode(data))


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json",
        "```json\n{}\n```",
        "explanation {}",
        "{} trailing",
        "{} {}",
        "{",
        "[]",
        "null",
        "NaN",
        '{"world_settings": [], "world_settings": []}',
    ],
)
def test_parse_chapter_state_rejects_non_strict_json(raw: str) -> None:
    with pytest.raises(StateValidationError):
        parse_chapter_state(raw)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda data: data.pop("timeline"),
        lambda data: data.update({"extra": []}),
        lambda data: data.update({"locations": "旧车站"}),
        lambda data: data.update({"locations": [1]}),
        lambda data: data.update({"character_profiles": []}),
        lambda data: data.update({"character_profiles": {"林夏": 1}}),
        lambda data: data.update({"timeline": {"first": "第一天"}}),
        lambda data: data.update({"foreshadows": {"clock": "停止"}}),
        lambda data: data.update({"character_known_information": {"林夏": "秘密"}}),
        lambda data: data.update({"character_known_information": {"林夏": [1]}}),
        lambda data: data.update({"next_chapter_beats": "核对记录"}),
    ],
)
def test_parse_chapter_state_rejects_schema_violations(mutation: object) -> None:
    data = valid_state_data()
    assert callable(mutation)
    mutation(data)

    with pytest.raises(StateValidationError, match="Schema validation failed"):
        parse_chapter_state(encode(data))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("locations", ["旧车站", " 旧车站 "]),
        ("events", ["时钟停止", "时钟停止"]),
        ("timeline", ["第一天", "第一天"]),
        ("next_chapter_beats", ["查记录", " 查记录 "]),
        ("resolved_foreshadows", ["停止的时钟"]),
        ("character_relationships", ["林夏独自调查"]),
        ("character_goals", {"陌生人": "离开"}),
        ("character_known_information", {"陌生人": ["秘密"]}),
        ("character_unknown_information", {"陌生人": ["秘密"]}),
        ("character_profiles", {"林夏": "档案员", " 林夏 ": "重复人物"}),
        ("world_settings", [" "]),
    ],
)
def test_parse_chapter_state_rejects_consistency_violations(field: str, value: object) -> None:
    data = valid_state_data()
    data[field] = value

    with pytest.raises(StateValidationError, match="consistency validation failed"):
        parse_chapter_state(encode(data))


def test_parse_chapter_state_allows_empty_collections() -> None:
    data = {key: {} if isinstance(value, dict) else [] for key, value in valid_state_data().items()}

    state = parse_chapter_state(encode(data))

    assert state == ChapterState.model_validate(data)


def test_parse_error_does_not_echo_raw_sensitive_response() -> None:
    raw = "not json sk-test-secret-key 完整用户提示词 完整系统提示词"

    with pytest.raises(StateValidationError) as captured:
        parse_chapter_state(raw)

    message = str(captured.value)
    assert "sk-test-secret-key" not in message
    assert "完整用户提示词" not in message
    assert "完整系统提示词" not in message


def test_load_chapter_state_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(encode(valid_state_data()), encoding="utf-8-sig")

    assert load_chapter_state(path).locations == ["旧车站"]


def test_write_chapter_state_atomic_is_stable_utf8(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    state = parse_chapter_state(encode(valid_state_data()))

    write_chapter_state_atomic(state, path)

    raw = path.read_text(encoding="utf-8")
    assert "林夏" in raw
    assert "\\u6797" not in raw
    assert raw.endswith("\n")
    assert load_chapter_state(path) == state


def test_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    original = b'{"old":"state"}\n'
    path.write_bytes(original)
    state = parse_chapter_state(encode(valid_state_data()))

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("mock replace failure")

    monkeypatch.setattr("deepseek_writer.state.os.replace", fail_replace)

    with pytest.raises(StateWriteError) as captured:
        write_chapter_state_atomic(state, path)

    assert isinstance(captured.value.__cause__, OSError)
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".chapter-state-*.tmp")) == []

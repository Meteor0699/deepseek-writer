import json

import pytest

from deepseek_writer.outline import OutlineParseError, outline_generation_instruction, parse_outline_response


def valid_outline_json() -> str:
    return json.dumps(
        {
            "title": "雨夜时钟",
            "main_plot": "林夏追查停摆的时钟。",
            "volumes": [
                {
                    "name": "第一卷",
                    "chapters": [{"chapter": 1, "title": "停摆", "beat": "林夏进入旧车站。"}],
                }
            ],
        },
        ensure_ascii=False,
    )


def test_outline_parser_accepts_normal_json() -> None:
    outline = parse_outline_response(valid_outline_json())

    assert outline.title == "雨夜时钟"
    assert outline.volumes[0].chapters[0].beat == "林夏进入旧车站。"
    assert outline.model_extra == {"main_plot": "林夏追查停摆的时钟。"}


def test_outline_parser_accepts_bom_and_json_code_fence() -> None:
    outline = parse_outline_response(f"\ufeff  ```json\n{valid_outline_json()}\n```  ")

    assert outline.title == "雨夜时钟"


def test_outline_parser_extracts_first_json_object_from_explanation() -> None:
    outline = parse_outline_response(f"以下是总纲：\n{valid_outline_json()}\n以上为规划说明。")

    assert outline.volumes[0].name == "第一卷"


def test_outline_parser_reports_missing_field_location() -> None:
    with pytest.raises(OutlineParseError, match=r"missing field: volumes"):
        parse_outline_response('{"title":"缺少卷结构"}')


def test_outline_parser_reports_schema_error_without_response_content() -> None:
    raw = '{"title":"secret-response-text","volumes":"wrong"}'

    with pytest.raises(OutlineParseError) as captured:
        parse_outline_response(raw)

    assert "schema validation error: volumes" in str(captured.value)
    assert "secret-response-text" not in str(captured.value)


def test_outline_prompt_forbids_non_json_output_and_retry_is_explicit() -> None:
    initial = outline_generation_instruction()
    retry = outline_generation_instruction(retry=True)

    assert "Return ONLY one JSON object" in initial
    assert "Do not output Markdown" in initial
    assert "Do not use ```json" in initial
    assert "If the output is not valid JSON, the request is considered failed." in initial
    assert retry.startswith("Previous output was not valid strict JSON.")

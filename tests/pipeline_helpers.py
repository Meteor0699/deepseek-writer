from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from deepseek_writer.evaluation import load_rubric
from deepseek_writer.pipeline import PipelineOperations
from deepseek_writer.schemas import (
    CandidateEvaluation,
    DimensionScore,
    EvaluationIssue,
    EvaluationReport,
    EvaluationSuggestion,
)
from deepseek_writer.state import parse_chapter_state, write_chapter_state_atomic


def valid_state_data() -> dict[str, object]:
    return {
        "world_settings": ["沿海小城"],
        "character_profiles": {"林夏": "档案员", "周明": "调查员"},
        "character_relationships": ["林夏与周明是搭档"],
        "events": ["时钟停止"],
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


def base_config() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "project_name": "雾城档案",
        "chapter_id": "chapter-001",
        "chapter_brief": "brief.md",
        "state_input": "state.json",
        "output_dir": "run",
        "model": "deepseek-v4-flash",
        "system_prompt_file": None,
        "evaluation_mode": "local",
        "evaluation_model": None,
        "rubric": "rubric.yaml",
        "min_score": 75,
        "max_revisions": 2,
        "tie_tolerance": 0.01,
        "commit_state": False,
        "state_output": None,
    }


SAFE_CHAPTER_TEXT = (
    "林夏推开旧车站生锈的侧门，潮湿的风卷着雨丝落在废弃站台上。"
    "周明检查值班室留下的登记簿，发现最后一页记录的日期与墙上日历并不一致。"
    "两人沿着停摆时钟下方的电缆逐段排查，没有擅自改变现场任何物品。"
    "远处传来短促的金属碰撞声，他们先记录方向，再决定前往封闭候车室查看。"
    "林夏提醒周明，现有证据只能说明时钟被人为断电，尚不足以确认幕后人物身份。"
    "他们约定核对监控和交接记录后再形成结论，并把所有疑点写进临时调查日志。"
)


def create_inputs(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "brief.md").write_text("本章目标：调查停止的时钟。", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps(valid_state_data(), ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "rubric.yaml").write_text(
        yaml.safe_dump(
            {"dimensions": [{"name": "logic", "description": "Logical consistency", "weight": 1}]},
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


def write_config(
    tmp_path: Path,
    data: dict[str, object] | None = None,
    *,
    suffix: str = ".yaml",
    bom: bool = False,
) -> Path:
    create_inputs(tmp_path)
    config = data or base_config()
    path = tmp_path / f"pipeline{suffix}"
    text = json.dumps(config, ensure_ascii=False) if suffix == ".json" else yaml.safe_dump(config, allow_unicode=True)
    path.write_text(text, encoding="utf-8-sig" if bom else "utf-8")
    return path


class MockPipelineOperations:
    def __init__(
        self,
        scores: list[float],
        *,
        fail_stage: str | None = None,
        invalid_state: bool = False,
        polished_text: str | None = None,
        issues: list[EvaluationIssue] | None = None,
        suggestions: list[EvaluationSuggestion] | None = None,
        warnings: list[str] | None = None,
        low_confidence: bool = False,
        usages: list[dict[str, int]] | None = None,
        invalid_critique: bool = False,
        fail_evaluation_call: int | None = None,
        review_context: dict[str, object] | None = None,
    ):
        self.scores = list(scores)
        self.fail_stage = fail_stage
        self.invalid_state = invalid_state
        self.polished_text = polished_text
        self.issues = issues or []
        self.suggestions = suggestions or []
        self.warnings = warnings or ["mock evaluation"]
        self.low_confidence = low_confidence
        self.calls: list[str] = []
        self.writer_models: list[object] = []
        self.usages = list(usages or [])
        self.system_messages: list[str | None] = []
        self.user_messages: list[str] = []
        self.invalid_critique = invalid_critique
        self.evaluation_system_prompts: list[str | None] = []
        self.fail_evaluation_call = fail_evaluation_call
        self.review_context = review_context
        self.evaluation_review_contexts: list[dict[str, object] | None] = []
        self.extract_state_modes: list[object] = []

    def _response(self) -> object:
        usage = self.usages.pop(0) if self.usages else None
        return SimpleNamespace(usage=usage)

    def file_task(self, *args: object, **kwargs: object) -> object:
        stage = str(args[0])
        self.calls.append(stage)
        self.writer_models.append(kwargs.get("model"))
        self.system_messages.append(kwargs.get("system") if isinstance(kwargs.get("system"), str) else None)
        self.user_messages.append(str(args[4]))
        if self.fail_stage == stage:
            raise RuntimeError("Authorization: Bearer sk-test-secret-key 完整章节正文 完整提示词")
        output = args[2]
        assert isinstance(output, Path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if stage == "critique":
            text = "not json" if self.invalid_critique else json.dumps(
                {
                    "summary": "mock critique",
                    "strengths": ["canon preserved"],
                    "issues": [],
                    "rewrite_priorities": [],
                    "confidence": 0.9,
                },
                ensure_ascii=False,
            )
        elif stage == "build-review-context":
            if self.review_context is None:
                raise RuntimeError("mock review context was not configured")
            text = json.dumps(self.review_context, ensure_ascii=False)
        else:
            text = self.polished_text if stage == "polish" and self.polished_text is not None else SAFE_CHAPTER_TEXT
        output.write_text(text, encoding="utf-8")
        return SimpleNamespace(response=self._response())

    def evaluate(
        self,
        candidates: Path,
        rubric: Path,
        *,
        mode: str,
        model: str | None,
        system_prompt: str | None = None,
        thinking_mode: str = "thinking",
        review_context: dict[str, object] | None = None,
    ) -> object:
        self.evaluation_system_prompts.append(system_prompt)
        self.evaluation_review_contexts.append(review_context)
        _ = thinking_mode
        self.calls.append(f"eval:{mode}:{model}")
        if self.fail_evaluation_call == len(self.evaluation_system_prompts):
            raise RuntimeError("mock review failure")
        if self.fail_stage == "eval":
            raise RuntimeError("sk-test-secret-key 完整章节正文")
        score = self.scores.pop(0)
        loaded_rubric = load_rubric(rubric)
        scores = (
            [
                DimensionScore(
                    dimension="logic",
                    score=50,
                    normalized_score=50,
                    confidence=0.1,
                    rationale="local heuristic only",
                    heuristic=True,
                )
            ]
            if self.low_confidence
            else []
        )
        report = EvaluationReport(
            evaluation_mode="model" if mode == "model" else "local_rules",
            rubric=loaded_rubric,
            candidates=[
                CandidateEvaluation(
                    candidate_id="chapter-001",
                    scores=scores,
                    weighted_total=score,
                    strengths=[],
                    weaknesses=[],
                    issues=self.issues,
                    suggestions=self.suggestions,
                )
            ],
            ranking=[["chapter-001"]],
            warnings=self.warnings,
        )
        return (report, self._response()) if mode == "model" else report

    def extract_state(self, *args: object, **kwargs: object) -> object:
        self.calls.append("extract-state")
        self.writer_models.append(kwargs.get("model"))
        self.extract_state_modes.append(kwargs.get("mode"))
        self.system_messages.append(kwargs.get("system") if isinstance(kwargs.get("system"), str) else None)
        self.user_messages.append(str(kwargs.get("user_prompt", "")))
        if self.fail_stage == "extract-state":
            raise RuntimeError("sk-test-secret-key 完整章节正文")
        output = args[2]
        assert isinstance(output, Path)
        if self.invalid_state:
            parse_chapter_state("not json sk-test-secret-key 完整章节正文")
        state = parse_chapter_state(json.dumps(valid_state_data(), ensure_ascii=False))
        write_chapter_state_atomic(state, output)
        return SimpleNamespace(response=self._response())

    def operations(self) -> PipelineOperations:
        return PipelineOperations(
            file_task=self.file_task,
            evaluate=self.evaluate,
            extract_state=self.extract_state,
        )

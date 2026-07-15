from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineReport, PipelineStageResult
from deepseek_writer.services.controller import StudioTaskController, TaskContext
from deepseek_writer.services.api_configuration import ApiConfiguration, ApiModelConfiguration
from deepseek_writer.services.review_data import load_review_snapshot
from deepseek_writer.services.workflow import (
    CreationWorkflow,
    DeepSeekWorkflowBackend,
    WorkflowError,
    _select_chapter_run,
)
from deepseek_writer.state import load_chapter_state

from studio_helpers import MockStudioBackend, create_studio_project, mock_api_configuration


class OutlineSequenceBackend(MockStudioBackend):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self.responses = responses
        self.outline_instructions: list[str] = []

    def generate_artifact(
        self,
        stage: str,
        inputs: list[Path],
        output: Path,
        *,
        instruction: str,
        model: str,
        json_output: bool = False,
    ) -> None:
        if stage != "outline":
            super().generate_artifact(
                stage,
                inputs,
                output,
                instruction=instruction,
                model=model,
                json_output=json_output,
            )
            return
        self.generated.append(stage)
        self.generated_models.append(model)
        self.outline_instructions.append(instruction)
        response_index = min(len(self.outline_instructions) - 1, len(self.responses) - 1)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.responses[response_index], encoding="utf-8")


def valid_outline_response() -> str:
    return json.dumps(
        {
            "title": "雨夜时钟",
            "volumes": [
                {"name": "第一卷", "chapters": [{"chapter": 1, "beat": "林夏进入旧车站。"}]}
            ],
        },
        ensure_ascii=False,
    )


def test_desktop_pipeline_progress_uses_cooperative_control_points(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Callable
    from types import SimpleNamespace
    from typing import cast

    import deepseek_writer.services.workflow as workflow_module

    config = SimpleNamespace(output_dir=tmp_path / "output", models=None, model="writer-model")
    expected = object()
    messages: list[str] = []

    class Progress:
        def control_point(self, message: str, progress: int = 0) -> None:
            messages.append(message)

    def fake_run_pipeline(config: object, *, resume: bool, progress: Callable[[str], None]) -> object:
        assert not resume
        progress("[pipeline] draft: started")
        return expected

    monkeypatch.setattr(workflow_module, "load_pipeline_config", lambda path: config)
    monkeypatch.setattr(workflow_module, "run_pipeline", fake_run_pipeline)

    result = DeepSeekWorkflowBackend().run_chapter(
        tmp_path / "pipeline.yaml",
        progress=cast(TaskContext, Progress()),
    )

    assert result is expected
    assert messages == ["[pipeline] draft: started"]


def test_mock_workflow_generates_assets_pipeline_and_review(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()

    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert backend.generated == ["world", "characters", "outline", "chapter-plan"]
    assert backend.pipeline_calls == 1
    assert result.pipeline_status == "success"
    assert result.candidate_path is not None and result.candidate_path.is_file()
    review = load_review_snapshot(result.report_path)
    assert review.score == 88
    assert review.dimension_scores == {"logic": 88}
    assert review.suggestions[0].message == "可增强结尾钩子"
    assert repository.load(project_path).status == "review"
    controller.shutdown()


def test_invalid_outline_json_retries_then_continues_workflow(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = OutlineSequenceBackend(["not-json", valid_outline_response()])
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()

    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert result.pipeline_status == "success"
    assert backend.generated.count("outline") == 2
    assert backend.pipeline_calls == 1
    assert backend.outline_instructions[1].startswith("Previous output was not valid strict JSON.")
    saved = json.loads((project_path / "outline" / "story-outline.json").read_text(encoding="utf-8"))
    assert saved["title"] == "雨夜时钟"
    controller.shutdown()


def test_existing_invalid_outline_is_regenerated_instead_of_reused(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    outline_path = project_path / "outline" / "story-outline.json"
    outline_path.write_text("```json\n{truncated", encoding="utf-8")
    backend = OutlineSequenceBackend([valid_outline_response()])
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()

    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert result.pipeline_status == "success"
    assert backend.generated.count("outline") == 1
    assert json.loads(outline_path.read_text(encoding="utf-8"))["title"] == "雨夜时钟"
    controller.shutdown()


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("not-json", "JSON decode error"),
        ('{"title":"缺少卷结构"}', "missing field: volumes"),
        ('{"title":"错误类型","volumes":"not-a-list"}', "schema validation error: volumes"),
    ],
)
def test_invalid_outline_exhausts_retries_without_fake_artifact(
    tmp_path: Path,
    response: str,
    reason: str,
) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = OutlineSequenceBackend([response])
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()

    with pytest.raises(WorkflowError, match=reason):
        controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert backend.generated.count("outline") == 3
    assert backend.pipeline_calls == 0
    assert not (project_path / "outline" / "story-outline.json").exists()
    assert not list((project_path / "outline").glob(".story-outline.json.attempt-*.json"))
    controller.shutdown()


def test_human_approval_commits_chapter_and_validated_state(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    workflow = CreationWorkflow(repository, MockStudioBackend())
    controller = StudioTaskController()
    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    chapter = workflow.approve_chapter(project_path, result)

    assert chapter.name == "chapter-001.md"
    assert "林夏" in chapter.read_text(encoding="utf-8")
    assert load_chapter_state(project_path / "states" / "current.json").events
    project = repository.load(project_path)
    assert project.current_chapter == 1
    assert project.status == "planning"
    memory_path = project_path / "states" / "chapter-memories" / "chapter-001.json"
    memory = json.loads(memory_path.read_text(encoding="utf-8"))
    assert memory["chapter_id"] == "chapter-001"
    assert memory["detail_source"] == "state_fallback"
    assert memory["canonical_state_after"]["events"]
    controller.shutdown()


def test_successful_review_result_can_be_recovered_after_restart(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    recovered = CreationWorkflow(repository, backend).recover_review_result(project_path)

    assert recovered == result
    assert recovered is not None
    assert recovered.candidate_path is not None and recovered.candidate_path.is_file()
    assert recovered.proposed_state_path is not None and recovered.proposed_state_path.is_file()
    controller.shutdown()


def test_failed_evaluation_candidate_is_recovered_with_precise_approval_error(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    report = PipelineReport.model_validate_json(result.report_path.read_text(encoding="utf-8"))
    failed = PipelineStageResult(
        stage="eval-attempt-1",
        status="failed",
        started_at=report.updated_at,
        finished_at=report.updated_at,
        error_type="EvaluationError",
        error_message="model evaluation response failed schema validation",
    )
    result.report_path.write_text(
        report.model_copy(
            update={
                "status": "needs_human_review",
                "approval_status": "needs_human_review",
                "stages": [failed],
            }
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    assert result.proposed_state_path is not None
    result.proposed_state_path.unlink()

    recovered = CreationWorkflow(repository, backend).recover_review_result(project_path)

    assert recovered is not None
    assert recovered.pipeline_status == "needs_human_review"
    with pytest.raises(WorkflowError, match="eval-attempt-1 failed.*schema validation"):
        workflow.approve_chapter(project_path, recovered)
    controller.shutdown()


def test_next_workflow_starts_new_chapter_only_after_human_approval(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    workflow.approve_chapter(project_path, first)
    second = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert first.chapter_id == "chapter-001"
    assert second.chapter_id == "chapter-002"
    assert repository.load(project_path).current_chapter == 1
    assert backend.last_pipeline_config is not None
    continuity_brief = Path(str(backend.last_pipeline_config["chapter_brief"]))
    assert continuity_brief.name == "chapter-execution-brief.md"
    continuity_text = continuity_brief.read_text(encoding="utf-8")
    assert "Recent complete approved chapter: chapter-001" in continuity_text
    assert "Structured key-detail records for approved chapters" in continuity_text
    chapter_text = (project_path / "chapters" / "chapter-001.md").read_text(encoding="utf-8")
    assert chapter_text
    assert chapter_text in continuity_text
    controller.shutdown()


def test_later_chapter_receives_complete_approved_history_in_order(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()

    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    chapter_one = workflow.approve_chapter(project_path, first)
    chapter_one.write_text("FIRST-CHAPTER-UNIQUE-DETAIL", encoding="utf-8")
    second = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    chapter_two = workflow.approve_chapter(project_path, second)
    chapter_two.write_text("SECOND-CHAPTER-UNIQUE-DETAIL", encoding="utf-8")

    third = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert third.chapter_id == "chapter-003"
    assert backend.last_pipeline_config is not None
    continuity_brief = Path(str(backend.last_pipeline_config["chapter_brief"]))
    continuity_text = continuity_brief.read_text(encoding="utf-8")
    assert "FIRST-CHAPTER-UNIQUE-DETAIL" in continuity_text
    assert "SECOND-CHAPTER-UNIQUE-DETAIL" in continuity_text
    assert continuity_text.index("FIRST-CHAPTER-UNIQUE-DETAIL") < continuity_text.index(
        "SECOND-CHAPTER-UNIQUE-DETAIL"
    )
    controller.shutdown()


def test_continuity_context_limits_full_prose_to_latest_ten_chapters(tmp_path: Path) -> None:
    _, project_path = create_studio_project(tmp_path)
    chapters = project_path / "chapters"
    for number in range(1, 12):
        (chapters / f"chapter-{number:03d}.md").write_text(
            f"FULL-CHAPTER-{number:03d}-DETAIL", encoding="utf-8"
        )

    from deepseek_writer.services.workflow import _write_continuity_context

    context_path = _write_continuity_context(project_path, 12)

    assert context_path is not None
    text = context_path.read_text(encoding="utf-8")
    assert "FULL-CHAPTER-001-DETAIL" not in text
    for number in range(2, 12):
        assert f"FULL-CHAPTER-{number:03d}-DETAIL" in text


def test_next_run_backfills_missing_memory_for_existing_approved_chapter(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    workflow.approve_chapter(project_path, first)
    memory_path = project_path / "states" / "chapter-memories" / "chapter-001.json"
    memory_path.unlink()

    controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert memory_path.is_file()
    memory = json.loads(memory_path.read_text(encoding="utf-8"))
    assert memory["chapter_id"] == "chapter-001"
    assert memory["canonical_state_after"]["events"]
    controller.shutdown()


def test_workflow_reuses_completed_planning_artifacts_for_recovery(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    assert first.pipeline_status == "success"

    second = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert backend.generated == ["world", "characters", "outline", "chapter-plan"]
    assert backend.pipeline_calls == 2
    assert second.chapter_id == "chapter-001"
    assert (project_path / "chapters" / "chapter-001-work-2" / "pipeline-report.json").is_file()
    controller.shutdown()


def test_human_feedback_creates_revision_brief_for_new_pipeline_run(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    assert first.candidate_path is not None

    second = controller.submit(
        lambda context: workflow.run(
            project_path,
            context,
            human_feedback="加强结尾钩子，但保留现有对话。",
            revision_source=first.candidate_path,
        )
    ).future.result(timeout=5)

    assert second.chapter_id == "chapter-001"
    assert backend.last_pipeline_config is not None
    brief = Path(str(backend.last_pipeline_config["chapter_brief"]))
    assert brief.name == "human-revision-brief.md"
    revision_input = brief.read_text(encoding="utf-8")
    assert "加强结尾钩子，但保留现有对话。" in revision_input
    assert first.candidate_path.read_text(encoding="utf-8") in revision_input
    assert brief.parent.name == "chapter-001-work-2"
    controller.shutdown()


def test_workflow_reuses_legacy_review_failure_run_without_polished_candidate(tmp_path: Path) -> None:
    project_path = tmp_path / "project"
    output_dir = project_path / "chapters" / "chapter-001-work"
    output_dir.mkdir(parents=True)
    (output_dir / "pipeline-report.json").write_text(
        json.dumps(
            {
                "status": "needs_human_review",
                "stages": [
                    {"stage": "draft", "status": "success"},
                    {"stage": "critique", "status": "failed"},
                ],
            }
        ),
        encoding="utf-8",
    )

    selected_output, selected_config = _select_chapter_run(project_path, "chapter-001")

    assert selected_output == output_dir
    assert selected_config == project_path / "tasks" / "chapter-001-pipeline.yaml"


def test_workflow_uses_global_api_model_configuration_without_persisting_key(tmp_path: Path) -> None:
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    api_configuration = mock_api_configuration(tmp_path, "credential-only-secret")
    api_configuration.save(
        ApiConfiguration(
            models=ApiModelConfiguration(
                writer="writer-custom",
                critic="critic-custom",
                evaluator="evaluator-custom",
                review_context_builder="context-custom",
                state_extractor="state-custom",
            ),
            cache_enabled=False,
            max_revisions=3,
            deep_review_enabled=True,
        )
    )
    workflow = CreationWorkflow(repository, backend, api_configuration)
    controller = StudioTaskController()

    controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert backend.generated_models == ["writer-custom"] * 4
    assert backend.last_pipeline_config is not None
    models = backend.last_pipeline_config["models"]
    assert models == {
        "writer": {"provider": "deepseek", "model": "writer-custom", "thinking": "off"},
        "critic": {"provider": "deepseek", "model": "critic-custom", "thinking": "off"},
        "evaluator": {"provider": "deepseek", "model": "evaluator-custom", "thinking": "adaptive"},
        "review_context_builder": {"provider": "deepseek", "model": "context-custom", "thinking": "off"},
        "state_extractor": {"provider": "deepseek", "model": "state-custom", "thinking": "on"},
    }
    assert backend.last_pipeline_config["prompt_cache_strategy"] == "off"
    assert backend.last_pipeline_config["max_revisions"] == 3
    assert backend.last_pipeline_config["review"]["adaptive_deep_review"] is True
    task_yaml = next((project_path / "tasks").glob("*.yaml")).read_text(encoding="utf-8")
    assert "credential-only-secret" not in task_yaml
    controller.shutdown()

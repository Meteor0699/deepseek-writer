from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_writer.pipeline import PipelineReport, PipelineStageResult
from deepseek_writer.services.controller import StudioTaskController
from deepseek_writer.services.api_configuration import ApiConfiguration, ApiModelConfiguration
from deepseek_writer.services.review_data import load_review_snapshot
from deepseek_writer.services.workflow import CreationWorkflow, WorkflowError, _select_chapter_run
from deepseek_writer.state import load_chapter_state

from studio_helpers import MockStudioBackend, create_studio_project, mock_api_configuration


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
    workflow = CreationWorkflow(repository, MockStudioBackend())
    controller = StudioTaskController()
    first = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    workflow.approve_chapter(project_path, first)
    second = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)

    assert first.chapter_id == "chapter-001"
    assert second.chapter_id == "chapter-002"
    assert repository.load(project_path).current_chapter == 1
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
        "state_extractor": {"provider": "deepseek", "model": "state-custom", "thinking": "off"},
    }
    assert backend.last_pipeline_config["prompt_cache_strategy"] == "off"
    assert backend.last_pipeline_config["max_revisions"] == 3
    assert backend.last_pipeline_config["review"]["adaptive_deep_review"] is True
    task_yaml = next((project_path / "tasks").glob("*.yaml")).read_text(encoding="utf-8")
    assert "credential-only-secret" not in task_yaml
    controller.shutdown()

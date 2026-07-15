from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from deepseek_writer.pipeline import PipelineReport
from deepseek_writer.project.repository import ProjectRepository
from deepseek_writer.services.api_configuration import ApiConfigurationService
from deepseek_writer.services.credentials import InMemoryCredentialStore
from deepseek_writer.state import load_chapter_state, write_chapter_state_atomic


class MockStudioBackend:
    def __init__(self) -> None:
        self.generated: list[str] = []
        self.generated_models: list[str] = []
        self.pipeline_calls = 0
        self.last_pipeline_config: dict[str, object] | None = None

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
        assert inputs
        assert instruction
        assert model
        self.generated.append(stage)
        self.generated_models.append(model)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "title": "mock outline",
                    "volumes": [
                        {
                            "name": "第一卷",
                            "chapters": [{"chapter": 1, "title": "雨夜", "beat": "林夏调查旧车站时钟。"}],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            if json_output
            else f"mock {stage} artifact",
            encoding="utf-8",
        )

    def run_chapter(self, config_path: Path, *, progress: object) -> PipelineReport:
        self.pipeline_calls += 1
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.last_pipeline_config = config
        output_dir = Path(config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        candidate = output_dir / "04-polish-attempt-1.md"
        candidate.write_text("林夏在旧车站核对时钟记录。\n\n她没有越过现有证据边界。", encoding="utf-8")
        state_input = Path(config["state_input"])
        proposed = load_chapter_state(state_input).model_copy(
            update={"events": ["林夏核对旧车站时钟记录"], "locations": ["旧车站"]}
        )
        write_chapter_state_atomic(proposed, output_dir / "proposed-state.json")
        evaluation = {
            "evaluation": {
                "candidates": [
                    {
                        "scores": [{"dimension": "logic", "normalized_score": 88}],
                        "issues": [],
                        "suggestions": [
                            {"dimension": "pacing", "priority": "medium", "message": "可增强结尾钩子"}
                        ],
                    }
                ]
            }
        }
        (output_dir / "05-eval-attempt-1.json").write_text(
            json.dumps(evaluation, ensure_ascii=False), encoding="utf-8"
        )
        now = datetime.now(UTC).isoformat()
        report = PipelineReport(
            pipeline_id="mock-studio",
            project_name=str(config["project_name"]),
            chapter_id=str(config["chapter_id"]),
            status="success",
            evaluation_mode="model",
            quality_gate_mode="hybrid",
            approval_status="ai_gate_passed",
            attempts=1,
            final_score=88,
            weighted_total=88,
            quality_gate_passed=True,
            stages=[],
            warnings=["Mock evaluation requires human review."],
            created_at=now,
            updated_at=now,
        )
        (output_dir / "pipeline-report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report


def mock_api_configuration(tmp_path: Path, api_key: str | None = "mock-api-key") -> ApiConfigurationService:
    return ApiConfigurationService(
        tmp_path / "config" / "api.yaml",
        InMemoryCredentialStore(api_key),
        environ={},
    )


def create_studio_project(tmp_path: Path) -> tuple[ProjectRepository, Path]:
    repository = ProjectRepository(tmp_path / "projects")
    _, paths = repository.create("雨夜时钟", "雨夜旧车站的时钟停在午夜。", genre="悬疑")
    return repository, paths.root

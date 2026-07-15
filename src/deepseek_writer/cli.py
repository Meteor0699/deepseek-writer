from __future__ import annotations

import json
import os
import platform
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Optional

import typer
from pydantic import ValidationError

from .client import DeepSeekClient, WriterError, redact_error
from .config import DEFAULT_MODEL, Settings
from .evaluation import EvaluationError, evaluate_candidates
from .schemas import BatchReport, BatchTask, BatchTaskResult, ChapterState
from .state import StateValidationError, parse_chapter_state, write_chapter_state_atomic

app = typer.Typer(no_args_is_help=True, help="Safe DeepSeek writing CLI.")
STATE_EXTRACTION_MAX_TOKENS = 40960


@dataclass(frozen=True)
class GenerationResult:
    text: str
    response: object
    settings: Settings
    started_at: float


def read(path: Path) -> str:
    if not path.is_file():
        raise typer.BadParameter(f"Required file is missing: {path}")
    return path.read_text(encoding="utf-8")


def write_atomic(path: Path, text: str, metadata: dict, metadata_output: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as temp:
        temp.write(text)
        temp_path = Path(temp.name)
    temp_path.replace(path)
    metadata_path = metadata_output or path.with_suffix(path.suffix + ".metadata.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def request_generation(
    system: str,
    prompt: str,
    mode: str,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    model: str | None,
    json_output: bool,
) -> GenerationResult:
    settings = Settings.from_env()
    if model:
        settings = Settings(settings.api_key, settings.base_url, model)
    started = time.time()
    text, response = DeepSeekClient(settings).generate(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        mode,
        max_tokens,
        temperature,
        top_p,
        "json" if json_output else None,
    )
    return GenerationResult(text, response, settings, started)


def invoke(
    task_type: str,
    system: str,
    prompt: str,
    output: Path,
    mode: str,
    max_tokens: int,
    temperature: Optional[float],
    top_p: Optional[float],
    model: Optional[str],
    json_output: bool = False,
    metadata_output: Path | None = None,
    raise_errors: bool = False,
) -> GenerationResult:
    try:
        result = request_generation(
            system,
            prompt,
            mode,
            max_tokens,
            temperature,
            top_p,
            model,
            json_output,
        )
    except WriterError as error:
        if raise_errors:
            raise
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2)
    usage = getattr(result.response, "usage", None)
    write_atomic(
        output,
        result.text,
        {
            "task_id": str(uuid.uuid4()),
            "task_type": task_type,
            "model": result.settings.model,
            "thinking_mode": mode,
            "started_at": result.started_at,
            "completed_at": time.time(),
            "status": "success",
            "input_files": [],
            "output_file": str(output),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            },
        },
        metadata_output,
    )
    typer.echo(str(output))
    return result


@app.command()
def doctor() -> None:
    settings = Settings.from_env()
    masked = "missing" if not settings.api_key else f"set ({settings.api_key[:3]}****{settings.api_key[-4:]})"
    typer.echo(
        f"python={platform.python_version()}\napi_key={masked}\nbase_url={settings.base_url}\nmodel={settings.model}\noutput_dir_writable={os.access(Path.cwd(), os.W_OK)}"
    )


@app.command()
def models() -> None:
    try:
        names = DeepSeekClient(Settings.from_env()).models()
    except WriterError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2)
    for name in names:
        typer.echo(name)
    if DEFAULT_MODEL not in names:
        typer.echo(f"error: required model {DEFAULT_MODEL} is unavailable", err=True)
        raise typer.Exit(3)


@app.command()
def generate(
    system: Annotated[str, typer.Option()] = "You are a careful Chinese writing assistant.",
    prompt: Annotated[Optional[str], typer.Option()] = None,
    system_file: Annotated[Optional[Path], typer.Option()] = None,
    prompt_file: Annotated[Optional[Path], typer.Option()] = None,
    context_file: Annotated[list[Path], typer.Option()] = [],
    output: Annotated[Path, typer.Option()] = Path("output.md"),
    mode: Annotated[str, typer.Option()] = "non-thinking",
    max_tokens: Annotated[int, typer.Option()] = 4096,
    temperature: Annotated[Optional[float], typer.Option()] = 0.8,
    top_p: Annotated[Optional[float], typer.Option()] = 0.95,
    model: Annotated[Optional[str], typer.Option()] = None,
    format: Annotated[str, typer.Option()] = "markdown",
) -> None:
    if mode not in {"thinking", "non-thinking"}:
        raise typer.BadParameter("mode must be thinking or non-thinking")
    if format not in {"text", "markdown", "json"}:
        raise typer.BadParameter("format must be text, markdown, or json")
    body = prompt if prompt is not None else (read(prompt_file) if prompt_file else None)
    if not body:
        raise typer.BadParameter("provide --prompt or --prompt-file")
    if system_file:
        system = read(system_file)
    contexts = "\n\n".join(read(item) for item in context_file)
    invoke(
        "generate",
        system,
        (contexts + "\n\n" if contexts else "") + body,
        output,
        mode,
        max_tokens,
        None if mode == "thinking" else temperature,
        None if mode == "thinking" else top_p,
        model,
        format == "json",
    )


def file_task(
    name: str,
    inputs: list[Path],
    output: Path,
    mode: str,
    instruction: str,
    json_output: bool = False,
    *,
    model: str | None = None,
    system: str | None = None,
    metadata_output: Path | None = None,
    raise_errors: bool = False,
) -> GenerationResult:
    payload = "\n\n".join(f"## {path.name}\n{read(path)}" for path in inputs)
    return invoke(
        name,
        system or "You are an external writing executor. Follow supplied facts and restrictions.",
        instruction + "\n\n" + payload,
        output,
        mode,
        4096,
        0.8,
        0.95,
        model,
        json_output,
        metadata_output,
        raise_errors,
    )


@app.command("fiction-draft")
def fiction_draft(
    story_bible: Path, chapter_plan: Path, recent_summary: Path, style_profile: Path, output: Path
) -> None:
    file_task(
        "fiction-draft",
        [story_bible, chapter_plan, recent_summary, style_profile],
        output,
        "non-thinking",
        "Draft only the planned chapter. Preserve facts and do not imitate named living authors.",
    )


@app.command("fiction-outline")
def fiction_outline(brief: Path, story_bible: Path, output: Path) -> None:
    file_task("fiction-outline", [brief, story_bible], output, "thinking", "Return valid JSON volume outline.", True)


@app.command()
def rewrite(input: Path, instructions: Path, protected_facts: Path, output: Path) -> None:
    file_task(
        "rewrite",
        [input, instructions, protected_facts],
        output,
        "non-thinking",
        "Revise only requested material; preserve protected facts, key foreshadows, and include a change summary.",
    )


@app.command()
def polish(input: Path, profile: str, output: Path) -> None:
    if profile not in {
        "natural-web-fiction",
        "concise-narrative",
        "dialogue-focused",
        "suspense-paced",
        "neutral-article",
        "professional-article",
    }:
        raise typer.BadParameter("unsupported profile")
    file_task(
        "polish", [input], output, "non-thinking", f"Polish using profile {profile}; do not imitate a named author."
    )


@app.command()
def critique(input: Path, rubric: Path, output: Path, mode: str = "thinking") -> None:
    file_task("critique", [input, rubric], output, mode, "Return valid JSON findings; do not rewrite the input.", True)


@app.command()
def compare(inputs: Annotated[list[Path], typer.Option()], rubric: Path, output: Path) -> None:
    file_task(
        "compare", [*inputs, rubric], output, "thinking", "Anonymize version sources and return JSON comparison.", True
    )


@app.command("extract-state")
def extract_state(input: Path, schema: Path, output: Path) -> None:
    run_extract_state(input, schema, output)


def run_extract_state(
    input_path: Path,
    schema_path: Path,
    output_path: Path,
    *,
    model: str | None = None,
    system: str | None = None,
    user_prompt: str | None = None,
    mode: str = "thinking",
    raise_errors: bool = False,
) -> GenerationResult:
    _ = read(schema_path)
    source = read(input_path)
    runtime_schema = json.dumps(
        ChapterState.model_json_schema(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    instruction = (
        "Return only one strict ChapterState JSON object matching this runtime schema: "
        + runtime_schema
        + " Do not use Markdown fences or explanatory text. Preserve structured character details in "
        "character_profiles and do not compress them into summary strings."
    )
    try:
        result = request_generation(
            system or "You extract machine-readable fiction state without adding unsupported facts.",
            user_prompt or instruction + "\n\n## Source\n" + source,
            mode,
            STATE_EXTRACTION_MAX_TOKENS,
            None,
            None,
            model,
            True,
        )
        try:
            state = parse_chapter_state(result.text)
        except StateValidationError as exc:
            choices = getattr(result.response, "choices", None)
            finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
            if finish_reason == "length":
                raise StateValidationError(
                    "State JSON parsing failed: model response was truncated before completing one strict JSON object."
                ) from exc
            raise
        write_chapter_state_atomic(state, output_path)
    except WriterError as error:
        if raise_errors:
            raise
        typer.echo(f"error: {redact_error(error)}", err=True)
        raise typer.Exit(2)
    typer.echo(str(output_path))
    return result


SUPPORTED_BATCH_COMMANDS = {
    "generate",
    "fiction-outline",
    "fiction-draft",
    "critique",
    "rewrite",
    "polish",
    "compare",
    "extract-state",
}
POLISH_PROFILES = {
    "natural-web-fiction",
    "concise-narrative",
    "dialogue-focused",
    "suspense-paced",
    "neutral-article",
    "professional-article",
}


class BatchTaskError(ValueError):
    """Validation error safe to include in a batch report."""


@dataclass(frozen=True)
class BatchTaskContext:
    task: BatchTask
    index: int
    task_dir: Path
    output: Path
    metadata_output: Path


def batch_output_path(value: str | None, output_dir: Path, index: int) -> Path:
    relative = Path(value or f"task-{index}.md")
    if relative.is_absolute() or ".." in relative.parts:
        raise BatchTaskError("output must be a relative path within --output-dir")
    candidate = (output_dir / relative).resolve()
    try:
        candidate.relative_to(output_dir.resolve())
    except ValueError as error:
        raise BatchTaskError("output must be a relative path within --output-dir") from error
    return candidate


def batch_input_path(value: object, field: str, task_dir: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise BatchTaskError(f"{field} must be a non-empty file path")
    path = Path(value)
    candidate = (path if path.is_absolute() else task_dir / path).resolve()
    if not candidate.is_file():
        raise BatchTaskError(f"{field} file is missing")
    return candidate


def batch_parameters(task: BatchTask, allowed: set[str], required: set[str] | None = None) -> dict[str, object]:
    unexpected = sorted(set(task.parameters) - allowed)
    if unexpected:
        raise BatchTaskError(f"{task.command} does not accept parameter: {unexpected[0]}")
    for name in required or set():
        if name not in task.parameters:
            raise BatchTaskError(f"{task.command} requires parameter: {name}")
    return task.parameters


def batch_system_prompt(task: BatchTask, task_dir: Path, default: str) -> str:
    if task.system_prompt_file is None:
        return default
    return read(batch_input_path(task.system_prompt_file, "system_prompt_file", task_dir))


def batch_metadata_path(task: BatchTask, output_dir: Path, index: int, output: Path) -> Path:
    if task.metadata_output is None:
        return output.with_suffix(output.suffix + ".metadata.json")
    return batch_output_path(task.metadata_output, output_dir, index)


def batch_context(task: BatchTask, index: int, task_dir: Path, output_dir: Path) -> BatchTaskContext:
    if not task.command.strip():
        raise BatchTaskError("command must not be blank")
    if task.command not in SUPPORTED_BATCH_COMMANDS:
        raise BatchTaskError(f"unsupported batch command: {task.command}")
    if task.id is not None and not task.id.strip():
        raise BatchTaskError("id must not be blank")
    if task.model is not None and not task.model.strip():
        raise BatchTaskError("model must not be blank")
    output = batch_output_path(task.output, output_dir, index)
    return BatchTaskContext(task, index, task_dir, output, batch_metadata_path(task, output_dir, index, output))


def batch_file_list(value: object, field: str, task_dir: Path) -> list[Path]:
    if not isinstance(value, list) or not value:
        raise BatchTaskError(f"{field} must be a non-empty list of file paths")
    return [batch_input_path(item, field, task_dir) for item in value]


def batch_number(value: object, field: str, default: int | float) -> int | float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BatchTaskError(f"{field} must be numeric")
    return value


def dispatch_batch_task(context: BatchTaskContext, *, dry_run: bool) -> BatchTaskResult:
    """Validate and execute one task without re-entering Typer command handling."""
    task = context.task
    command = task.command
    output = context.output
    metadata = context.metadata_output
    task_dir = context.task_dir
    default_system = "You are an external writing executor. Follow supplied facts and restrictions."
    if task.system_prompt_file is not None:
        _ = batch_system_prompt(task, task_dir, default_system)

    if command == "generate":
        parameters = batch_parameters(
            task, {"mode", "max_tokens", "temperature", "top_p", "format", "context_files"}
        )
        if not isinstance(task.input, str) or not task.input.strip():
            raise BatchTaskError("generate requires a non-empty input prompt")
        mode = parameters.get("mode", "non-thinking")
        response_format = parameters.get("format", "markdown")
        if mode not in {"thinking", "non-thinking"}:
            raise BatchTaskError("generate mode must be thinking or non-thinking")
        if response_format not in {"text", "markdown", "json"}:
            raise BatchTaskError("generate format must be text, markdown, or json")
        max_tokens = batch_number(parameters.get("max_tokens"), "max_tokens", 4096)
        if not isinstance(max_tokens, int):
            raise BatchTaskError("max_tokens must be an integer")
        temperature = batch_number(parameters.get("temperature"), "temperature", 0.8)
        top_p = batch_number(parameters.get("top_p"), "top_p", 0.95)
        contexts = batch_file_list(parameters["context_files"], "context_files", task_dir) if "context_files" in parameters else []
        system = batch_system_prompt(task, task_dir, "You are a careful Chinese writing assistant.")
        prompt = "\n\n".join(read(path) for path in contexts)
        prompt = (prompt + "\n\n" if prompt else "") + task.input
        if not dry_run:
            invoke(
                "generate",
                system,
                prompt,
                output,
                mode,
                max_tokens,
                None if mode == "thinking" else float(temperature),
                None if mode == "thinking" else float(top_p),
                task.model,
                response_format == "json",
                metadata,
                True,
            )
    elif command == "fiction-outline":
        parameters = batch_parameters(task, {"story_bible"}, {"story_bible"})
        brief = batch_input_path(task.input, "input", task_dir)
        story_bible = batch_input_path(parameters["story_bible"], "story_bible", task_dir)
        if not dry_run:
            file_task(
                command,
                [brief, story_bible],
                output,
                "thinking",
                "Return valid JSON volume outline.",
                True,
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    elif command == "fiction-draft":
        parameters = batch_parameters(
            task, {"chapter_plan", "recent_summary", "style_profile"}, {"chapter_plan", "recent_summary", "style_profile"}
        )
        story_bible = batch_input_path(task.input, "input", task_dir)
        files = [
            story_bible,
            batch_input_path(parameters["chapter_plan"], "chapter_plan", task_dir),
            batch_input_path(parameters["recent_summary"], "recent_summary", task_dir),
            batch_input_path(parameters["style_profile"], "style_profile", task_dir),
        ]
        if not dry_run:
            file_task(
                command,
                files,
                output,
                "non-thinking",
                "Draft only the planned chapter. Preserve facts and do not imitate named living authors.",
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    elif command == "critique":
        parameters = batch_parameters(task, {"rubric", "mode"}, {"rubric"})
        mode = parameters.get("mode", "thinking")
        if mode not in {"thinking", "non-thinking"}:
            raise BatchTaskError("critique mode must be thinking or non-thinking")
        files = [batch_input_path(task.input, "input", task_dir), batch_input_path(parameters["rubric"], "rubric", task_dir)]
        if not dry_run:
            file_task(
                command,
                files,
                output,
                mode,
                "Return valid JSON findings; do not rewrite the input.",
                True,
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    elif command == "rewrite":
        parameters = batch_parameters(task, {"instructions", "protected_facts"}, {"instructions", "protected_facts"})
        files = [
            batch_input_path(task.input, "input", task_dir),
            batch_input_path(parameters["instructions"], "instructions", task_dir),
            batch_input_path(parameters["protected_facts"], "protected_facts", task_dir),
        ]
        if not dry_run:
            file_task(
                command,
                files,
                output,
                "non-thinking",
                "Revise only requested material; preserve protected facts, key foreshadows, and include a change summary.",
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    elif command == "polish":
        parameters = batch_parameters(task, {"profile"}, {"profile"})
        profile = parameters["profile"]
        if not isinstance(profile, str) or profile not in POLISH_PROFILES:
            raise BatchTaskError("polish profile is unsupported")
        source = batch_input_path(task.input, "input", task_dir)
        if not dry_run:
            file_task(
                command,
                [source],
                output,
                "non-thinking",
                f"Polish using profile {profile}; do not imitate a named author.",
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    elif command == "compare":
        parameters = batch_parameters(task, {"inputs", "rubric"}, {"inputs", "rubric"})
        if task.input is not None:
            raise BatchTaskError("compare uses parameters.inputs, not input")
        files = batch_file_list(parameters["inputs"], "inputs", task_dir)
        files.append(batch_input_path(parameters["rubric"], "rubric", task_dir))
        if not dry_run:
            file_task(
                command,
                files,
                output,
                "thinking",
                "Anonymize version sources and return JSON comparison.",
                True,
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                metadata_output=metadata,
                raise_errors=True,
            )
    else:  # extract-state is the only remaining supported command.
        parameters = batch_parameters(task, {"schema"}, {"schema"})
        source = batch_input_path(task.input, "input", task_dir)
        schema_path = batch_input_path(parameters["schema"], "schema", task_dir)
        if not dry_run:
            run_extract_state(
                source,
                schema_path,
                output,
                model=task.model,
                system=batch_system_prompt(task, task_dir, default_system),
                raise_errors=True,
            )

    return BatchTaskResult(
        index=context.index,
        id=task.id,
        command=command,
        status="dry_run" if dry_run else "success",
        output_path=str(output),
        metadata_path=None if command == "extract-state" else str(metadata),
    )


def failed_batch_result(index: int, task: BatchTask | None, error: Exception, output: Path | None = None) -> BatchTaskResult:
    if isinstance(error, (BatchTaskError, ValidationError, WriterError)):
        message = redact_error(error)
    else:
        message = "Unexpected batch task failure."
    return BatchTaskResult(
        index=index,
        id=task.id if task else None,
        command=task.command if task else None,
        status="failed",
        output_path=str(output) if output else None,
        error_type=type(error).__name__,
        error_message=message,
    )


@app.command()
def batch(
    input: Path,
    output_dir: Path,
    continue_on_error: Annotated[bool, typer.Option("--continue-on-error")] = False,
    dry_run: bool = False,
) -> None:
    try:
        raw_text = input.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise typer.BadParameter("batch input file is missing or unreadable") from error
    lines = [line for line in raw_text.splitlines() if line.strip()]
    if not lines:
        raise typer.BadParameter("batch input JSONL is empty")
    rows: list[object] = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise typer.BadParameter(f"invalid JSONL: {error.msg}") from error

    output_dir = output_dir.resolve()
    task_dir = input.parent.resolve()
    results: list[BatchTaskResult] = []
    seen_ids: set[str] = set()
    seen_outputs: set[Path] = set()
    halted = False
    for index, row in enumerate(rows, 1):
        task: BatchTask | None = None
        output: Path | None = None
        if halted:
            results.append(BatchTaskResult(index=index, status="skipped"))
            continue
        try:
            if not isinstance(row, dict):
                raise BatchTaskError("each JSONL line must be an object")
            task = BatchTask.model_validate(row)
            context = batch_context(task, index, task_dir, output_dir)
            output = context.output
            if task.id is not None:
                if task.id in seen_ids:
                    raise BatchTaskError("duplicate task id")
                seen_ids.add(task.id)
            if output in seen_outputs:
                raise BatchTaskError("duplicate output path")
            seen_outputs.add(output)
            results.append(dispatch_batch_task(context, dry_run=dry_run))
        except Exception as error:
            results.append(failed_batch_result(index, task, error, output))
            if not continue_on_error and not dry_run:
                halted = True

    succeeded = sum(item.status == "success" for item in results)
    failed = sum(item.status == "failed" for item in results)
    skipped = sum(item.status == "skipped" for item in results)
    report = BatchReport(
        total=len(results),
        succeeded=succeeded,
        failed=failed,
        skipped=skipped,
        dry_run=dry_run,
        results=results,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "batch-report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    if failed:
        raise typer.Exit(1)


@app.command("eval")
def evaluate(
    input: Annotated[Path, typer.Option("--input", help="UTF-8 candidate JSONL file.")],
    rubric: Annotated[Path, typer.Option("--rubric", help="JSON or safe YAML evaluation rubric.")],
    output: Annotated[Path, typer.Option("--output", help="Validated JSON report output.")],
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="local uses deterministic offline heuristics (default); model uses the API. Scores are not objective truth.",
        ),
    ] = "local",
    model: Annotated[
        Optional[str], typer.Option("--model", help="Required only for model mode; no automatic model fallback.")
    ] = None,
) -> None:
    try:
        report = evaluate_candidates(input, rubric, mode=mode, model=model)
    except (EvaluationError, WriterError) as error:
        raise typer.BadParameter(redact_error(error)) from error
    write_atomic(
        output,
        report.model_dump_json(indent=2),
        {
            "task_type": "eval",
            "status": "success",
            "evaluation_mode": report.evaluation_mode,
            "model": model if report.evaluation_mode == "model" else "local-rules",
            "usage": {},
        },
    )


@app.command("pipeline")
def pipeline_command(
    config: Annotated[Path, typer.Option("--config", help="JSON or safe YAML single-chapter pipeline config.")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate and print the plan without API calls.")] = False,
    resume: Annotated[bool, typer.Option("--resume", help="Resume only from the config output_dir checkpoint.")] = False,
) -> None:
    from .pipeline import PipelineError, load_pipeline_config, run_pipeline

    try:
        loaded = load_pipeline_config(config)
        report = run_pipeline(loaded, dry_run=dry_run, resume=resume, progress=typer.echo)
    except PipelineError as error:
        typer.echo(f"error: {redact_error(error)}", err=True)
        if resume:
            typer.echo("Pipeline resume refused; fix the reported mismatch before retrying.", err=True)
        raise typer.Exit(2) from error
    if dry_run:
        typer.echo("[pipeline] dry-run plan")
        for stage in report.stages:
            typer.echo(f"[pipeline] {stage.stage}: pending")
        for warning in report.warnings:
            typer.echo(f"[pipeline] {warning}")
    elif report.status in {"quality_gate_failed", "needs_human_review"}:
        message = (
            "Pipeline stopped: human review is required."
            if report.status == "needs_human_review"
            else "Pipeline stopped: quality gate failed at the configured revision limit."
        )
        typer.echo(message, err=True)
        raise typer.Exit(3)

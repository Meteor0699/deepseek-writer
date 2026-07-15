from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from .client import DeepSeekClient, redact_error
from .config import Settings
from .schemas import (
    CandidateEvaluation,
    DimensionScore,
    EvaluationCandidate,
    EvaluationDimension,
    EvaluationIssue,
    EvaluationReport,
    EvaluationRubric,
    EvaluationSuggestion,
    ModelCandidateEvaluation,
    ModelEvaluationResponse,
    ReviewContextValidation,
)

TIE_TOLERANCE = 0.01


class EvaluationError(ValueError):
    """Safe, user-facing evaluation input or response error."""


def _read_utf8(path: Path, kind: str) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise EvaluationError(f"{kind} file is missing or unreadable") from exc
    except UnicodeError as exc:
        raise EvaluationError(f"{kind} file must use UTF-8 encoding") from exc


def _validation_error(kind: str, exc: ValidationError) -> EvaluationError:
    error = exc.errors(include_input=False)[0]
    location = ".".join(str(part) for part in error["loc"]) or "root"
    return EvaluationError(f"invalid {kind} at {location}: {error['msg']}")


def load_rubric(path: Path) -> EvaluationRubric:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise EvaluationError("rubric file must use .json, .yaml, or .yml")
    text = _read_utf8(path, "rubric")
    try:
        data = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise EvaluationError(f"invalid {suffix[1:].upper()} rubric") from exc
    if not isinstance(data, dict):
        raise EvaluationError("rubric top level must be an object")
    try:
        return EvaluationRubric.model_validate(data)
    except ValidationError as exc:
        raise _validation_error("rubric", exc) from exc


def load_candidates(path: Path) -> list[EvaluationCandidate]:
    lines = [line for line in _read_utf8(path, "candidates").splitlines() if line.strip()]
    if not lines:
        raise EvaluationError("candidates JSONL is empty")
    candidates: list[EvaluationCandidate] = []
    seen_ids: set[str] = set()
    for index, line in enumerate(lines, 1):
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"invalid candidates JSONL at line {index}") from exc
        if not isinstance(data, dict):
            raise EvaluationError(f"candidate at line {index} must be an object")
        try:
            candidate = EvaluationCandidate.model_validate(data)
        except ValidationError as exc:
            raise _validation_error(f"candidate line {index}", exc) from exc
        if candidate.id in seen_ids:
            raise EvaluationError(f"duplicate candidate id at line {index}")
        seen_ids.add(candidate.id)
        candidates.append(candidate)
    return candidates


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


def _actual_score(normalized: float, dimension: EvaluationDimension) -> float:
    return dimension.min_score + (normalized / 100) * (dimension.max_score - dimension.min_score)


def _normalized_score(score: float, dimension: EvaluationDimension) -> float:
    return (score - dimension.min_score) * 100 / (dimension.max_score - dimension.min_score)


def _local_dimension_score(text: str, dimension: EvaluationDimension) -> DimensionScore:
    lowered_name = dimension.name.casefold()
    assessable = any(
        token in lowered_name
        for token in ("language", "natural", "pacing", "logic", "plot", "语言", "自然", "节奏", "逻辑", "情节")
    )
    if assessable:
        normalized = 68.0
        confidence = 0.35
        rationale = "Limited structural heuristics; human literary review is still required."
        if len(text) < 80:
            normalized -= 18
        if any(marker in text for marker in ("TODO", "TBD", "待补", "占位")):
            normalized -= 20
        paragraphs = [paragraph.strip() for paragraph in text.splitlines() if paragraph.strip()]
        if paragraphs and len(set(paragraphs)) < len(paragraphs):
            normalized -= 12
        if text.count("（") != text.count("）") or text.count("(") != text.count(")"):
            normalized -= 8
    else:
        normalized = 50.0
        confidence = 0.1
        rationale = "This dimension cannot be judged reliably by local rules."
    normalized = _clamp(normalized, 0, 100)
    return DimensionScore(
        dimension=dimension.name,
        score=_actual_score(normalized, dimension),
        normalized_score=normalized,
        confidence=confidence,
        rationale=rationale,
        heuristic=True,
    )


def _weighted_total(scores: list[DimensionScore], rubric: EvaluationRubric) -> float:
    by_name = {score.dimension: score for score in scores}
    total = sum(by_name[dimension.name].normalized_score * dimension.normalized_weight for dimension in rubric.dimensions)
    return round(_clamp(total, 0, 100), 6)


def build_ranking(evaluations: list[CandidateEvaluation]) -> list[list[str]]:
    input_order = {evaluation.candidate_id: index for index, evaluation in enumerate(evaluations)}
    ordered = sorted(evaluations, key=lambda item: (-item.weighted_total, input_order[item.candidate_id]))
    groups: list[list[CandidateEvaluation]] = []
    for evaluation in ordered:
        if groups and abs(groups[-1][0].weighted_total - evaluation.weighted_total) <= TIE_TOLERANCE:
            groups[-1].append(evaluation)
        else:
            groups.append([evaluation])
    return [
        [item.candidate_id for item in sorted(group, key=lambda item: input_order[item.candidate_id])]
        for group in groups
    ]


def evaluate_local(candidates: list[EvaluationCandidate], rubric: EvaluationRubric) -> EvaluationReport:
    evaluations: list[CandidateEvaluation] = []
    for candidate in candidates:
        scores = [_local_dimension_score(candidate.text, dimension) for dimension in rubric.dimensions]
        evaluations.append(
            CandidateEvaluation(
                candidate_id=candidate.id,
                scores=scores,
                weighted_total=_weighted_total(scores, rubric),
                strengths=["No severe structural warning was detected by the limited local checks."],
                weaknesses=["Literary quality requires human or explicitly requested model review."],
                issues=[],
                suggestions=[
                    EvaluationSuggestion(
                        priority="medium", message="Use human review for character, originality, and platform judgments."
                    )
                ],
            )
        )
    return EvaluationReport(
        evaluation_mode="local_rules",
        rubric=rubric,
        candidates=evaluations,
        ranking=build_ranking(evaluations),
        warnings=[
            "Local scores are deterministic heuristics, not objective literary judgments.",
            "Low-confidence dimensions require human review.",
        ],
    )


def _safe_model_text(value: str, candidates: list[EvaluationCandidate]) -> str:
    safe = value
    for candidate in candidates:
        if safe == candidate.text or len(candidate.text) >= 12:
            safe = safe.replace(candidate.text, "[redacted candidate text]")
    return redact_error(safe)


def _safe_issue(issue: EvaluationIssue, candidates: list[EvaluationCandidate]) -> EvaluationIssue:
    return issue.model_copy(
        update={
            "message": _safe_model_text(issue.message, candidates),
            "evidence": (
                _safe_model_text(issue.evidence, candidates) if issue.evidence is not None else None
            ),
        }
    )


def _safe_suggestion(
    suggestion: EvaluationSuggestion, candidates: list[EvaluationCandidate]
) -> EvaluationSuggestion:
    return suggestion.model_copy(update={"message": _safe_model_text(suggestion.message, candidates)})


def _safe_review_context_validation(
    validation: ReviewContextValidation | None,
    candidates: list[EvaluationCandidate],
) -> ReviewContextValidation | None:
    if validation is None:
        return None
    return validation.model_copy(
        update={
            "mismatches": [
                mismatch.model_copy(
                    update={
                        "context_claim": _safe_model_text(mismatch.context_claim, candidates),
                        "text_evidence": _safe_model_text(mismatch.text_evidence, candidates),
                    }
                )
                for mismatch in validation.mismatches
            ]
        }
    )


def _validate_model_candidate(
    raw: ModelCandidateEvaluation,
    candidate: EvaluationCandidate,
    rubric: EvaluationRubric,
    all_candidates: list[EvaluationCandidate],
    *,
    require_text_evidence: bool = False,
) -> CandidateEvaluation:
    dimension_by_name = {dimension.name: dimension for dimension in rubric.dimensions}
    for issue in raw.issues:
        if issue.dimension is not None and issue.dimension not in dimension_by_name:
            raise EvaluationError(f"model returned an unknown review dimension for candidate {candidate.id}")
        if require_text_evidence and issue.severity in {"high", "critical"}:
            if issue.evidence is None or not issue.evidence.strip():
                raise EvaluationError("high or critical review issue requires evidence from the full chapter text")
            if issue.evidence not in candidate.text:
                raise EvaluationError("high or critical review issue evidence was not found in the full chapter text")
    for suggestion in raw.suggestions:
        if suggestion.dimension is not None and suggestion.dimension not in dimension_by_name:
            raise EvaluationError(f"model returned an unknown review dimension for candidate {candidate.id}")
    names = [score.dimension for score in raw.scores]
    if len(names) != len(set(names)):
        raise EvaluationError(f"model returned duplicate dimensions for candidate {candidate.id}")
    if set(names) != set(dimension_by_name):
        raise EvaluationError(f"model dimensions do not match rubric for candidate {candidate.id}")
    scores: list[DimensionScore] = []
    for raw_score in raw.scores:
        dimension = dimension_by_name[raw_score.dimension]
        if not dimension.min_score <= raw_score.score <= dimension.max_score:
            raise EvaluationError(f"model score is outside the rubric range for dimension {dimension.name}")
        scores.append(
            DimensionScore(
                dimension=dimension.name,
                score=raw_score.score,
                normalized_score=_normalized_score(raw_score.score, dimension),
                confidence=raw_score.confidence,
                rationale=_safe_model_text(raw_score.rationale, all_candidates),
                heuristic=raw_score.heuristic,
            )
        )
    return CandidateEvaluation(
        candidate_id=candidate.id,
        scores=scores,
        weighted_total=_weighted_total(scores, rubric),
        strengths=[_safe_model_text(item, all_candidates) for item in raw.strengths],
        weaknesses=[_safe_model_text(item, all_candidates) for item in raw.weaknesses],
        issues=[_safe_issue(item, all_candidates) for item in raw.issues],
        suggestions=[_safe_suggestion(item, all_candidates) for item in raw.suggestions],
    )


def _parse_model_response(text: str) -> ModelEvaluationResponse:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvaluationError("model evaluation response is not strict JSON") from exc
    if not isinstance(data, dict):
        raise EvaluationError("model evaluation response top level must be an object")
    try:
        return ModelEvaluationResponse.model_validate(data)
    except ValidationError as exc:
        raise EvaluationError("model evaluation response failed schema validation") from exc


def evaluate_model_with_response(
    candidates: list[EvaluationCandidate],
    rubric: EvaluationRubric,
    model: str,
    *,
    system_prompt: str | None = None,
    thinking_mode: str = "thinking",
    review_context: dict[str, object] | None = None,
) -> tuple[EvaluationReport, object]:
    settings = Settings.from_env()
    settings = Settings(settings.api_key, settings.base_url, model)
    request = {
        "rubric": rubric.model_dump(exclude={"dimensions": {"__all__": {"normalized_weight"}}}),
        "candidates": [{"candidate_id": item.id, "text": item.text} for item in candidates],
        "review_context": review_context,
        "response_contract": {
            "instruction": (
                "Return strict JSON only. Do not include chain-of-thought or weighted totals. "
                "Treat review_context only as navigation: independently verify every finding against the full chapter "
                "text, use the text when they conflict, and record any mismatch in review_context_validation. "
                "High or critical issues require evidence from the full chapter text, not only the context."
            ),
            "required_root": "candidates",
            "json_schema": ModelEvaluationResponse.model_json_schema(),
        },
    }
    text, response = DeepSeekClient(settings).generate(
        [
            {
                "role": "system",
                "content": system_prompt
                or "Evaluate supplied writing using only the rubric. Return final structured judgments, not hidden reasoning.",
            },
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        ],
        thinking_mode,
        4096,
        None,
        None,
        "json",
    )
    raw = _parse_model_response(text)
    if review_context is not None and raw.review_context_validation is None:
        raise EvaluationError("model evaluation omitted review_context_validation")
    expected_ids = [candidate.id for candidate in candidates]
    returned_ids = [candidate.candidate_id for candidate in raw.candidates]
    if len(returned_ids) != len(set(returned_ids)) or set(returned_ids) != set(expected_ids):
        raise EvaluationError("model candidates do not match the requested candidate set")
    raw_by_id = {candidate.candidate_id: candidate for candidate in raw.candidates}
    evaluations = [
        _validate_model_candidate(
            raw_by_id[candidate.id],
            candidate,
            rubric,
            candidates,
            require_text_evidence=review_context is not None,
        )
        for candidate in candidates
    ]
    return (
        EvaluationReport(
            evaluation_mode="model",
            rubric=rubric,
            candidates=evaluations,
            ranking=build_ranking(evaluations),
            warnings=["Model-assisted scores are subjective judgments and require human review."],
            review_context_validation=_safe_review_context_validation(
                raw.review_context_validation,
                candidates,
            ),
        ),
        response,
    )


def evaluate_model(
    candidates: list[EvaluationCandidate], rubric: EvaluationRubric, model: str
) -> EvaluationReport:
    report, _ = evaluate_model_with_response(candidates, rubric, model)
    return report


def evaluate_candidates(
    candidates_path: Path,
    rubric_path: Path,
    *,
    mode: str,
    model: str | None,
) -> EvaluationReport:
    rubric = load_rubric(rubric_path)
    candidates = load_candidates(candidates_path)
    if mode == "local":
        if model is not None:
            raise EvaluationError("--model is only valid with --mode model")
        return evaluate_local(candidates, rubric)
    if mode == "model":
        if model is None or not model.strip():
            raise EvaluationError("--model is required with --mode model")
        return evaluate_model(candidates, rubric, model)
    raise EvaluationError("mode must be local or model")


def evaluate_candidates_with_response(
    candidates_path: Path,
    rubric_path: Path,
    *,
    mode: str,
    model: str | None,
    system_prompt: str | None = None,
    thinking_mode: str = "thinking",
    review_context: dict[str, object] | None = None,
) -> tuple[EvaluationReport, object | None]:
    rubric = load_rubric(rubric_path)
    candidates = load_candidates(candidates_path)
    if mode == "local":
        if model is not None:
            raise EvaluationError("--model is only valid with --mode model")
        return evaluate_local(candidates, rubric), None
    if mode == "model":
        if model is None or not model.strip():
            raise EvaluationError("--model is required with --mode model")
        return evaluate_model_with_response(
            candidates,
            rubric,
            model,
            system_prompt=system_prompt,
            thinking_mode=thinking_mode,
            review_context=review_context,
        )
    raise EvaluationError("mode must be local or model")

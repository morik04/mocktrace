"""Zero-dependency Layer 2 live multi-model benchmark runner (OpenAI / Anthropic / custom)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .matrix import TraceRunResult
from .schema import validate_json_schema


@dataclass(frozen=True)
class GoldenCase:
    """Single anonymized golden-set test case for Layer 2 live model evaluation."""

    trace_id: str
    system_prompt: str
    user_prompt: str
    output_schema: dict[str, Any] | None = None
    required_keywords: tuple[str, ...] = ()
    forbidden_keywords: tuple[str, ...] = ()
    step_type: str = "end_to_end"
    batch_eligible: bool = False
    enable_prompt_cache: bool = True


@dataclass(frozen=True)
class LiveModelResponse:
    """Normalized response returned by a live LLM provider call."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    retry_loop: bool = False


ProviderCallable = Callable[[str, GoldenCase], LiveModelResponse]
SemanticGrader = Callable[[GoldenCase, str], float]


def _extract_json_payload(text: str) -> Any:
    """Parse raw JSON or a fenced ```json ... ``` block from model output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    return json.loads(cleaned)


def default_semantic_grader(case: GoldenCase, output_text: str) -> float:
    """Deterministic keyword/rubric semantic grader (override with LLM-as-judge if needed)."""
    lowered = output_text.lower()
    if case.forbidden_keywords and any(bad.lower() in lowered for bad in case.forbidden_keywords):
        return 0.0
    if not case.required_keywords:
        return 1.0
    hits = sum(1 for kw in case.required_keywords if kw.lower() in lowered)
    return hits / len(case.required_keywords)


def call_anthropic_messages(
    model: str,
    case: GoldenCase,
    *,
    api_key: str | None = None,
    max_tokens: int = 1024,
    timeout_s: float = 60.0,
) -> LiveModelResponse:
    """Execute one Anthropic Messages API request via stdlib urllib (zero runtime deps)."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    system_block: dict[str, Any] = {"type": "text", "text": case.system_prompt}
    if case.enable_prompt_cache:
        system_block["cache_control"] = {"type": "ephemeral"}

    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [system_block],
        "messages": [{"role": "user", "content": case.user_prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    text_parts = [block.get("text", "") for block in body.get("content", []) if block.get("type") == "text"]
    usage = body.get("usage", {})
    cached_read = int(usage.get("cache_read_input_tokens", 0))
    cache_write = int(usage.get("cache_creation_input_tokens", 0))
    total_input = int(usage.get("input_tokens", 0)) + cached_read + cache_write

    return LiveModelResponse(
        text="".join(text_parts),
        input_tokens=total_input,
        output_tokens=int(usage.get("output_tokens", 0)),
        cached_input_tokens=cached_read,
        cache_write_tokens=cache_write,
        latency_ms=round(elapsed_ms, 2),
    )


def call_openai_chat(
    model: str,
    case: GoldenCase,
    *,
    api_key: str | None = None,
    base_url: str = "https://api.openai.com/v1/chat/completions",
    max_tokens: int = 1024,
    timeout_s: float = 60.0,
) -> LiveModelResponse:
    """Execute one OpenAI-compatible Chat Completions request via stdlib urllib."""
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": case.system_prompt},
            {"role": "user", "content": case.user_prompt},
        ],
    }
    if case.output_schema is not None:
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    choice = body["choices"][0]["message"]
    usage = body.get("usage", {})
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_read = int(prompt_details.get("cached_tokens", 0))

    return LiveModelResponse(
        text=str(choice.get("content") or ""),
        input_tokens=int(usage.get("prompt_tokens", 0)),
        output_tokens=int(usage.get("completion_tokens", 0)),
        cached_input_tokens=cached_read,
        latency_ms=round(elapsed_ms, 2),
    )


def default_provider(model: str, case: GoldenCase) -> LiveModelResponse:
    """Route a live benchmark call to Anthropic or OpenAI-compatible API based on model prefix."""
    if model.startswith("claude"):
        return call_anthropic_messages(model, case)
    base_url = os.environ.get("MOCKTRACE_OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
    return call_openai_chat(model, case, base_url=base_url)


def run_live_benchmark(
    cases: Sequence[GoldenCase],
    models: Sequence[str],
    *,
    provider_fn: ProviderCallable | None = None,
    semantic_grader: SemanticGrader | None = None,
    min_semantic_score: float = 0.85,
) -> list[TraceRunResult]:
    """Run Layer 2 golden cases across candidate models and grade schema + semantic quality."""
    caller = provider_fn or default_provider
    grader = semantic_grader or default_semantic_grader
    results: list[TraceRunResult] = []

    for model in models:
        for case in cases:
            resp = caller(model, case)
            schema_valid = True
            if case.output_schema is not None:
                try:
                    parsed = _extract_json_payload(resp.text)
                    violations = validate_json_schema(parsed, case.output_schema)
                    schema_valid = len(violations) == 0
                except (ValueError, TypeError):
                    schema_valid = False

            sem_score = round(float(grader(case, resp.text)), 4)
            passed = schema_valid and not resp.retry_loop and sem_score >= min_semantic_score

            results.append(
                TraceRunResult(
                    trace_id=case.trace_id,
                    model=model,
                    passed=passed,
                    schema_valid=schema_valid,
                    retry_loop=resp.retry_loop,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cached_input_tokens=resp.cached_input_tokens,
                    cache_write_tokens=resp.cache_write_tokens,
                    latency_ms=resp.latency_ms,
                    step_type=case.step_type,
                    batch_eligible=case.batch_eligible,
                    semantic_score=sem_score,
                )
            )
    return results


def load_golden_cases(path: str | Path) -> list[GoldenCase]:
    """Load golden-set Layer 2 test cases from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["cases"] if isinstance(raw, dict) else raw
    cases: list[GoldenCase] = []
    for item in items:
        cases.append(
            GoldenCase(
                trace_id=item["trace_id"],
                system_prompt=item["system_prompt"],
                user_prompt=item["user_prompt"],
                output_schema=item.get("output_schema"),
                required_keywords=tuple(item.get("required_keywords", ())),
                forbidden_keywords=tuple(item.get("forbidden_keywords", ())),
                step_type=item.get("step_type", "end_to_end"),
                batch_eligible=bool(item.get("batch_eligible", False)),
                enable_prompt_cache=bool(item.get("enable_prompt_cache", True)),
            )
        )
    return cases


def save_benchmark_runs(
    path: str | Path,
    *,
    baseline_model: str,
    monthly_trace_volume: int,
    runs: Sequence[TraceRunResult],
    dataset_note: str = "Live Layer 2 golden-set benchmark runs generated by mocktrace benchmark.",
) -> Path:
    """Persist TraceRunResult rows to a JSON dataset consumable by `mocktrace matrix`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_note": dataset_note,
        "baseline_model": baseline_model,
        "monthly_trace_volume": monthly_trace_volume,
        "runs": [asdict(run) for run in runs],
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target

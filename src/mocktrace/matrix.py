"""Multi-Model Cost, Caching, Batch & Latency Downgrade Matrix for LLM agent trace replays."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ModelPricing:
    """Published API token pricing in USD per 1M tokens (incl. prompt caching & Batch API)."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None
    cache_write_per_1m: float | None = None
    batch_discount: float = 0.50


# Late-2026 reference USD / 1M token pricing (overrideable per audit for exact vendor rates).
MODEL_PRICING_PER_1M: dict[str, ModelPricing] = {
    "claude-sonnet-4": ModelPricing(
        input_per_1m=3.00,
        output_per_1m=15.00,
        cached_input_per_1m=0.30,
        cache_write_per_1m=3.75,
        batch_discount=0.50,
    ),
    "claude-sonnet-4.5": ModelPricing(
        input_per_1m=3.00,
        output_per_1m=15.00,
        cached_input_per_1m=0.30,
        cache_write_per_1m=3.75,
        batch_discount=0.50,
    ),
    "claude-haiku-4.5": ModelPricing(
        input_per_1m=1.00,
        output_per_1m=5.00,
        cached_input_per_1m=0.10,
        cache_write_per_1m=1.25,
        batch_discount=0.50,
    ),
    "gpt-4o": ModelPricing(
        input_per_1m=2.50,
        output_per_1m=10.00,
        cached_input_per_1m=1.25,
        cache_write_per_1m=2.50,
        batch_discount=0.50,
    ),
    "gpt-4o-mini": ModelPricing(
        input_per_1m=0.15,
        output_per_1m=0.60,
        cached_input_per_1m=0.075,
        cache_write_per_1m=0.15,
        batch_discount=0.50,
    ),
    "gpt-4.1": ModelPricing(
        input_per_1m=2.00,
        output_per_1m=8.00,
        cached_input_per_1m=0.50,
        cache_write_per_1m=2.00,
        batch_discount=0.50,
    ),
    "gpt-4.1-mini": ModelPricing(
        input_per_1m=0.40,
        output_per_1m=1.60,
        cached_input_per_1m=0.10,
        cache_write_per_1m=0.40,
        batch_discount=0.50,
    ),
    "gpt-4.1-nano": ModelPricing(
        input_per_1m=0.10,
        output_per_1m=0.40,
        cached_input_per_1m=0.025,
        cache_write_per_1m=0.10,
        batch_discount=0.50,
    ),
    "gemini-2.5-pro": ModelPricing(
        input_per_1m=1.25,
        output_per_1m=10.00,
        cached_input_per_1m=0.125,
        cache_write_per_1m=1.25,
        batch_discount=0.50,
    ),
    "gemini-2.5-flash": ModelPricing(
        input_per_1m=0.30,
        output_per_1m=2.50,
        cached_input_per_1m=0.03,
        cache_write_per_1m=0.30,
        batch_discount=0.50,
    ),
}


@dataclass(frozen=True)
class TraceRunResult:
    """Outcome of replaying one production trace against a specific model."""

    trace_id: str
    model: str
    passed: bool
    schema_valid: bool
    retry_loop: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float
    step_type: str = "end_to_end"
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    batch_eligible: bool = False
    semantic_score: float | None = None


@dataclass(frozen=True)
class ModelTierSummary:
    """Aggregated quality, semantic, reliability, latency, and cost metrics for one model tier."""

    model: str
    total_traces: int
    pass_rate: float
    schema_error_rate: float
    retry_loop_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_cost_per_trace_usd: float
    projected_monthly_usd: float
    savings_vs_baseline_pct: float
    safe_downgrade: bool
    semantic_pass_rate: float | None = None
    projected_batch_monthly_usd: float = 0.0


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: dict[str, ModelPricing] | None = None,
    *,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    batch_mode: bool = False,
) -> float:
    """Calculate single-trace USD cost accounting for cached input, cache writes, and Batch API."""
    table = pricing_table or MODEL_PRICING_PER_1M
    if model not in table:
        raise KeyError(f"Unknown model {model!r}; pass a custom pricing_table entry.")
    rates = table[model]

    cached_tok = max(0, min(cached_input_tokens, input_tokens))
    remaining = max(0, input_tokens - cached_tok)
    write_tok = max(0, min(cache_write_tokens, remaining))
    uncached_tok = max(0, remaining - write_tok)

    cached_rate = (
        rates.cached_input_per_1m if rates.cached_input_per_1m is not None else rates.input_per_1m
    )
    write_rate = (
        rates.cache_write_per_1m if rates.cache_write_per_1m is not None else rates.input_per_1m
    )

    cost = (
        (uncached_tok / 1_000_000.0) * rates.input_per_1m
        + (cached_tok / 1_000_000.0) * cached_rate
        + (write_tok / 1_000_000.0) * write_rate
        + (output_tokens / 1_000_000.0) * rates.output_per_1m
    )
    if batch_mode:
        cost *= max(0.0, 1.0 - rates.batch_discount)
    return cost


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[rank])


def evaluate_downgrade_matrix(
    runs: Iterable[TraceRunResult],
    *,
    baseline_model: str,
    monthly_trace_volume: int = 100_000,
    max_pass_rate_drop: float = 0.01,
    max_semantic_drop: float = 0.02,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> list[ModelTierSummary]:
    """Compare models across identical traces and flag safe cost-downgrade candidates."""
    by_model: dict[str, list[TraceRunResult]] = {}
    for run in runs:
        by_model.setdefault(run.model, []).append(run)

    if baseline_model not in by_model:
        raise ValueError(f"Baseline model {baseline_model!r} not found in run dataset.")

    def _avg_cost(items: list[TraceRunResult], *, apply_batch: bool = False) -> float:
        costs = [
            compute_cost_usd(
                item.model,
                item.input_tokens,
                item.output_tokens,
                pricing_table,
                cached_input_tokens=item.cached_input_tokens,
                cache_write_tokens=item.cache_write_tokens,
                batch_mode=apply_batch and item.batch_eligible,
            )
            for item in items
        ]
        return sum(costs) / len(costs)

    def _avg_semantic(items: list[TraceRunResult]) -> float | None:
        scores = [r.semantic_score for r in items if r.semantic_score is not None]
        if not scores:
            return None
        return sum(scores) / len(scores)

    baseline_runs = by_model[baseline_model]
    baseline_pass = sum(1 for r in baseline_runs if r.passed) / len(baseline_runs)
    baseline_semantic = _avg_semantic(baseline_runs)
    baseline_cost = _avg_cost(baseline_runs, apply_batch=False)

    summaries: list[ModelTierSummary] = []
    ordered_models = [baseline_model] + [m for m in by_model if m != baseline_model]

    for model in ordered_models:
        items = by_model[model]
        n = len(items)
        pass_rate = sum(1 for r in items if r.passed) / n
        semantic_rate = _avg_semantic(items)
        schema_err_rate = sum(1 for r in items if not r.schema_valid) / n
        loop_rate = sum(1 for r in items if r.retry_loop) / n
        latencies = [r.latency_ms for r in items]
        avg_cost = _avg_cost(items, apply_batch=False)
        avg_batch_cost = _avg_cost(items, apply_batch=True)
        monthly_usd = avg_cost * monthly_trace_volume
        batch_monthly_usd = avg_batch_cost * monthly_trace_volume
        savings_pct = ((baseline_cost - avg_cost) / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        semantic_ok = True
        if baseline_semantic is not None and semantic_rate is not None:
            semantic_ok = (baseline_semantic - semantic_rate) <= max_semantic_drop

        safe = (
            model != baseline_model
            and (baseline_pass - pass_rate) <= max_pass_rate_drop
            and semantic_ok
            and schema_err_rate == 0.0
            and loop_rate == 0.0
            and savings_pct > 0.0
        )

        summaries.append(
            ModelTierSummary(
                model=model,
                total_traces=n,
                pass_rate=pass_rate,
                schema_error_rate=schema_err_rate,
                retry_loop_rate=loop_rate,
                p50_latency_ms=_percentile(latencies, 50),
                p95_latency_ms=_percentile(latencies, 95),
                avg_cost_per_trace_usd=avg_cost,
                projected_monthly_usd=monthly_usd,
                savings_vs_baseline_pct=savings_pct,
                safe_downgrade=safe,
                semantic_pass_rate=semantic_rate,
                projected_batch_monthly_usd=batch_monthly_usd,
            )
        )

    return summaries


def load_runs_from_json(path: str | Path) -> tuple[str, int, list[TraceRunResult]]:
    """Load a multi-model benchmark dataset from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline = data["baseline_model"]
    monthly_volume = int(data.get("monthly_trace_volume", 100_000))
    runs = [TraceRunResult(**item) for item in data["runs"]]
    return baseline, monthly_volume, runs


def render_markdown_matrix(
    summaries: Sequence[ModelTierSummary],
    *,
    monthly_trace_volume: int = 100_000,
) -> str:
    """Render a client-ready Markdown cost, semantic & latency downgrade matrix."""
    has_semantic = any(row.semantic_pass_rate is not None for row in summaries)
    has_batch_diff = any(
        abs(row.projected_batch_monthly_usd - row.projected_monthly_usd) > 0.5
        for row in summaries
    )

    headers = ["Model", "Pass Rate"]
    align = [":---", ":---:"]
    if has_semantic:
        headers.append("Semantic")
        align.append(":---:")
    headers.extend(["Schema Errors", "Retry Loops", "p95 Latency", "Est. Monthly Cost"])
    align.extend([":---:", ":---:", ":---:", ":---:"])
    if has_batch_diff:
        headers.append("With Batch API")
        align.append(":---:")
    headers.extend(["Savings vs. Baseline", "Verdict"])
    align.extend([":---:", ":---"])

    lines = [
        f"### 3-Model Cost & Latency Downgrade Matrix ({monthly_trace_volume:,} traces/mo)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for idx, row in enumerate(summaries):
        verdict = (
            "Baseline"
            if idx == 0
            else ("SAFE DOWNGRADE" if row.safe_downgrade else "HOLD (Regression)")
        )
        savings_str = "—" if idx == 0 else f"{row.savings_vs_baseline_pct:+.1f}%"
        cells = [f"`{row.model}`", f"{row.pass_rate * 100:.1f}%"]
        if has_semantic:
            sem_str = "—" if row.semantic_pass_rate is None else f"{row.semantic_pass_rate * 100:.1f}%"
            cells.append(sem_str)
        cells.extend(
            [
                f"{row.schema_error_rate * 100:.1f}%",
                f"{row.retry_loop_rate * 100:.1f}%",
                f"{row.p95_latency_ms:.0f} ms",
                f"${row.projected_monthly_usd:,.0f}/mo",
            ]
        )
        if has_batch_diff:
            cells.append(f"${row.projected_batch_monthly_usd:,.0f}/mo")
        cells.extend([savings_str, f"**{verdict}**"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

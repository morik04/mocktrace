"""3-Model Cost & Latency Downgrade Matrix for LLM agent trace replays."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ModelPricing:
    """Published API token pricing in USD per 1M tokens."""

    input_per_1m: float
    output_per_1m: float


# Reference USD / 1M token pricing (overrideable per audit for exact vendor rates).
MODEL_PRICING_PER_1M: dict[str, ModelPricing] = {
    "claude-sonnet-4": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "claude-haiku-4.5": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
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


@dataclass(frozen=True)
class ModelTierSummary:
    """Aggregated quality, reliability, latency, and cost metrics for one model tier."""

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


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Calculate single-trace USD cost from token counts."""
    table = pricing_table or MODEL_PRICING_PER_1M
    if model not in table:
        raise KeyError(f"Unknown model {model!r}; pass a custom pricing_table entry.")
    rates = table[model]
    return (input_tokens / 1_000_000.0) * rates.input_per_1m + (
        output_tokens / 1_000_000.0
    ) * rates.output_per_1m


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
    pricing_table: dict[str, ModelPricing] | None = None,
) -> list[ModelTierSummary]:
    """Compare models across identical traces and flag safe cost-downgrade candidates."""
    by_model: dict[str, list[TraceRunResult]] = {}
    for run in runs:
        by_model.setdefault(run.model, []).append(run)

    if baseline_model not in by_model:
        raise ValueError(f"Baseline model {baseline_model!r} not found in run dataset.")

    def _avg_cost(items: list[TraceRunResult]) -> float:
        costs = [
            compute_cost_usd(item.model, item.input_tokens, item.output_tokens, pricing_table)
            for item in items
        ]
        return sum(costs) / len(costs)

    baseline_runs = by_model[baseline_model]
    baseline_pass = sum(1 for r in baseline_runs if r.passed) / len(baseline_runs)
    baseline_cost = _avg_cost(baseline_runs)

    summaries: list[ModelTierSummary] = []
    ordered_models = [baseline_model] + [m for m in by_model if m != baseline_model]

    for model in ordered_models:
        items = by_model[model]
        n = len(items)
        pass_rate = sum(1 for r in items if r.passed) / n
        schema_err_rate = sum(1 for r in items if not r.schema_valid) / n
        loop_rate = sum(1 for r in items if r.retry_loop) / n
        latencies = [r.latency_ms for r in items]
        avg_cost = _avg_cost(items)
        monthly_usd = avg_cost * monthly_trace_volume
        savings_pct = ((baseline_cost - avg_cost) / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        safe = (
            model != baseline_model
            and (baseline_pass - pass_rate) <= max_pass_rate_drop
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
    """Render a client-ready Markdown cost & latency downgrade matrix."""
    lines = [
        f"### 3-Model Cost & Latency Downgrade Matrix ({monthly_trace_volume:,} traces/mo)",
        "",
        "| Model | Pass Rate | Schema Errors | Retry Loops | p95 Latency | Est. Monthly Cost | Savings vs. Baseline | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, row in enumerate(summaries):
        verdict = (
            "Baseline"
            if idx == 0
            else ("SAFE DOWNGRADE" if row.safe_downgrade else "HOLD (Regression)")
        )
        savings_str = "—" if idx == 0 else f"{row.savings_vs_baseline_pct:+.1f}%"
        lines.append(
            f"| `{row.model}` | {row.pass_rate * 100:.1f}% | {row.schema_error_rate * 100:.1f}% | "
            f"{row.retry_loop_rate * 100:.1f}% | {row.p95_latency_ms:.0f} ms | "
            f"${row.projected_monthly_usd:,.0f}/mo | {savings_str} | **{verdict}** |"
        )
    return "\n".join(lines)

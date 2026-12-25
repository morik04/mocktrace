"""Tests for Multi-Model Cost, Caching, Batch, Semantic Matrix & Live Benchmark Runner."""

from __future__ import annotations

import json
from pathlib import Path

from mocktrace import (
    GoldenCase,
    LiveModelResponse,
    TraceRunResult,
    compute_cost_usd,
    evaluate_downgrade_matrix,
    render_markdown_matrix,
    run_live_benchmark,
)
from mocktrace.cli import main as cli_main
from mocktrace.matrix import load_runs_from_json
from mocktrace.runner import load_golden_cases, save_benchmark_runs

TRACES_DIR = Path(__file__).resolve().parent.parent / "examples" / "traces"


def test_downgrade_matrix_flags_safe_haiku_and_blocks_regressing_mini() -> None:
    baseline, volume, runs = load_runs_from_json(TRACES_DIR / "model_downgrade_runs.json")
    summaries = evaluate_downgrade_matrix(
        runs,
        baseline_model=baseline,
        monthly_trace_volume=volume,
    )

    by_model = {s.model: s for s in summaries}
    assert by_model["claude-sonnet-4"].safe_downgrade is False  # baseline
    assert by_model["claude-haiku-4.5"].safe_downgrade is True
    assert 65.0 < by_model["claude-haiku-4.5"].savings_vs_baseline_pct < 70.0
    assert by_model["claude-haiku-4.5"].semantic_pass_rate is not None
    assert by_model["gpt-4o-mini"].safe_downgrade is False  # schema errors + retry loop

    markdown = render_markdown_matrix(summaries, monthly_trace_volume=volume)
    assert "SAFE DOWNGRADE" in markdown
    assert "HOLD (Regression)" in markdown
    assert "Semantic" in markdown


def test_cached_input_and_batch_api_pricing_math() -> None:
    uncached = compute_cost_usd("claude-sonnet-4", input_tokens=10_000, output_tokens=500)
    cached = compute_cost_usd(
        "claude-sonnet-4",
        input_tokens=10_000,
        output_tokens=500,
        cached_input_tokens=8_000,
    )
    batched = compute_cost_usd(
        "claude-sonnet-4",
        input_tokens=10_000,
        output_tokens=500,
        cached_input_tokens=8_000,
        batch_mode=True,
    )

    assert cached < uncached * 0.5
    assert abs(batched - (cached * 0.5)) < 1e-9


def test_semantic_regression_blocks_downgrade_even_with_valid_schema() -> None:
    runs = [
        TraceRunResult("t1", "claude-sonnet-4", True, True, False, 4000, 400, 1500.0, semantic_score=0.96),
        TraceRunResult("t2", "claude-sonnet-4", True, True, False, 4000, 400, 1500.0, semantic_score=0.94),
        TraceRunResult("t1", "gpt-4.1-mini", True, True, False, 4000, 400, 600.0, semantic_score=0.72),
        TraceRunResult("t2", "gpt-4.1-mini", True, True, False, 4000, 400, 600.0, semantic_score=0.74),
    ]
    summaries = evaluate_downgrade_matrix(runs, baseline_model="claude-sonnet-4", max_semantic_drop=0.02)
    by_model = {s.model: s for s in summaries}
    assert by_model["gpt-4.1-mini"].schema_error_rate == 0.0
    assert by_model["gpt-4.1-mini"].safe_downgrade is False


def test_live_benchmark_runner_grades_schema_and_semantics(tmp_path: Path) -> None:
    cases_file = tmp_path / "golden.json"
    cases_file.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "trace_id": "inv_01",
                        "system_prompt": "Extract invoice fields as JSON.",
                        "user_prompt": "Invoice #104 total $450.00 due net-30.",
                        "output_schema": {
                            "type": "object",
                            "required": ["invoice_id", "total"],
                            "properties": {
                                "invoice_id": {"type": "string"},
                                "total": {"type": "number"},
                            },
                        },
                        "required_keywords": ["104", "450"],
                        "batch_eligible": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_provider(model: str, case: GoldenCase) -> LiveModelResponse:
        if model == "claude-sonnet-4":
            return LiveModelResponse(
                text='{"invoice_id": "104", "total": 450}',
                input_tokens=3000,
                output_tokens=80,
                cached_input_tokens=2000,
                latency_ms=1100.0,
            )
        return LiveModelResponse(
            text='{"invoice_id": "104", "total": 450}',
            input_tokens=3000,
            output_tokens=75,
            cached_input_tokens=2000,
            latency_ms=420.0,
        )

    cases = load_golden_cases(cases_file)
    runs = run_live_benchmark(cases, ["claude-sonnet-4", "claude-haiku-4.5"], provider_fn=fake_provider)
    assert len(runs) == 2
    assert all(r.passed and r.schema_valid and r.semantic_score == 1.0 for r in runs)

    out_json = save_benchmark_runs(
        tmp_path / "runs.json",
        baseline_model="claude-sonnet-4",
        monthly_trace_volume=500_000,
        runs=runs,
    )
    baseline, vol, reloaded = load_runs_from_json(out_json)
    summaries = evaluate_downgrade_matrix(reloaded, baseline_model=baseline, monthly_trace_volume=vol)
    md = render_markdown_matrix(summaries, monthly_trace_volume=vol)
    assert "With Batch API" in md
    assert "SAFE DOWNGRADE" in md


def test_cli_replay_and_matrix_exit_zero(capsys) -> None:
    rc_replay = cli_main(["replay", str(TRACES_DIR / "support_mcp_agent.json"), "--max-tokens", "6000"])
    assert rc_replay == 0
    captured = capsys.readouterr()
    assert "[PASS] Replayed cassette 'support_mcp_agent'" in captured.out

    rc_matrix = cli_main(["matrix", str(TRACES_DIR / "model_downgrade_runs.json")])
    assert rc_matrix == 0
    captured = capsys.readouterr()
    assert "3-Model Cost & Latency Downgrade Matrix" in captured.out

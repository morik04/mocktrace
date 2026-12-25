"""Command-line interface for MockTrace cassette inspection, live benchmarking, and cost matrices."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .assertions import assert_no_retry_loops, assert_token_budget
from .cassette import TraceCassette
from .matrix import (
    evaluate_downgrade_matrix,
    load_runs_from_json,
    render_markdown_matrix,
)
from .runner import load_golden_cases, run_live_benchmark, save_benchmark_runs


def _cmd_replay(args: argparse.Namespace) -> int:
    cassette = TraceCassette.load(args.cassette, mode="replay", strict=args.strict)
    for rec in cassette.records:
        try:
            cassette.invoke(rec.tool, rec.arguments)
        except RuntimeError:
            # Recorded tool errors are expected during trace verification.
            pass

    assert_no_retry_loops(
        cassette.history,
        max_consecutive_same_tool=args.max_consecutive,
        max_identical_calls=args.max_identical,
    )
    if args.max_tokens is not None:
        assert_token_budget(cassette.history, max_total_tokens=args.max_tokens)

    total_tokens = sum(r.input_tokens + r.output_tokens for r in cassette.history)
    total_ms = sum(r.latency_ms for r in cassette.history)
    print(
        f"[PASS] Replayed cassette '{cassette.name}': {len(cassette.history)} tool calls, "
        f"{total_tokens} tokens, {total_ms:.1f}ms total recorded latency."
    )
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    baseline, volume, runs = load_runs_from_json(args.dataset)
    if args.volume is not None:
        volume = args.volume
    summaries = evaluate_downgrade_matrix(
        runs,
        baseline_model=baseline,
        monthly_trace_volume=volume,
    )
    report = render_markdown_matrix(summaries, monthly_trace_volume=volume)
    print(report)
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cases = load_golden_cases(args.cases)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        raise ValueError("Provide at least one model via --models (comma-separated).")

    runs = run_live_benchmark(cases, models, min_semantic_score=args.min_semantic)
    baseline = args.baseline or models[0]
    save_benchmark_runs(
        args.output,
        baseline_model=baseline,
        monthly_trace_volume=args.volume,
        runs=runs,
    )
    summaries = evaluate_downgrade_matrix(
        runs,
        baseline_model=baseline,
        monthly_trace_volume=args.volume,
    )
    print(render_markdown_matrix(summaries, monthly_trace_volume=args.volume))
    print(f"\nSaved {len(runs)} live benchmark runs to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mocktrace",
        description="Deterministic mock-tool replay & LLM cost-downgrade CLI for AI agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_replay = sub.add_parser("replay", help="Verify a saved trace cassette offline.")
    p_replay.add_argument("cassette", help="Path to JSON cassette file.")
    p_replay.add_argument("--strict", action="store_true", help="Enforce exact SHA-256 argument matching.")
    p_replay.add_argument("--max-consecutive", type=int, default=2, help="Max consecutive calls to same tool.")
    p_replay.add_argument("--max-identical", type=int, default=2, help="Max identical tool+arg invocations.")
    p_replay.add_argument("--max-tokens", type=int, default=None, help="Optional total token ceiling.")
    p_replay.set_defaults(func=_cmd_replay)

    p_matrix = sub.add_parser("matrix", help="Generate a multi-model cost, semantic & latency downgrade matrix.")
    p_matrix.add_argument("dataset", help="Path to multi-model trace runs JSON.")
    p_matrix.add_argument("--volume", type=int, default=None, help="Override monthly trace volume.")
    p_matrix.add_argument("--output", type=str, default=None, help="Optional Markdown report output path.")
    p_matrix.set_defaults(func=_cmd_matrix)

    p_bench = sub.add_parser("benchmark", help="Run Layer 2 live golden-set traces across candidate models.")
    p_bench.add_argument("cases", help="Path to golden-set JSON cases file.")
    p_bench.add_argument("--models", required=True, help="Comma-separated model list (first is baseline).")
    p_bench.add_argument("--baseline", default=None, help="Override baseline model name.")
    p_bench.add_argument("--volume", type=int, default=100_000, help="Monthly trace volume for projection.")
    p_bench.add_argument("--min-semantic", type=float, default=0.85, help="Minimum semantic rubric pass threshold.")
    p_bench.add_argument("--output", default="benchmark_runs.json", help="Output JSON path for recorded runs.")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (AssertionError, ValueError, RuntimeError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

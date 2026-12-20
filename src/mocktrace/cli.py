"""Command-line interface for MockTrace cassette inspection and cost matrix reports."""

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


def _cmd_replay(args: argparse.Namespace) -> int:
    cassette = TraceCassette.load(args.cassette, mode="replay", strict=True)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mocktrace",
        description="Deterministic mock-tool replay & LLM cost-downgrade CLI for AI agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_replay = sub.add_parser("replay", help="Verify a saved trace cassette offline.")
    p_replay.add_argument("cassette", help="Path to JSON cassette file.")
    p_replay.add_argument("--max-consecutive", type=int, default=2, help="Max consecutive calls to same tool.")
    p_replay.add_argument("--max-identical", type=int, default=2, help="Max identical tool+arg invocations.")
    p_replay.add_argument("--max-tokens", type=int, default=None, help="Optional total token ceiling.")
    p_replay.set_defaults(func=_cmd_replay)

    p_matrix = sub.add_parser("matrix", help="Generate a 3-model cost & latency downgrade matrix.")
    p_matrix.add_argument("dataset", help="Path to multi-model trace runs JSON.")
    p_matrix.add_argument("--volume", type=int, default=None, help="Override monthly trace volume.")
    p_matrix.add_argument("--output", type=str, default=None, help="Optional Markdown report output path.")
    p_matrix.set_defaults(func=_cmd_matrix)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except AssertionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

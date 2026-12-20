"""Tests for 3-Model Cost & Latency Downgrade Matrix calculations and CLI."""

from __future__ import annotations

from pathlib import Path

from mocktrace import evaluate_downgrade_matrix, render_markdown_matrix
from mocktrace.cli import main as cli_main
from mocktrace.matrix import load_runs_from_json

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
    assert by_model["claude-haiku-4.5"].savings_vs_baseline_pct > 70.0
    assert by_model["gpt-4o-mini"].safe_downgrade is False  # schema errors + retry loop

    markdown = render_markdown_matrix(summaries, monthly_trace_volume=volume)
    assert "SAFE DOWNGRADE" in markdown
    assert "HOLD (Regression)" in markdown


def test_cli_replay_and_matrix_exit_zero(capsys) -> None:
    rc_replay = cli_main(["replay", str(TRACES_DIR / "support_mcp_agent.json"), "--max-tokens", "6000"])
    assert rc_replay == 0
    captured = capsys.readouterr()
    assert "[PASS] Replayed cassette 'support_mcp_agent'" in captured.out

    rc_matrix = cli_main(["matrix", str(TRACES_DIR / "model_downgrade_runs.json")])
    assert rc_matrix == 0
    captured = capsys.readouterr()
    assert "3-Model Cost & Latency Downgrade Matrix" in captured.out

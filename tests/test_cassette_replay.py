"""Tests for deterministic TraceCassette recording, structural replay, strict replay, and fault injection."""

from __future__ import annotations

from pathlib import Path

import pytest

from mocktrace import CassetteMissError, TraceCassette

TRACES_DIR = Path(__file__).resolve().parent.parent / "examples" / "traces"


def test_record_and_replay_roundtrip(tmp_path: Path) -> None:
    cassette_file = tmp_path / "recorded.json"
    recorder = TraceCassette(name="sql_agent", mode="record")

    res = recorder.invoke(
        "run_sql",
        {"query": "SELECT count(*) FROM invoices"},
        live_fn=lambda args: {"rows": [{"count": 42}]},
        input_tokens=620,
        output_tokens=45,
    )
    assert res == {"rows": [{"count": 42}]}
    recorder.save(cassette_file)

    replayer = TraceCassette.load(cassette_file, mode="replay", strict=True)
    replayed = replayer.invoke("run_sql", {"query": "SELECT count(*) FROM invoices"})
    assert replayed == {"rows": [{"count": 42}]}
    assert len(replayer.history) == 1
    assert replayer.history[0].input_tokens == 620


def test_structural_contract_replay_tolerates_prompt_wording() -> None:
    # Default strict=False matches same tool + argument contract shape without VCR fragility.
    cassette = TraceCassette.load(TRACES_DIR / "support_mcp_agent.json")
    assert cassette.strict is False

    replayed = cassette.invoke(
        "search_docs",
        {"query": "rephrased webhook 401 signature question", "top_k": 5},
    )
    assert "hits" in replayed
    assert len(cassette.history) == 1
    assert cassette.history[0].arguments["top_k"] == 5


def test_strict_replay_fails_fast_on_argument_drift() -> None:
    cassette = TraceCassette.load(TRACES_DIR / "browser_action_agent.json", strict=True)
    with pytest.raises(CassetteMissError):
        cassette.invoke("navigate", {"url": "https://portal.example.test/wrong-route"})


def test_adversarial_fault_injection_triggers_on_selected_call() -> None:
    cassette = TraceCassette.load(TRACES_DIR / "browser_action_agent.json", strict=True)
    cassette.inject_fault("navigate", "429 Rate Limit Exceeded", fail_on_calls=(1,))

    with pytest.raises(RuntimeError, match="429 Rate Limit Exceeded"):
        cassette.invoke("navigate", {"url": "https://portal.example.test/invoices"})

    # Second attempt succeeds cleanly from cassette without network access.
    recovered = cassette.invoke("navigate", {"url": "https://portal.example.test/invoices"})
    assert recovered["status"] == 200
    assert len(cassette.history) == 2
    assert cassette.history[0].error == "429 Rate Limit Exceeded"
    assert cassette.history[1].error is None

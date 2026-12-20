"""Tests for silent JSON schema regressions, retry loops, and token/latency budgets."""

from __future__ import annotations

import pytest

from mocktrace import (
    AssertionFailure,
    ToolCallRecord,
    assert_latency_budget,
    assert_no_retry_loops,
    assert_token_budget,
    assert_tool_sequence,
    assert_valid_tool_schema,
)

SCHEMAS = {
    "extract_table": {
        "type": "object",
        "required": ["selector", "columns"],
        "additionalProperties": False,
        "properties": {
            "selector": {"type": "string", "minLength": 1},
            "columns": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
        },
    },
    "navigate": {
        "type": "object",
        "required": ["url"],
        "additionalProperties": False,
        "properties": {"url": {"type": "string", "minLength": 8}},
    },
}


def test_valid_tool_schema_passes() -> None:
    history = [
        ToolCallRecord(tool="navigate", arguments={"url": "https://app.example.test"}),
        ToolCallRecord(
            tool="extract_table",
            arguments={"selector": "table#ledger", "columns": ["id", "total"]},
        ),
    ]
    assert_valid_tool_schema(history, SCHEMAS)
    assert_tool_sequence(history, ["navigate", "extract_table"], exact=True)


def test_catches_silent_schema_drift_and_wrong_type() -> None:
    drifted_history = [
        ToolCallRecord(
            tool="extract_table",
            arguments={
                "selector": "table#ledger",
                "columns": "id,total",  # Model emitted string instead of array
                "hallucinated_flag": True,  # Unexpected extra key
            },
        )
    ]
    with pytest.raises(AssertionFailure) as exc_info:
        assert_valid_tool_schema(drifted_history, SCHEMAS)

    msg = str(exc_info.value)
    assert "expected type 'array'" in msg
    assert "unexpected additional property" in msg


def test_catches_consecutive_retry_loop() -> None:
    looping = [
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test/1"}),
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test/2"}),
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test/3"}),
    ]
    with pytest.raises(AssertionFailure, match="Retry loop detected"):
        assert_no_retry_loops(looping, max_consecutive_same_tool=2)


def test_catches_non_consecutive_duplicate_call_loop() -> None:
    ping_pong = [
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test"}),
        ToolCallRecord(tool="extract_table", arguments={"selector": "x", "columns": ["a"]}),
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test"}),
        ToolCallRecord(tool="extract_table", arguments={"selector": "x", "columns": ["a"]}),
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test"}),
    ]
    with pytest.raises(AssertionFailure, match="Duplicate tool-call loop"):
        assert_no_retry_loops(ping_pong, max_consecutive_same_tool=2, max_identical_calls=2)


def test_token_and_latency_budget_guardrails() -> None:
    history = [
        ToolCallRecord(tool="navigate", arguments={"url": "https://a.test"}, input_tokens=4000, output_tokens=500, latency_ms=900.0),
        ToolCallRecord(tool="extract_table", arguments={"selector": "t", "columns": ["a"]}, input_tokens=4500, output_tokens=600, latency_ms=1100.0),
    ]
    assert_token_budget(history, max_total_tokens=10000)
    assert_latency_budget(history, max_total_latency_ms=2500.0)

    with pytest.raises(AssertionFailure, match="Token budget exceeded"):
        assert_token_budget(history, max_total_tokens=8000)

    with pytest.raises(AssertionFailure, match="Latency budget exceeded"):
        assert_latency_budget(history, max_total_latency_ms=1500.0)

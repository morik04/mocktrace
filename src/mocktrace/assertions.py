"""Deterministic Pytest assertions for AI agent tool-calling regressions."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from .cassette import ToolCallRecord
from .schema import validate_json_schema


class AssertionFailure(AssertionError):
    """Raised when an agent trace violates a deterministic QA invariant."""


def assert_valid_tool_schema(
    history: Sequence[ToolCallRecord],
    schemas: dict[str, dict[str, Any]],
    *,
    allow_unknown_tools: bool = False,
) -> None:
    """Assert every emitted tool call conforms to its JSON Schema contract."""
    errors: list[str] = []
    for idx, rec in enumerate(history, start=1):
        schema = schemas.get(rec.tool)
        if schema is None:
            if not allow_unknown_tools:
                errors.append(f"turn {idx}: unexpected tool {rec.tool!r} (not in declared schema map)")
            continue
        violations = validate_json_schema(rec.arguments, schema)
        for violation in violations:
            errors.append(f"turn {idx} ({rec.tool}): {violation}")

    if errors:
        bullet_list = "\n  - ".join(errors)
        raise AssertionFailure(f"Tool-call schema regression detected:\n  - {bullet_list}")


def assert_no_retry_loops(
    history: Sequence[ToolCallRecord],
    *,
    max_consecutive_same_tool: int = 2,
    max_identical_calls: int = 2,
) -> None:
    """Catch silent retry loops and stuck tool-calling cycles."""
    consecutive = 0
    prev_tool: str | None = None
    for idx, rec in enumerate(history, start=1):
        if rec.tool == prev_tool:
            consecutive += 1
        else:
            consecutive = 1
            prev_tool = rec.tool

        if consecutive > max_consecutive_same_tool:
            raise AssertionFailure(
                f"Retry loop detected at turn {idx}: tool {rec.tool!r} called "
                f"{consecutive} times consecutively (limit={max_consecutive_same_tool})"
            )

    fingerprint_counts = Counter(rec.fingerprint() for rec in history)
    for rec in history:
        count = fingerprint_counts[rec.fingerprint()]
        if count > max_identical_calls:
            raise AssertionFailure(
                f"Duplicate tool-call loop detected: {rec.tool!r} with identical arguments "
                f"invoked {count} times (limit={max_identical_calls})"
            )


def assert_token_budget(
    history: Sequence[ToolCallRecord],
    *,
    max_total_tokens: int,
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> None:
    """Guard against silent prompt/context token bloat across PRs."""
    total_in = sum(rec.input_tokens for rec in history)
    total_out = sum(rec.output_tokens for rec in history)
    total = total_in + total_out

    if total > max_total_tokens:
        raise AssertionFailure(
            f"Token budget exceeded: total={total} (in={total_in}, out={total_out}) > limit={max_total_tokens}"
        )
    if max_input_tokens is not None and total_in > max_input_tokens:
        raise AssertionFailure(f"Input token budget exceeded: {total_in} > {max_input_tokens}")
    if max_output_tokens is not None and total_out > max_output_tokens:
        raise AssertionFailure(f"Output token budget exceeded: {total_out} > {max_output_tokens}")


def assert_latency_budget(
    history: Sequence[ToolCallRecord],
    *,
    max_total_latency_ms: float,
) -> None:
    """Fail CI if cumulative tool/agent step latency exceeds SLA."""
    total_ms = sum(rec.latency_ms for rec in history)
    if total_ms > max_total_latency_ms:
        raise AssertionFailure(
            f"Latency budget exceeded: {total_ms:.1f}ms > limit={max_total_latency_ms:.1f}ms"
        )


def assert_tool_sequence(
    history: Sequence[ToolCallRecord],
    expected_tools: Sequence[str],
    *,
    exact: bool = False,
) -> None:
    """Assert expected tools were invoked in order (subsequence or exact match)."""
    actual = [rec.tool for rec in history]
    if exact:
        if actual != list(expected_tools):
            raise AssertionFailure(f"Tool sequence mismatch: expected {list(expected_tools)}, got {actual}")
        return

    it = iter(actual)
    for required_tool in expected_tools:
        if required_tool not in it:
            raise AssertionFailure(
                f"Expected ordered tool subsequence {list(expected_tools)} not satisfied by {actual}"
            )

"""Deterministic tool-call record-and-replay cassette for CI/CD agent tests."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


class CassetteMissError(RuntimeError):
    """Raised during strict replay when an agent emits an unrecorded tool call."""


@dataclass
class ToolCallRecord:
    """Single recorded tool or MCP invocation inside an agent execution trace."""

    tool: str
    arguments: dict[str, Any]
    response: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    turn: int = 0

    def fingerprint(self) -> str:
        """Stable SHA-256 hash of (tool, canonical JSON arguments)."""
        canonical = json.dumps(
            {"tool": self.tool, "arguments": self.arguments},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class FaultRule:
    """Adversarial fault injection rule for chaos-testing agent retry handling."""

    tool: str
    error_message: str
    fail_on_calls: tuple[int, ...] = (1,)


@dataclass
class TraceCassette:
    """Record-and-replay mock store for multi-turn AI agent tool calls.

    Modes:
    - ``replay`` (default): Replays recorded tool responses offline with zero live API calls.
      Raises ``CassetteMissError`` on unexpected tool calls when ``strict=True``.
    - ``record``: Executes the real callable tool and persists every call to JSON.
    """

    name: str
    records: list[ToolCallRecord] = field(default_factory=list)
    mode: str = "replay"
    strict: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._replay_history: list[ToolCallRecord] = []
        self._fault_rules: list[FaultRule] = []
        self._call_counts: dict[str, int] = {}
        self._cursor_by_key: dict[str, int] = {}

    @property
    def history(self) -> list[ToolCallRecord]:
        """All tool calls observed during this session (for Pytest assertions)."""
        return list(self._replay_history)

    def inject_fault(
        self,
        tool: str,
        error_message: str = "503 Service Unavailable (injected)",
        *,
        fail_on_calls: tuple[int, ...] = (1,),
    ) -> None:
        """Register an adversarial fault rule to test agent recovery & retry loops."""
        self._fault_rules.append(
            FaultRule(tool=tool, error_message=error_message, fail_on_calls=fail_on_calls)
        )

    def clear_history(self) -> None:
        self._replay_history.clear()
        self._call_counts.clear()
        self._cursor_by_key.clear()

    def _lookup_key(self, tool: str, arguments: dict[str, Any]) -> str:
        return ToolCallRecord(tool=tool, arguments=arguments).fingerprint()

    def _matching_records(self, tool: str, arguments: dict[str, Any]) -> list[ToolCallRecord]:
        key = self._lookup_key(tool, arguments)
        exact = [rec for rec in self.records if rec.fingerprint() == key]
        if exact:
            return exact
        if not self.strict:
            return [rec for rec in self.records if rec.tool == tool]
        return []

    def invoke(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        live_fn: Callable[[dict[str, Any]], Any] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> Any:
        """Execute or deterministically replay a tool call."""
        turn_index = len(self._replay_history) + 1
        self._call_counts[tool] = self._call_counts.get(tool, 0) + 1
        call_num = self._call_counts[tool]

        # Check adversarial fault injection rules first.
        for rule in self._fault_rules:
            if rule.tool == tool and call_num in rule.fail_on_calls:
                rec = ToolCallRecord(
                    tool=tool,
                    arguments=arguments,
                    error=rule.error_message,
                    latency_ms=1.0,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    turn=turn_index,
                )
                self._replay_history.append(rec)
                raise RuntimeError(rule.error_message)

        if self.mode == "record":
            if live_fn is None:
                raise ValueError(f"live_fn must be provided when recording tool {tool!r}")
            t0 = time.perf_counter()
            try:
                result = live_fn(arguments)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                rec = ToolCallRecord(
                    tool=tool,
                    arguments=arguments,
                    response=result,
                    latency_ms=round(elapsed_ms, 2),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    turn=turn_index,
                )
                self.records.append(rec)
                self._replay_history.append(rec)
                return result
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                rec = ToolCallRecord(
                    tool=tool,
                    arguments=arguments,
                    error=str(exc),
                    latency_ms=round(elapsed_ms, 2),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    turn=turn_index,
                )
                self.records.append(rec)
                self._replay_history.append(rec)
                raise

        matches = self._matching_records(tool, arguments)
        if not matches:
            raise CassetteMissError(
                f"No recorded response in cassette {self.name!r} for tool={tool!r} "
                f"arguments={json.dumps(arguments, sort_keys=True)}"
            )

        cursor_key = self._lookup_key(tool, arguments) if self.strict else tool
        idx = self._cursor_by_key.get(cursor_key, 0)
        selected = matches[min(idx, len(matches) - 1)]
        self._cursor_by_key[cursor_key] = idx + 1

        observed = ToolCallRecord(
            tool=tool,
            arguments=arguments,
            response=selected.response,
            error=selected.error,
            latency_ms=selected.latency_ms,
            input_tokens=input_tokens or selected.input_tokens,
            output_tokens=output_tokens or selected.output_tokens,
            turn=turn_index,
        )
        self._replay_history.append(observed)

        if selected.error:
            raise RuntimeError(selected.error)
        return selected.response

    def save(self, path: str | Path) -> Path:
        """Persist cassette to a human-diffable JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "name": self.name,
            "metadata": self.metadata,
            "records": [asdict(rec) for rec in self.records],
        }
        target.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        mode: str = "replay",
        strict: bool = True,
    ) -> TraceCassette:
        """Load a saved JSON trace cassette for offline CI replay."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        records = [ToolCallRecord(**item) for item in raw.get("records", [])]
        return cls(
            name=raw.get("name", Path(path).stem),
            records=records,
            mode=mode,
            strict=strict,
            metadata=raw.get("metadata", {}),
        )

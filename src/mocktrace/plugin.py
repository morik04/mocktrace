"""Pytest plugin exposing deterministic MockTrace fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from .cassette import TraceCassette
from .mcp import MockMCPServer


@pytest.fixture
def mocktrace_cassette() -> Callable[..., TraceCassette]:
    """Factory fixture to load a TraceCassette JSON file (structural matching by default)."""

    def _load(path: str | Path, *, strict: bool = False) -> TraceCassette:
        return TraceCassette.load(path, mode="replay", strict=strict)

    return _load


@pytest.fixture
def mocktrace_mcp() -> Callable[..., MockMCPServer]:
    """Factory fixture to spin up an in-process deterministic MockMCPServer."""

    def _build(
        cassette_path: str | Path,
        tool_schemas: dict,
        *,
        strict: bool = False,
    ) -> MockMCPServer:
        cassette = TraceCassette.load(cassette_path, mode="replay", strict=strict)
        return MockMCPServer(cassette=cassette, tool_schemas=tool_schemas)

    return _build

"""Expose MockTrace Pytest fixtures even when running tests without package installation."""

from mocktrace.plugin import mocktrace_cassette, mocktrace_mcp  # noqa: F401

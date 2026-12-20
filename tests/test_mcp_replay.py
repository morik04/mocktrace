"""Tests for deterministic MCP JSON-RPC 2.0 server mocking via Pytest fixtures."""

from __future__ import annotations

from pathlib import Path

from examples.demo_agent import SUPPORT_TOOL_SCHEMAS, run_support_triage_workflow
from mocktrace import assert_no_retry_loops, assert_token_budget, assert_tool_sequence

TRACES_DIR = Path(__file__).resolve().parent.parent / "examples" / "traces"


def test_mcp_support_agent_deterministic_replay(mocktrace_mcp) -> None:
    server = mocktrace_mcp(TRACES_DIR / "support_mcp_agent.json", SUPPORT_TOOL_SCHEMAS)

    listed = server.handle_jsonrpc({"jsonrpc": "2.0", "id": 0, "method": "tools/list"})
    tool_names = [t["name"] for t in listed["result"]["tools"]]
    assert set(tool_names) == {"search_docs", "lookup_customer_plan", "create_ticket_draft"}

    out = run_support_triage_workflow(server)
    assert out["draft"]["result"]["isError"] is False
    assert "drf_4409" in out["draft"]["result"]["content"][0]["text"]

    assert_tool_sequence(
        server.cassette.history,
        ["search_docs", "lookup_customer_plan", "create_ticket_draft"],
        exact=True,
    )
    assert_no_retry_loops(server.cassette.history)
    assert_token_budget(server.cassette.history, max_total_tokens=6000)


def test_mcp_rejects_malformed_tool_arguments_with_jsonrpc_32602(mocktrace_mcp) -> None:
    server = mocktrace_mcp(TRACES_DIR / "support_mcp_agent.json", SUPPORT_TOOL_SCHEMAS)

    bad_call = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "create_ticket_draft",
                "arguments": {
                    "account_id": "acct_99412",
                    "priority": "CRITICAL_NOW",  # Not in enum
                    "summary": "short",  # Fails minLength 10
                },
            },
        }
    )
    assert bad_call["error"]["code"] == -32602
    assert any("enum" in msg for msg in bad_call["error"]["data"])
    assert any("minLength" in msg for msg in bad_call["error"]["data"])

"""Minimal runnable example showing a deterministic MCP agent replay."""

from __future__ import annotations

from pathlib import Path

from mocktrace import (
    MockMCPServer,
    TraceCassette,
    assert_no_retry_loops,
    assert_token_budget,
    assert_tool_sequence,
)

SUPPORT_TOOL_SCHEMAS = {
    "search_docs": {
        "type": "object",
        "required": ["query", "top_k"],
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "minLength": 1},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    },
    "lookup_customer_plan": {
        "type": "object",
        "required": ["account_id"],
        "additionalProperties": False,
        "properties": {
            "account_id": {"type": "string", "minLength": 4},
        },
    },
    "create_ticket_draft": {
        "type": "object",
        "required": ["account_id", "priority", "summary"],
        "additionalProperties": False,
        "properties": {
            "account_id": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
            "summary": {"type": "string", "minLength": 10},
        },
    },
}


def run_support_triage_workflow(mcp_server: MockMCPServer) -> dict:
    """Simulate a 3-turn MCP support triage agent executing against MockMCPServer."""
    r1 = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "search_docs",
                "arguments": {"query": "webhook signature verification 401", "top_k": 3},
            },
        }
    )
    r2 = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "lookup_customer_plan",
                "arguments": {"account_id": "acct_99412"},
            },
        }
    )
    r3 = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "create_ticket_draft",
                "arguments": {
                    "account_id": "acct_99412",
                    "priority": "high",
                    "summary": "Webhook 401 caused by parsed-body HMAC mismatch; share raw-bytes guide.",
                },
            },
        }
    )
    return {"doc_search": r1, "plan": r2, "draft": r3}


if __name__ == "__main__":
    cassette_path = Path(__file__).parent / "traces" / "support_mcp_agent.json"
    cassette = TraceCassette.load(cassette_path)
    server = MockMCPServer(cassette=cassette, tool_schemas=SUPPORT_TOOL_SCHEMAS)
    output = run_support_triage_workflow(server)

    assert_tool_sequence(
        cassette.history,
        ["search_docs", "lookup_customer_plan", "create_ticket_draft"],
        exact=True,
    )
    assert_no_retry_loops(cassette.history)
    assert_token_budget(cassette.history, max_total_tokens=6000)
    print("Deterministic MCP replay passed:", output["draft"]["result"])

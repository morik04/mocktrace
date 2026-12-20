"""Deterministic Model Context Protocol (MCP) JSON-RPC 2.0 mock server for CI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .cassette import TraceCassette
from .schema import validate_json_schema


@dataclass(frozen=True)
class MCPToolRequest:
    """Normalized MCP JSON-RPC 2.0 request."""

    method: str
    params: dict[str, Any] = field(default_factory=dict)
    request_id: int | str = 1


@dataclass(frozen=True)
class MCPToolResponse:
    """Normalized MCP JSON-RPC 2.0 response."""

    request_id: int | str
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None

    def to_jsonrpc(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self.request_id}
        if self.error is not None:
            payload["error"] = self.error
        else:
            payload["result"] = self.result or {}
        return payload


class MockMCPServer:
    """In-process deterministic MCP tool server backed by a TraceCassette.

    Validates incoming ``tools/call`` arguments against declared JSON Schemas
    before replaying recorded tool outputs, catching silent schema drift on
    model upgrades before code reaches production.
    """

    def __init__(
        self,
        cassette: TraceCassette,
        tool_schemas: dict[str, dict[str, Any]],
        *,
        tool_descriptions: dict[str, str] | None = None,
    ) -> None:
        self.cassette = cassette
        self.tool_schemas = tool_schemas
        self.tool_descriptions = tool_descriptions or {}

    def handle_jsonrpc(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        """Handle a raw MCP JSON-RPC 2.0 payload (``tools/list`` or ``tools/call``)."""
        req = MCPToolRequest(
            method=str(raw_request.get("method", "")),
            params=dict(raw_request.get("params") or {}),
            request_id=raw_request.get("id", 1),
        )
        return self.handle(req).to_jsonrpc()

    def handle(self, req: MCPToolRequest) -> MCPToolResponse:
        if req.method == "tools/list":
            tools = [
                {
                    "name": name,
                    "description": self.tool_descriptions.get(name, f"Mock MCP tool: {name}"),
                    "inputSchema": schema,
                }
                for name, schema in self.tool_schemas.items()
            ]
            return MCPToolResponse(request_id=req.request_id, result={"tools": tools})

        if req.method == "tools/call":
            tool_name = req.params.get("name")
            arguments = req.params.get("arguments", {})
            if not isinstance(tool_name, str) or tool_name not in self.tool_schemas:
                return MCPToolResponse(
                    request_id=req.request_id,
                    error={"code": -32601, "message": f"Unknown MCP tool: {tool_name!r}"},
                )
            if not isinstance(arguments, dict):
                return MCPToolResponse(
                    request_id=req.request_id,
                    error={"code": -32602, "message": "MCP tool arguments must be a JSON object"},
                )

            violations = validate_json_schema(arguments, self.tool_schemas[tool_name])
            if violations:
                return MCPToolResponse(
                    request_id=req.request_id,
                    error={
                        "code": -32602,
                        "message": "Invalid tool arguments",
                        "data": [str(v) for v in violations],
                    },
                )

            try:
                output = self.cassette.invoke(tool_name, arguments)
            except Exception as exc:
                return MCPToolResponse(
                    request_id=req.request_id,
                    result={
                        "isError": True,
                        "content": [{"type": "text", "text": str(exc)}],
                    },
                )

            text = output if isinstance(output, str) else json.dumps(output, sort_keys=True)
            return MCPToolResponse(
                request_id=req.request_id,
                result={
                    "isError": False,
                    "content": [{"type": "text", "text": text}],
                },
            )

        return MCPToolResponse(
            request_id=req.request_id,
            error={"code": -32601, "message": f"Unsupported MCP method: {req.method!r}"},
        )

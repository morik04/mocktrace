"""MockTrace: Deterministic mock-tool replay and cost-downgrade benchmarking for AI agents."""

from .assertions import (
    AssertionFailure,
    assert_latency_budget,
    assert_no_retry_loops,
    assert_token_budget,
    assert_tool_sequence,
    assert_valid_tool_schema,
)
from .cassette import (
    CassetteMissError,
    FaultRule,
    ToolCallRecord,
    TraceCassette,
)
from .matrix import (
    MODEL_PRICING_PER_1M,
    ModelPricing,
    ModelTierSummary,
    TraceRunResult,
    compute_cost_usd,
    evaluate_downgrade_matrix,
    render_markdown_matrix,
)
from .mcp import MCPToolRequest, MCPToolResponse, MockMCPServer
from .schema import SchemaViolation, validate_json_schema

__all__ = [
    "AssertionFailure",
    "CassetteMissError",
    "FaultRule",
    "MCPToolRequest",
    "MCPToolResponse",
    "MODEL_PRICING_PER_1M",
    "MockMCPServer",
    "ModelPricing",
    "ModelTierSummary",
    "SchemaViolation",
    "ToolCallRecord",
    "TraceCassette",
    "TraceRunResult",
    "assert_latency_budget",
    "assert_no_retry_loops",
    "assert_token_budget",
    "assert_tool_sequence",
    "assert_valid_tool_schema",
    "compute_cost_usd",
    "evaluate_downgrade_matrix",
    "render_markdown_matrix",
    "validate_json_schema",
]

__version__ = "0.1.0"

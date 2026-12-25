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
from .runner import (
    GoldenCase,
    LiveModelResponse,
    default_semantic_grader,
    load_golden_cases,
    run_live_benchmark,
    save_benchmark_runs,
)
from .schema import SchemaViolation, validate_json_schema

__all__ = [
    "AssertionFailure",
    "CassetteMissError",
    "FaultRule",
    "GoldenCase",
    "LiveModelResponse",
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
    "default_semantic_grader",
    "evaluate_downgrade_matrix",
    "load_golden_cases",
    "render_markdown_matrix",
    "run_live_benchmark",
    "save_benchmark_runs",
    "validate_json_schema",
]

__version__ = "0.2.0"

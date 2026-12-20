# MockTrace

**Deterministic mock-tool & MCP record-and-replay harness + 3-model LLM cost-downgrade matrix for Pytest and GitHub Actions.**

[![CI](https://github.com/morik04/mocktrace/actions/workflows/ci.yml/badge.svg)](https://github.com/morik04/mocktrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Offer & Audit Breakdown:** [morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)

---

## Why MockTrace?

When AI agent teams ship prompt tweaks or swap models (e.g., Claude Sonnet -> Haiku, GPT-4o -> 4o-mini, Gemini Pro -> Flash), standard unit tests stay green while production breaks silently:

- **Malformed JSON tool arguments & schema drift** (wrong types, enum violations, hallucinated extra keys)
- **Silent retry loops** (agents repeatedly invoking the same tool on 429/503 or flaky tool responses)
- **Unchecked token & latency bloat** (paying frontier prices on routing/extraction sub-steps)
- **Flaky, expensive CI** (tests hitting live LLM/API endpoints on every PR)

MockTrace is a **zero-dependency Python + Docker** replay harness that runs your agent's tool/MCP regression suite **100% offline in GitHub Actions** (`network_mode: none`), alongside your existing stack (**Promptfoo, DeepEval, Langfuse, or plain Pytest**).

---

## What's Included

1. **`TraceCassette` (`mocktrace.cassette`)** — Records live tool calls into diffable JSON cassettes and replays them deterministically in CI. Supports strict argument fingerprinting (fail-fast on drift) and adversarial fault injection (`429`, `503`, timeouts).
2. **`MockMCPServer` (`mocktrace.mcp`)** — In-process **Model Context Protocol (MCP)** JSON-RPC 2.0 mock (`tools/list`, `tools/call`) that validates incoming tool parameters against JSON Schema before returning recorded tool output.
3. **Deterministic Pytest Assertions (`mocktrace.assertions`)** — `assert_valid_tool_schema`, `assert_no_retry_loops`, `assert_token_budget`, `assert_latency_budget`, `assert_tool_sequence`.
4. **3-Model Cost & Latency Downgrade Matrix (`mocktrace.matrix`)** — Compares pass rate, schema error rate, retry loops, p95 latency, and projected monthly API spend across frontier and mini/haiku/flash model tiers.

---

## 30-Second Quickstart

### Local (Python 3.10+)
```bash
git clone https://github.com/morik04/mocktrace.git
cd mocktrace
pip install -e ".[dev]"

# Run the deterministic offline Pytest suite
pytest -v

# Verify a trace cassette from the CLI
mocktrace replay examples/traces/support_mcp_agent.json --max-tokens 6000

# Generate a 3-model cost & latency downgrade matrix
mocktrace matrix examples/traces/model_downgrade_runs.json
```

### Offline Docker CI (`network_mode: none`)
```bash
docker compose run --rm ci
```

---

## Example: Deterministic MCP Replay in Pytest

```python
from pathlib import Path
from mocktrace import assert_no_retry_loops, assert_token_budget, assert_tool_sequence

def test_support_mcp_workflow(mocktrace_mcp):
    server = mocktrace_mcp(
        Path("examples/traces/support_mcp_agent.json"),
        tool_schemas=SUPPORT_TOOL_SCHEMAS,
    )

    resp = server.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "search_docs",
            "arguments": {"query": "webhook signature verification 401", "top_k": 3},
        },
    })

    assert resp["result"]["isError"] is False
    assert_no_retry_loops(server.cassette.history, max_consecutive_same_tool=2)
    assert_token_budget(server.cassette.history, max_total_tokens=6000)
```

---

## Sample CLI Output (`mocktrace matrix`)

*(Illustrative output from `examples/traces/model_downgrade_runs.json` — run `mocktrace matrix` on your own recorded traces to benchmark live model upgrades.)*

| Model | Pass Rate | Schema Errors | Retry Loops | p95 Latency | Est. Monthly Cost | Savings vs. Baseline | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4` | 100.0% | 0.0% | 0.0% | 2210 ms | $1,985/mo | — | **Baseline** |
| `claude-haiku-4.5` | 100.0% | 0.0% | 0.0% | 890 ms | $520/mo | +73.8% | **SAFE DOWNGRADE** |
| `gpt-4o-mini` | 60.0% | 40.0% | 20.0% | 1840 ms | $99/mo | +95.0% | **HOLD (Regression)** |

---

## Need This Wired Into Your Production Repo?

We run fixed-fee, async **LLM Cost-Reduction & Agent Regression Replay Audits** for Seed–Series A engineering teams:

- **50 deterministic + adversarial Pytest cases** wired into your GitHub Actions (on top of Promptfoo / DeepEval / Langfuse / plain Pytest — zero lock-in)
- **3-Model Cost & Latency Downgrade Matrix** targeting 35%–60% LLM API savings
- **Day-21 Green CI Guarantee** — see full scope & founding pilot terms at **[morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)**

---

## License

MIT — see [LICENSE](LICENSE).

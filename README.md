# MockTrace

**Two-layer agent QA & LLM cost-engineering toolkit: deterministic offline CI replay (`MockTrace`) + live golden-set cost/latency downgrade reporting (`mocktrace matrix`).**

[![CI](https://github.com/morik04/mocktrace/actions/workflows/ci.yml/badge.svg)](https://github.com/morik04/mocktrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Offer & Sprint Breakdown:** [morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)

---

## Two Clean Layers (No Magic, No Contradictions)

Senior engineers righteously distrust tools that blur offline mocking with live model evaluation. MockTrace splits agent QA into **two explicit layers**:

### Layer 1 — Offline CI (`MockTrace` Replay & Contract Guardrails)
Runs on **every PR in GitHub Actions with `network_mode: none` and `$0` LLM API spend**:
- **`TraceCassette` (`mocktrace.cassette`)**: Deterministic record-and-replay mock store with strict argument fingerprinting (fails fast on drift) and adversarial fault injection (`429`, `503`, tool timeouts).
- **`MockMCPServer` (`mocktrace.mcp`)**: In-process **Model Context Protocol (MCP)** JSON-RPC 2.0 server (`tools/list`, `tools/call`) validating incoming parameters against strict JSON Schemas before replaying recorded tool output.
- **Deterministic Pytest Assertions (`mocktrace.assertions`)**: `assert_valid_tool_schema`, `assert_no_retry_loops`, `assert_token_budget`, `assert_latency_budget`, `assert_tool_sequence`.

### Layer 2 — Live Golden-Set Benchmark (`mocktrace matrix`)
Runs **on demand or on model-migration branches** against live model endpoints (or your Promptfoo / DeepEval / Langfuse eval logs):
- Evaluates a real 50-case golden dataset across candidate model tiers, prompt-caching configs, and hybrid routing rules to measure real **pass rate, schema error rate, retry-loop rate, p95 latency, and monthly USD spend**.
- **Locks in the winner:** Once a cheaper model/routing configuration passes with zero regressions, you export its winning recorded traces into **Layer 1 MockTrace cassettes** so future PRs cannot silently regress it.

---

## 30-Second Quickstart

### Local (Python 3.10+)
```bash
git clone https://github.com/morik04/mocktrace.git
cd mocktrace
pip install -e ".[dev]"

# Layer 1: Deterministic offline Pytest & cassette replay ($0 API spend)
pytest -v
mocktrace replay examples/traces/support_mcp_agent.json --max-tokens 6000

# Layer 2: Aggregate recorded live benchmark runs into a 3-model downgrade matrix
mocktrace matrix examples/traces/model_downgrade_runs.json
```

### Layer 1 Offline Docker CI (`network_mode: none`)
```bash
docker compose run --rm ci
```

---

## Example: Deterministic MCP Replay in Pytest (Layer 1)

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

## Sample Layer 2 Output (`mocktrace matrix`)

*(Illustrative output computed from `examples/traces/model_downgrade_runs.json` at 1,000,000 traces/mo — feed your own live eval logs into `mocktrace matrix` to benchmark production model upgrades and routing rules.)*

| Model | Pass Rate | Schema Errors | Retry Loops | p95 Latency | Est. Monthly Cost | Savings vs. Baseline | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4` | 100.0% | 0.0% | 0.0% | 2210 ms | $19,845/mo | — | **Baseline** |
| `claude-haiku-4.5` | 100.0% | 0.0% | 0.0% | 890 ms | $5,198/mo | +73.8% | **SAFE DOWNGRADE** |
| `gpt-4o-mini` | 60.0% | 40.0% | 20.0% | 1840 ms | $992/mo | +95.0% | **HOLD (Regression)** |

---

## Done-for-You LLM Cost & Reliability Sprints

We aren't selling a `$29/mo` eval SaaS — free tools like Promptfoo, DeepEval, and Langfuse already own that layer. We run fixed-fee, 3-week **LLM Cost & Reliability Sprints** for AI-native B2B teams that cut production LLM spend **50%–80%** and wire a permanent regression safety net into GitHub Actions:

1. **Context & RAG Trimming** — strip bloated system prompts, verbose tool definitions, raw HTML/DOM dumps, and retrieval noise.
2. **Prompt Caching & Output Capping** — prefix-cache static instructions/schemas and enforce strict token ceilings.
3. **Hybrid Model Routing** — route 60%+ of extraction/triage/classification steps to Haiku / 4o-mini / Flash while preserving frontier models for hard reasoning.
4. **Batch API Offloading** — move non-real-time indexing, extraction, and async jobs onto 50%-off batch endpoints.
5. **The CI Safety Net** — wire 50 deterministic Layer 1 `MockTrace` + Pytest tests onto your existing stack (Promptfoo / DeepEval / Langfuse / plain Pytest) with zero vendor lock-in.

Full scope, pricing, and Day-21 Green CI Guarantee: **[morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)**

---

## License

MIT — see [LICENSE](LICENSE).

---

## Repository Layout

```text
mocktrace/
├── src/mocktrace/        # Zero-dependency core: cassette, mcp, schema, assertions, matrix, plugin, cli
├── tests/                # Deterministic offline Pytest suite (12 tests, $0 API spend)
├── examples/             # Runnable MCP demo agent + sample JSON trace fixtures
├── site/                 # Static offer site & favicon.svg (deployed via GitHub Pages)
├── .github/workflows/    # ci.yml (Python 3.10/3.12/3.13) & pages.yml (auto-deploy site/)
├── Dockerfile            # Offline Layer 1 CI image
└── docker-compose.yml    # Runs CI container with network_mode: none
```

# MockTrace

**Two-layer agent QA & LLM cost-engineering toolkit: non-brittle offline CI replay (`MockTrace`) + live semantic/schema golden-set benchmarking (`mocktrace benchmark` & `mocktrace matrix`).**

[![CI](https://github.com/morik04/mocktrace/actions/workflows/ci.yml/badge.svg)](https://github.com/morik04/mocktrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Offer & Sprint Breakdown:** [morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)

---

## Two Clean Layers (No Magic, No Contradictions)

Senior engineers righteously distrust tools that blur offline mocking with live model evaluation—or brittle SHA-256 VCR mocks that break every time someone tweaks a prompt. MockTrace splits agent QA into **two explicit layers**:

### Layer 1 — Offline CI (`MockTrace` Replay & Contract Guardrails)
Runs on **every PR in GitHub Actions with `network_mode: none` and `$0` LLM API spend**:
- **`TraceCassette` (`mocktrace.cassette`)**: Deterministic record-and-replay mock store. Defaults to **structural contract matching (`strict=False`)** so harmless prompt-wording edits stay green while structural drift fails; supports opt-in exact SHA-256 matching (`strict=True`) and adversarial fault injection (`429`, `503`, tool timeouts).
- **`MockMCPServer` (`mocktrace.mcp`)**: In-process **Model Context Protocol (MCP)** JSON-RPC 2.0 server (`tools/list`, `tools/call`) validating incoming parameters against strict JSON Schemas before replaying recorded tool output.
- **Deterministic Pytest Assertions (`mocktrace.assertions`)**: `assert_valid_tool_schema`, `assert_no_retry_loops`, `assert_token_budget`, `assert_latency_budget`, `assert_tool_sequence`.

### Layer 2 — Live Golden-Set Benchmark (`mocktrace benchmark` & `mocktrace matrix`)
Runs **on demand or on model-migration branches** against live Anthropic/OpenAI-compatible endpoints (or your Promptfoo / DeepEval / Langfuse eval logs):
- Evaluates 30–50 anonymized golden traces across candidate model tiers, modeling **prompt caching (`cached_input_per_1m`, `cache_write_per_1m`)** and **50%-off Batch APIs** at verified late-2026 rates.
- Grades both **semantic rubric quality (`semantic_score`)** and JSON Schema validity—blocking cheaper models that pass JSON schemas while silently hallucinating business logic.
- **Locks in the winner:** Once a cheaper model/routing configuration proves safe (equal semantic + schema pass rate), export its winning traces into **Layer 1 cassettes** so future PRs cannot regress it.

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

# Layer 2: Aggregate benchmark runs into a cost/semantic/latency downgrade matrix
mocktrace matrix examples/traces/model_downgrade_runs.json

# Layer 2 (Live): Run your own golden cases against live models (requires API key)
# mocktrace benchmark golden_cases.json --models claude-sonnet-4,claude-haiku-4.5 --output runs.json
```

### Layer 1 Offline Docker CI (`network_mode: none`)
```bash
docker compose run --rm ci
```

---

## Example: Non-Brittle MCP Replay in Pytest (Layer 1)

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

## Synthetic CLI Schema Demo (`mocktrace matrix`)

*(Synthetic 5-trace CLI demo fixture computed from `examples/traces/model_downgrade_runs.json` at 1,000,000 traces/mo, uncached list rates — **illustrative CLI output, not production ROI**. Run `mocktrace benchmark` on 30–50 real anonymized traces for production decisions.)*

| Model | Pass Rate | Semantic | Schema Errors | Retry Loops | p95 Latency | Est. Monthly Cost | Savings vs. Baseline | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-sonnet-4` | 100.0% | 96.0% | 0.0% | 0.0% | 2210 ms | $19,845/mo | — | **Baseline** |
| `claude-haiku-4.5` | 100.0% | 95.6% | 0.0% | 0.0% | 890 ms | $6,498/mo | +67.3% | **SAFE DOWNGRADE** |
| `gpt-4o-mini` | 60.0% | 64.0% | 40.0% | 20.0% | 1840 ms | $992/mo | +95.0% | **HOLD (Regression)** |

---

## Done-for-You LLM Cost & Reliability Sprints

We aren't selling another `$29/mo` eval SaaS or gateway — Promptfoo, DeepEval, Langfuse, `mcp-recorder`, and OpenRouter already own that layer. We deliver fixed-fee, 3-week **LLM Cost & Reliability Sprints** scoped to **one high-burn Python agent workflow** for hosted vertical AI SaaS teams:

1. **Trace-First Week 1 (Zero Prod Repo Access Needed):** Export 50–100 scrubbed traces for a token waterfall + live multi-model savings proof before touching production code.
2. **PR #1 — Offline CI Safety Net:** 20–25 deterministic + adversarial Layer 1 Pytest tests wired into GitHub Actions onto your existing stack (Promptfoo / DeepEval / Langfuse / `mcp-recorder` / plain Pytest).
3. **PR #2 — Top 1–2 Cost-Down Refactors:** Fix cache-busting dynamic prefixes, prune multi-turn DOM/RAG/tool-schema bloat, enforce output caps, and configure hybrid routing.
4. **Live Benchmark Report & Batch Spec:** Reproducible 30–50 trace semantic + schema parity report modeling prompt caching & 50%-off Batch APIs + 30-min recorded walkthrough.

Full scope, pricing, and Day-21 Dual Outcome + CI Guarantee: **[morik04.github.io/mocktrace](https://morik04.github.io/mocktrace/)**

---

## License

MIT — see [LICENSE](LICENSE).

---

## Repository Layout

```text
mocktrace/
├── src/mocktrace/        # Zero-dependency core: cassette, mcp, schema, assertions, matrix, runner, plugin, cli
├── tests/                # Deterministic offline Pytest suite ($0 API spend)
├── examples/             # Runnable MCP demo agent + synthetic JSON trace fixtures
├── site/                 # Static offer site & favicon.svg (deployed via GitHub Pages)
├── .github/workflows/    # ci.yml (Python 3.10/3.12/3.13) & pages.yml (auto-deploy site/)
├── Dockerfile            # Offline Layer 1 CI image
└── docker-compose.yml    # Runs CI container with network_mode: none
```

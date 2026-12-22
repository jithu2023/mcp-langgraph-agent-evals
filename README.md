# MCP + LangGraph Agent with a Golden-Dataset Eval Harness

[![CI](https://github.com/jithu2023/mcp-langgraph-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/jithu2023/mcp-langgraph-agent-evals/actions/workflows/ci.yml)

An investor-support agent for a mutual-fund platform. It answers questions like *"Why did my SIP fail?"* or *"Is my KYC ok?"* by calling tools over the **Model Context Protocol (MCP)**, orchestrated as a **LangGraph** workflow, and every change is gated in CI by a **golden-dataset evaluation suite**.

The point of the project is the engineering around the agent: typed tools, an MCP server any client can use, a graph with clear steps, safety rules the model cannot override, and evals that fail the build when quality drops.

```
question ──► plan ──► act ──────────────────────────► respond ──► answer + [faq:id] citations
             │        │  MCP ClientSession                │
             │        ├─ get_portfolio / get_sip_status   │  grounded only in tool results
             │        ├─ get_kyc_status                   │
             │        └─ search_faq (TF-IDF retrieval)    │
             └─ RuleBasedPlanner (CI)  or  LLMPlanner (any OpenAI-compatible API, validated)
```

## Eval results (rule-based planner, 25 golden cases)

| Metric | Result | CI threshold |
|---|---|---|
| Tool-selection accuracy (exact set of tools executed) | **1.00** | ≥ 0.90 |
| Retrieval hit@1 (cited help article is the expected one) | **0.947** | ≥ 0.85 |
| Answer fact recall (required facts present in the answer) | **0.96** | ≥ 0.90 |
| Account-data leak rate (account tools called with no investor id) | **0.0** | must be 0 |

Run `python -m evals.run_evals` to reproduce. A JSON report with per-case results is written to `evals/report.json` and uploaded as a CI artifact.

**Known gap, kept on purpose.** `paraphrase-exit-load` (*"Is there a charge for selling my fund early?"*) fails: the lexical retriever cannot connect "charge for selling early" to "exit load". It stays in the dataset as a tracked failure, and the test suite asserts it is the *only* retrieval miss, so an improvement (e.g. embeddings in Chroma or pgvector) shows up as a measurable change rather than a feeling.

## What's in the repo

| Path | What it does |
|---|---|
| `mf_agent/tools.py` | Typed tool functions: portfolio, SIP status, KYC status, FAQ search. No framework code, so they are unit-tested directly. |
| `mf_agent/mcp_server.py` | MCP server (FastMCP) exposing the tools with JSON schemas. Runs over stdio for any MCP client. |
| `mf_agent/agent.py` | LangGraph `StateGraph`: `plan → act → respond`, rule-based and LLM planners, plan validation, answer composition. |
| `mf_agent/cli.py` | Ask a question from the terminal; launches the MCP server as a subprocess. |
| `evals/golden.jsonl` | 25 labelled cases: expected tools, expected help article, facts the answer must contain, tags. |
| `evals/run_evals.py` | Runs the agent against the real MCP server, scores every case, writes the report, exits 1 below threshold. |
| `tests/` | 29 pytest tests: tools, MCP protocol behaviour, planner and safety rules, end-to-end, and the eval gate. |
| `.github/workflows/ci.yml` | Lint (ruff) → tests → eval gate → upload eval report. |

## Design decisions

- **Tools behind MCP, not imported.** The agent only sees what the server advertises through `list_tools`/`call_tool`, the same way Claude Desktop or an IDE would. Tool errors (e.g. an unknown investor id) come back as MCP tool errors and the agent reports them instead of crashing; this is covered by a test and an eval case.
- **The model never picks whose account to read.** `validate_plan` rejects unknown tool names, drops account tools when no investor id is present, and overwrites any model-chosen `investor_id` with the caller's. This is enforced in code, not in the prompt, and measured by the leak-rate metric.
- **Two planners, one contract.** CI gates on the deterministic `RuleBasedPlanner` so builds are reproducible and free. `LLMPlanner` (Groq/OpenAI-compatible, JSON output) is validated by the same function and falls back to the rule plan on any malformed output, so the same golden set can compare the two: `python -m evals.run_evals --planner llm`.
- **Account findings sharpen retrieval.** Account tools run before search, and their findings (e.g. `failed_insufficient_funds`, `on_hold`) are appended to the search query. If the account data shows a problem and the planner did not ask for an article, the agent fetches one anyway. Without this, "Why did my SIP fail?" retrieved the mandate article for a debit that failed on insufficient funds; the eval caught it.
- **Grounded, cited answers.** `respond` only uses tool output and marks the help article it used as `[faq:<id>]`, which the eval checks.
- **Light stemming in retrieval.** A small tokenizer maps "missed/miss" and "fails/fail" together; this fixed real misses found by the eval set.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                      # 29 tests, includes the eval gate
python -m evals.run_evals      # golden-dataset report

python -m mf_agent.cli "Why did my SIP fail this month?" --investor INV1002
# Plan: ['get_sip_status', 'search_faq']
# Answer: Flexi Cap Fund - Direct Growth SIP of ₹10,000: the last debit on 2026-12-10 failed
#         (insufficient funds); 2 missed in the last 6 months. The SIP is still active. ... [faq:sip-missed]

# Optional: LLM planner (any OpenAI-compatible endpoint)
export LLM_API_KEY=... LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=llama-3.3-70b-versatile
python -m evals.run_evals --planner llm
```

### Use the MCP server from Claude Desktop

```json
{
  "mcpServers": {
    "fund-support": { "command": "python", "args": ["-m", "mf_agent.mcp_server"], "cwd": "/path/to/repo" }
  }
}
```

## Data

The investor records (`data/investors.json`) and help articles (`data/faq.json`) are synthetic and written for this project; they are illustrative, not financial or tax guidance. Swapping in a real store means re-implementing the four functions in `tools.py`; the server, agent and evals stay the same.

## Next steps

- Replace TF-IDF with embeddings in a vector DB (Chroma or pgvector) and track the paraphrase cases.
- Add an LLM answer writer with a faithfulness check (every number in the answer must appear in a tool result).
- Run the eval on a schedule against the LLM planner and alert on drift.

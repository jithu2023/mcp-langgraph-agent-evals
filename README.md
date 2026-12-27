# MCP + LangGraph Agent with a Golden-Dataset Eval Harness

[![CI](https://github.com/jithu2023/mcp-langgraph-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/jithu2023/mcp-langgraph-agent-evals/actions/workflows/ci.yml)

An investor-support agent for a mutual-fund platform. It answers questions like *"Why did my SIP fail?"* or *"Is my KYC ok?"* by calling tools over the **Model Context Protocol (MCP)**, orchestrated as a **LangGraph** workflow, and every change is gated in CI by a **golden-dataset evaluation suite**. Help-article search is a **hybrid of keyword and embedding retrieval**, and it can decline to answer when nothing fits.

The point of the project is the engineering around the agent: typed tools, an MCP server any client can use, a graph with clear steps, safety rules the model cannot override, and evals that fail the build when quality drops.

```
question ──► plan ──► act ──────────────────────────► respond ──► answer + [faq:id] citations
             │        │  MCP ClientSession                │
             │        ├─ get_portfolio / get_sip_status   │  grounded only in tool results
             │        ├─ get_kyc_status                   │
             │        └─ search_faq (TF-IDF + embeddings) │
             └─ RuleBasedPlanner (CI)  or  LLMPlanner (any OpenAI-compatible API, validated)
```

## Eval results

The golden set has **51 cases**: the original 25, plus 20 questions reworded away from the help-article wording (*"Can I take a break from my monthly investment?"*) and 6 out-of-scope questions the agent should decline (*"Which stock should I buy today?"*). Numbers below are from CI on that set, rule-based planner.

| Metric | Keyword only (v1) | Hybrid (v2) | CI bar |
|---|---|---|---|
| Retrieval hit@1, all answerable questions | 0.667 | **0.795** | ≥ 0.75 |
| Retrieval hit@1, reworded questions only | 0.409 | **0.636** | reported |
| Declines out-of-scope questions | 0.333 | **0.833** | ≥ 0.80 |
| Answer fact recall | 0.667 | **0.824** | ≥ 0.80 |
| Tool-selection accuracy | 1.00 | **1.00** | ≥ 0.95 |
| Account findings reach the FAQ search (trace check) | 1.00 | **1.00** | must be 1 |
| Account-data leak rate | 0.0 | **0.0** | must be 0 |

On the original 25 cases, keyword retrieval alone still scores hit@1 0.947, which is why the gap only showed up once the eval set included rewording.

**How the hybrid settings were chosen.** `evals/dev.jsonl` is a separate set of 17 questions (12 reworded, 5 out of scope) that shares no questions with the golden set. `python -m evals.tune` tries three ways of merging the two scores, five weights and a grid of thresholds on the dev set only, and the best setting (score fusion, 0.8 weight on embeddings, decline below 0.64 embedding and 0.15 keyword similarity) was then run once on the golden set. Dev scores were hit@1 0.917 and 100% declines; the golden set gives 0.636 and 83%. That gap is the honest result of tuning on 17 questions, and the reason the two sets are kept apart.

**Still failing (9 of 51).** `paraphrase-exit-load` (*"Is there a charge for selling my fund early?"*) still misses: "charge" matches the SIP article's "mandate-return fee" sentence. Three of the four pause/cancel rewordings miss because those two articles are near neighbours, and *"What will the Nifty 50 be next month?"* is answered instead of declined. CI prints the keyword and embedding scores for every case, so these stay visible.

## What's in the repo

| Path | What it does |
|---|---|
| `mf_agent/tools.py` | Typed tool functions: portfolio, SIP status, KYC status, FAQ search. No framework code, so they are unit-tested directly. |
| `mf_agent/retrieval.py` | Keyword (TF-IDF), dense (bge-small via fastembed) and hybrid retrieval, with thresholds for declining. |
| `mf_agent/mcp_server.py` | MCP server (`MCPServer`, MCP Python SDK v2) exposing the tools with JSON schemas. Runs over stdio for any MCP client. Bad input comes back as a `ToolError` the model can read and correct. |
| `mf_agent/agent.py` | LangGraph `StateGraph`: `plan → act → respond`, rule-based and LLM planners, plan validation, answer composition. |
| `mf_agent/cli.py` | Ask a question from the terminal; launches the MCP server as a subprocess. |
| `evals/golden.jsonl` | 51 labelled test cases: expected tools, expected help article (or "should decline"), facts the answer must contain, tags. |
| `evals/dev.jsonl` | 17 separate questions used only for tuning retrieval settings. |
| `evals/tune.py` | Grid search over fusion method, weight and thresholds on the dev set. |
| `evals/run_evals.py` | Runs the agent against the real MCP server, scores every case, writes the report, exits 1 below threshold. |
| `tests/` | 41 pytest tests: tools, retrieval (with a fake embedder, no download), MCP behaviour, planner and safety rules, end to end. |
| `.github/workflows/ci.yml` | Lint → tests → tune on dev → keyword baseline → hybrid eval gate, with results in the job summary. |

## Design decisions

- **Tools behind MCP, not imported.** The agent only sees what the server advertises through `list_tools`/`call_tool`, the same way Claude Desktop or an IDE would. Tool errors (e.g. an unknown investor id) come back as MCP tool errors and the agent reports them instead of crashing; this is covered by a test and an eval case.
- **The model never picks whose account to read.** `validate_plan` rejects unknown tool names, drops account tools when no investor id is present, and overwrites any model-chosen `investor_id` with the caller's. This is enforced in code, not in the prompt, and measured by the leak-rate metric.
- **Two planners, one contract.** CI gates on the deterministic `RuleBasedPlanner` so builds are reproducible and free. `LLMPlanner` (Groq/OpenAI-compatible, JSON output) is validated by the same function and falls back to the rule plan on any malformed output, so the same golden set can compare the two: `python -m evals.run_evals --planner llm`.
- **Account findings sharpen retrieval.** Account tools run before search, and their findings (e.g. `failed_insufficient_funds`, `on_hold`) are appended to the search query. If the account data shows a problem and the planner did not ask for an article, the agent fetches one anyway. Without this, "Why did my SIP fail?" retrieved the mandate article for a debit that failed on insufficient funds; the eval caught it.
- **A SIP can fail even when the money is there.** A bank mandate (NACH or UPI AutoPay) has an approved limit, and a ₹2,000 SIP on a ₹1,000 mandate is refused however much is in the account. The SIP tool returns each mandate's limit, and the agent checks the amount against it before falling back to the debit status, so it tells the investor to register a higher mandate instead of to add funds. A colleague who works on SIP processing pointed out this case; it is covered by unit tests and an end-to-end test over MCP.
- **Score fusion, not rank fusion.** Merging by rank alone (reciprocal rank fusion) let one shared keyword outvote a much more confident embedding match, so the default combines raw scores: 0.8 × embedding cosine + 0.2 × keyword cosine. A unit test pins this behaviour.
- **Declining is a feature.** If neither the embedding nor the keyword score clears its threshold, `search_faq` returns nothing and the agent says it couldn't find anything, instead of citing the least bad article.
- **Trace check.** The agent records every tool call with its arguments. `context_use_rate` checks that whatever the account tools reported (a failed debit reason, a KYC hold) actually reached the FAQ search arguments, turning the v1 SIP fix into a regression test.
- **Grounded, cited answers.** `respond` only uses tool output and marks the help article it used as `[faq:<id>]`, which the eval checks.
- **Light stemming in retrieval.** A small tokenizer maps "missed/miss" and "fails/fail" together; this fixed real misses found by the eval set.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dense]"   # dense = fastembed, downloads a small embedding model on first use

pytest -q                                            # 41 tests, no model download needed
python -m evals.run_evals --retrieval keyword        # v1 baseline
python -m evals.run_evals --retrieval hybrid --scores
python -m evals.tune                                 # re-tune on the dev set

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

## Changelog

- **0.3.1** SIPs now carry their mandate limit. A debit that fails because the SIP amount is above the mandate limit is explained as a mandate problem (register a higher mandate), not as insufficient funds, and the help-article search is pointed at the mandate article. Three new tests; the 51-case eval set and its scores are unchanged.
- **0.3.0** Moved to MCP Python SDK v2: `FastMCP` → `MCPServer`, tests and evals use `mcp.client.Client` instead of the removed in-memory session helper, and result fields are snake_case (`is_error`, `structured_content`). v2 hides the text of unexpected tool exceptions, so the server now re-raises bad input as MCP's `ToolError`; otherwise the agent would only see "Error executing tool" and couldn't explain what went wrong. Keyword-retrieval eval scores are identical before and after the upgrade.

## Next steps

- Rerank the top few articles with a cross-encoder to separate near neighbours like pause vs cancel.
- Grow the dev set with real support questions; 17 questions is too few to tune on reliably.
- Add an LLM answer writer with a faithfulness check (every number in the answer must appear in a tool result).
- Run the eval on a schedule against the LLM planner and alert on drift.

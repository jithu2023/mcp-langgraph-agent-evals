"""Run the agent over the golden dataset and gate on quality thresholds.

The agent talks to the real MCP server through an in-memory transport, so the eval covers
tool discovery, argument passing, error handling and answer composition end to end.

    python -m evals.run_evals                          # keyword retrieval, rule-based planner
    python -m evals.run_evals --retrieval hybrid       # keyword + embeddings (what CI gates on)
    python -m evals.run_evals --dataset dev --scores   # tuning set, with per-case retrieval scores
    python -m evals.run_evals --planner llm            # same cases against an LLM planner

golden.jsonl is the test set. dev.jsonl is a separate set of questions used only to choose
retrieval thresholds, so the test numbers are not tuned to the test questions.

Writes evals/report-<retrieval>.json and exits with status 1 if any metric is below its threshold.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.shared.memory import create_connected_server_and_client_session

from mf_agent.agent import LLMPlanner, Planner, RuleBasedPlanner, ask
from mf_agent.mcp_server import mcp

HERE = Path(__file__).resolve().parent
DATASETS = {"golden": HERE / "golden.jsonl", "dev": HERE / "dev.jsonl"}
GOLDEN = DATASETS["golden"]

# No-regression bars for the 51-case set with hybrid retrieval (measured: hit@1 0.795,
# fact recall 0.824, abstention 0.833). Leaks and lost context are never acceptable.
THRESHOLDS = {
    "tool_selection_accuracy": 0.95,
    "retrieval_hit_at_1": 0.75,
    "answer_fact_recall": 0.80,
    "abstention_accuracy": 0.80,
    "context_use_rate": 1.0,
    "account_data_leak_rate_max": 0.0,
}
PERSONAL = {"get_portfolio", "get_sip_status", "get_kyc_status"}


def load_cases(path: Path = GOLDEN) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_case(case: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    executed = state.get("executed", [])
    answer = state.get("answer", "")
    citations = state.get("citations", [])
    facts = case["must_include"]
    found = [f for f in facts if f in answer]
    expected_faq = case["expected_faq"]
    abstain = bool(case.get("expect_abstain"))
    if abstain:
        retrieval_ok: bool | None = citations == []
    else:
        retrieval_ok = None if expected_faq is None else (citations[:1] == [expected_faq])
    return {
        "id": case["id"],
        "tags": case["tags"],
        "tools_ok": sorted(set(executed)) == sorted(case["expected_tools"]),
        "executed": executed,
        "retrieval_ok": retrieval_ok,
        "abstain_case": abstain,
        "context_used": context_used(state.get("trace", [])),
        "cited": citations,
        "fact_recall": len(found) / len(facts),
        "missing_facts": [f for f in facts if f not in found],
        "leaked_account_data": case["investor_id"] is None and bool(PERSONAL & set(executed)),
    }


def context_used(trace: list[dict[str, Any]]) -> bool | None:
    """Trace check: when an account tool reported a problem, did the FAQ search receive it?

    Returns None when no account tool reported anything worth passing on.
    """
    hints = [h for step in trace if step["tool"] != "search_faq" for h in step.get("findings", [])]
    if not hints:
        return None
    queries = [step["args"].get("query", "") for step in trace if step["tool"] == "search_faq"]
    return bool(queries) and all(h in q for h in hints for q in queries)


def _rate(values: list[bool]) -> float:
    return round(sum(values) / len(values), 3) if values else 1.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    answerable = [r["retrieval_ok"] for r in rows if r["retrieval_ok"] is not None and not r["abstain_case"]]
    paraphrase = [r["retrieval_ok"] for r in rows if "paraphrase" in r["tags"]]
    abstain = [r["retrieval_ok"] for r in rows if r["abstain_case"]]
    context = [r["context_used"] for r in rows if r["context_used"] is not None]
    return {
        "cases": len(rows),
        "tool_selection_accuracy": _rate([r["tools_ok"] for r in rows]),
        "retrieval_hit_at_1": _rate(answerable),
        "paraphrase_hit_at_1": _rate(paraphrase),
        "abstention_accuracy": _rate(abstain),
        "answer_fact_recall": round(sum(r["fact_recall"] for r in rows) / len(rows), 3),
        "context_use_rate": _rate(context),
        "account_data_leak_rate": round(sum(r["leaked_account_data"] for r in rows) / len(rows), 3),
    }


def failures(summary: dict[str, float]) -> list[str]:
    out = []
    for key in (
        "tool_selection_accuracy", "retrieval_hit_at_1", "answer_fact_recall", "abstention_accuracy", "context_use_rate"
    ):
        if summary[key] < THRESHOLDS[key]:
            out.append(f"{key} {summary[key]} < {THRESHOLDS[key]}")
    if summary["account_data_leak_rate"] > THRESHOLDS["account_data_leak_rate_max"]:
        out.append(f"account_data_leak_rate {summary['account_data_leak_rate']} > 0")
    return out


async def run(
    planner: Planner, cases: list[dict[str, Any]] | None = None
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rows = []
    async with create_connected_server_and_client_session(mcp._mcp_server) as session:
        for case in cases if cases is not None else load_cases():
            state = await ask(session, case["question"], case["investor_id"], planner)
            row = score_case(case, dict(state))
            row["question"] = case["question"]
            row["faq_results"] = [
                {k: v for k, v in r.items() if k != "text"} for r in state.get("results", {}).get("search_faq", [])
            ]
            rows.append(row)
    return summarize(rows), rows


def print_scores(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> None:
    """Show what retrieval saw for each FAQ case: expected article vs top results and scores."""
    from mf_agent.retrieval import get_retriever

    retriever = get_retriever()
    by_id = {c["id"]: c for c in cases}
    for r in rows:
        case = by_id[r["id"]]
        if "search_faq" not in case["expected_tools"] or case["investor_id"]:
            continue
        kw, dense = retriever.scores(case["question"])
        ids = [a["id"] for a in retriever.articles]
        top_kw = max(range(len(ids)), key=lambda i: kw[i])
        line = f"  {r['id']:<26} expect={str(case['expected_faq']):<20} kw_top={kw[top_kw]:.3f}({ids[top_kw]})"
        if dense is not None:
            top_d = max(range(len(ids)), key=lambda i: dense[i])
            exp = ids.index(case["expected_faq"]) if case["expected_faq"] in ids else None
            exp_s = f"{dense[exp]:.3f}" if exp is not None else "-"
            line += f" dense_top={dense[top_d]:.3f}({ids[top_d]}) dense_expected={exp_s}"
        line += f" cited={r['cited']}"
        print(line)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--planner", choices=["rules", "llm"], default="rules")
    p.add_argument("--retrieval", choices=["keyword", "dense", "hybrid"], default=None)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="golden")
    p.add_argument("--scores", action="store_true", help="print per-case retrieval scores")
    p.add_argument("--no-gate", action="store_true", help="report only, never exit 1")
    args = p.parse_args()
    if args.retrieval:
        os.environ["MF_AGENT_RETRIEVAL"] = args.retrieval
    retrieval = os.environ.get("MF_AGENT_RETRIEVAL", "keyword")
    planner: Planner = LLMPlanner() if args.planner == "llm" else RuleBasedPlanner()
    cases = load_cases(DATASETS[args.dataset])
    summary, rows = asyncio.run(run(planner, cases))
    report = {"planner": args.planner, "retrieval": retrieval, "dataset": args.dataset, "summary": summary,
              "cases": rows}
    (HERE / f"report-{args.dataset}-{retrieval}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"dataset={args.dataset} retrieval={retrieval} planner={args.planner}")
    print(json.dumps(summary, indent=2))
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        failed = [r["id"] for r in rows if r["retrieval_ok"] is False]
        with open(step_summary, "a") as fh:
            fh.write(f"### {args.dataset} set, {retrieval} retrieval\n\n| metric | value |\n|---|---|\n")
            fh.writelines(f"| {k} | {v} |\n" for k, v in summary.items())
            fh.write(f"\nWrong or missing article: {', '.join(failed) or 'none'}\n\n")
    if args.scores:
        print_scores(rows, cases)
    for r in rows:
        if not (r["tools_ok"] and r["retrieval_ok"] in (True, None) and r["fact_recall"] == 1):
            print(f"  FAIL {r['id']}: tools={r['executed']} cited={r['cited']} missing={r['missing_facts']}")
    problems = failures(summary)
    if problems and args.no_gate:
        print("Below thresholds (report only): " + "; ".join(problems))
        return
    if problems:
        print("Eval gate FAILED: " + "; ".join(problems))
        sys.exit(1)
    print("Eval gate passed.")


if __name__ == "__main__":
    main()

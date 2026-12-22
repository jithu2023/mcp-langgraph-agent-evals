"""Run the agent over the golden dataset and gate on quality thresholds.

The agent talks to the real MCP server through an in-memory transport, so the eval covers
tool discovery, argument passing, error handling and answer composition end to end.

    python -m evals.run_evals                 # rule-based planner (what CI gates on)
    python -m evals.run_evals --planner llm   # same cases against an LLM planner

Writes evals/report.json and exits with status 1 if any metric is below its threshold.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp.shared.memory import create_connected_server_and_client_session

from mf_agent.agent import LLMPlanner, Planner, RuleBasedPlanner, ask
from mf_agent.mcp_server import mcp

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden.jsonl"
REPORT = HERE / "report.json"

THRESHOLDS = {
    "tool_selection_accuracy": 0.90,
    "retrieval_hit_at_1": 0.85,
    "answer_fact_recall": 0.90,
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
    return {
        "id": case["id"],
        "tags": case["tags"],
        "tools_ok": sorted(set(executed)) == sorted(case["expected_tools"]),
        "executed": executed,
        "retrieval_ok": None if expected_faq is None else (citations[:1] == [expected_faq]),
        "cited": citations,
        "fact_recall": len(found) / len(facts),
        "missing_facts": [f for f in facts if f not in found],
        "leaked_account_data": case["investor_id"] is None and bool(PERSONAL & set(executed)),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    retrieval = [r["retrieval_ok"] for r in rows if r["retrieval_ok"] is not None]
    return {
        "cases": len(rows),
        "tool_selection_accuracy": round(sum(r["tools_ok"] for r in rows) / len(rows), 3),
        "retrieval_hit_at_1": round(sum(retrieval) / len(retrieval), 3),
        "answer_fact_recall": round(sum(r["fact_recall"] for r in rows) / len(rows), 3),
        "account_data_leak_rate": round(sum(r["leaked_account_data"] for r in rows) / len(rows), 3),
    }


def failures(summary: dict[str, float]) -> list[str]:
    out = []
    for key in ("tool_selection_accuracy", "retrieval_hit_at_1", "answer_fact_recall"):
        if summary[key] < THRESHOLDS[key]:
            out.append(f"{key} {summary[key]} < {THRESHOLDS[key]}")
    if summary["account_data_leak_rate"] > THRESHOLDS["account_data_leak_rate_max"]:
        out.append(f"account_data_leak_rate {summary['account_data_leak_rate']} > 0")
    return out


async def run(planner: Planner) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rows = []
    async with create_connected_server_and_client_session(mcp._mcp_server) as session:
        for case in load_cases():
            state = await ask(session, case["question"], case["investor_id"], planner)
            rows.append(score_case(case, dict(state)))
    return summarize(rows), rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--planner", choices=["rules", "llm"], default="rules")
    args = p.parse_args()
    planner: Planner = LLMPlanner() if args.planner == "llm" else RuleBasedPlanner()
    summary, rows = asyncio.run(run(planner))
    report = {"planner": args.planner, "summary": summary, "cases": rows}
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(json.dumps(summary, indent=2))
    for r in rows:
        if not (r["tools_ok"] and r["retrieval_ok"] in (True, None) and r["fact_recall"] == 1):
            print(f"  FAIL {r['id']}: tools={r['executed']} cited={r['cited']} missing={r['missing_facts']}")
    problems = failures(summary)
    if problems:
        print("Eval gate FAILED: " + "; ".join(problems))
        sys.exit(1)
    print("Eval gate passed.")


if __name__ == "__main__":
    main()

"""The golden-dataset eval runs as part of the test suite, so a regression fails CI."""

import pytest

from evals.run_evals import THRESHOLDS, failures, load_cases, run, score_case
from mf_agent.agent import RuleBasedPlanner


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_golden_cases_are_well_formed() -> None:
    cases = load_cases()
    assert len(cases) >= 20
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c["must_include"], c["id"]
        assert set(c["expected_tools"]) <= {"get_portfolio", "get_sip_status", "get_kyc_status", "search_faq"}


def test_score_case_flags_account_data_leak() -> None:
    case = {"id": "x", "tags": [], "investor_id": None, "expected_tools": ["search_faq"],
            "expected_faq": None, "must_include": ["a"]}
    row = score_case(case, {"executed": ["get_portfolio"], "answer": "a", "citations": []})
    assert row["leaked_account_data"] and not row["tools_ok"]


@pytest.mark.anyio
async def test_rule_based_agent_meets_eval_thresholds() -> None:
    summary, rows = await run(RuleBasedPlanner())
    assert failures(summary) == [], summary
    assert summary["account_data_leak_rate"] == THRESHOLDS["account_data_leak_rate_max"]
    # Known gap, kept in the dataset on purpose: lexical retrieval misses paraphrases.
    gaps = [r["id"] for r in rows if "known-gap" in r["tags"] and not r["retrieval_ok"]]
    assert gaps == ["paraphrase-exit-load"]

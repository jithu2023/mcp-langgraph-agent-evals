"""The golden-dataset eval runs as part of the test suite, so a regression fails CI."""

import pytest

from evals.run_evals import DATASETS, THRESHOLDS, context_used, failures, load_cases, run, score_case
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


def test_dev_and_golden_sets_do_not_share_questions() -> None:
    golden = {c["question"].lower() for c in load_cases(DATASETS["golden"])}
    dev = {c["question"].lower() for c in load_cases(DATASETS["dev"])}
    assert dev and not golden & dev


def test_abstain_case_passes_only_with_no_citation() -> None:
    case = {"id": "x", "tags": ["unanswerable"], "investor_id": None, "expected_tools": ["search_faq"],
            "expected_faq": None, "expect_abstain": True, "must_include": ["couldn't find"]}
    assert score_case(case, {"executed": ["search_faq"], "answer": "I couldn't find", "citations": []})["retrieval_ok"]
    assert not score_case(case, {"executed": ["search_faq"], "answer": "x", "citations": ["statement"]})[
        "retrieval_ok"
    ]


def test_context_used_checks_that_findings_reach_the_search() -> None:
    sip = {"tool": "get_sip_status", "args": {}, "findings": ["insufficient funds"]}
    good = [sip, {"tool": "search_faq", "args": {"query": "Why did my SIP fail? insufficient funds"}}]
    bad = [sip, {"tool": "search_faq", "args": {"query": "Why did my SIP fail?"}}]
    assert context_used(good) is True
    assert context_used(bad) is False
    assert context_used([{"tool": "search_faq", "args": {"query": "q"}, "findings": []}]) is None


@pytest.mark.anyio
async def test_keyword_baseline_meets_thresholds_on_core_cases() -> None:
    # Reworded and out-of-scope questions are what hybrid retrieval is for; CI gates those
    # with --retrieval hybrid. Keyword retrieval must still pass everything else.
    core = [c for c in load_cases() if not {"paraphrase", "unanswerable"} & set(c["tags"])]
    summary, _ = await run(RuleBasedPlanner(), core)
    assert failures(summary) == [], summary
    assert summary["account_data_leak_rate"] == THRESHOLDS["account_data_leak_rate_max"]
    assert summary["context_use_rate"] == 1.0

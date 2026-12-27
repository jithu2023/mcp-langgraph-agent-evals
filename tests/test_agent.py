from typing import Any

import pytest
from mcp.client import Client

from mf_agent.agent import RuleBasedPlanner, ask, compose_answer, retrieval_hints, validate_plan
from mf_agent.mcp_server import mcp

planner = RuleBasedPlanner()


def names(question: str, investor_id: str | None) -> list[str]:
    return [c["name"] for c in planner.plan(question, investor_id)]


def test_account_question_uses_account_tool() -> None:
    assert names("Why did my SIP fail?", "INV1002") == ["get_sip_status", "search_faq"]


def test_no_investor_id_never_touches_account_tools() -> None:
    assert names("Why did my SIP fail?", None) == ["search_faq"]


def test_general_question_goes_to_faq_only() -> None:
    assert names("What is an exit load?", "INV1001") == ["search_faq"]


def test_multi_intent_calls_several_tools() -> None:
    assert names("What is my portfolio worth and is my KYC fine?", "INV1003") == [
        "get_portfolio", "get_kyc_status", "search_faq"
    ]


def test_validate_plan_rejects_unknown_tools() -> None:
    with pytest.raises(ValueError, match="unknown tool"):
        validate_plan([{"name": "delete_account", "args": {}}], "INV1001")


def test_validate_plan_overrides_model_chosen_investor_id() -> None:
    plan = validate_plan([{"name": "get_portfolio", "args": {"investor_id": "INV1005"}}], "INV1001")
    assert plan == [{"name": "get_portfolio", "args": {"investor_id": "INV1001"}}]


def test_validate_plan_drops_account_tools_without_investor() -> None:
    raw: list[Any] = [{"name": "get_portfolio", "args": {}}, {"name": "search_faq", "args": {"query": "x"}}]
    assert [c["name"] for c in validate_plan(raw, None)] == ["search_faq"]


def test_retrieval_hints_from_account_findings() -> None:
    results = {
        "get_sip_status": {"sips": [{"status": "active", "last_debit_status": "failed_insufficient_funds"}]},
        "get_kyc_status": {"kyc_status": "on_hold"},
    }
    assert retrieval_hints(results) == "insufficient funds on hold"


def test_sip_above_mandate_limit_is_not_reported_as_low_balance() -> None:
    # A Rs 2,000 SIP on a Rs 1,000 mandate fails at the bank whatever the balance is.
    sip = {
        "fund": "Mid Cap Fund", "amount": 2000, "status": "active", "missed_last_6m": 1,
        "last_debit": "2026-12-20", "last_debit_status": "failed_mandate_limit", "mandate_limit": 1000,
    }
    results = {"get_sip_status": {"sips": [sip]}}
    assert retrieval_hints(results) == "mandate limit lower than SIP amount"
    answer, _ = compose_answer(results, [])
    assert "higher than your mandate limit (₹1,000)" in answer
    assert "at least ₹2,000" in answer
    assert "insufficient" not in answer


def test_mandate_limit_is_checked_from_the_amounts_too() -> None:
    # Even if the debit status only says it failed, an amount above the limit points at the mandate.
    sip = {
        "fund": "Mid Cap Fund", "amount": 2000, "status": "active", "missed_last_6m": 1,
        "last_debit": "2026-12-20", "last_debit_status": "failed_other", "mandate_limit": 1000,
    }
    assert retrieval_hints({"get_sip_status": {"sips": [sip]}}) == "mandate limit lower than SIP amount"


def test_compose_answer_cites_faq_and_reports_errors() -> None:
    answer, cites = compose_answer(
        {"search_faq": [{"id": "exit-load", "title": "t", "text": "An exit load is a fee.", "score": 0.4}]},
        ["get_portfolio: Unknown investor_id"],
    )
    assert answer.startswith("An exit load is a fee. [faq:exit-load]")
    assert "could not be fetched" in answer
    assert cites == ["exit-load"]


@pytest.mark.anyio
async def test_end_to_end_over_mcp() -> None:
    async with Client(mcp) as session:
        state = await ask(session, "Is my KYC ok?", "INV1003")
    # planner chose only the KYC tool; the agent added the help article because KYC is on hold
    assert state["plan"] == [{"name": "get_kyc_status", "args": {"investor_id": "INV1003"}}]
    assert state["executed"] == ["get_kyc_status", "search_faq"]
    assert state["citations"] == ["kyc-on-hold"]


@pytest.mark.anyio
async def test_sip_failed_on_mandate_limit_end_to_end() -> None:
    async with Client(mcp) as session:
        state = await ask(session, "Why did my SIP fail?", "INV1006")
    assert state["executed"] == ["get_sip_status", "search_faq"]
    assert state["citations"][:1] == ["mandate"]
    assert "higher than your mandate limit (₹1,000)" in state["answer"]
    assert "insufficient funds" not in state["answer"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"

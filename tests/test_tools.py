import pytest

from mf_agent import tools


def test_portfolio_totals_units_times_nav() -> None:
    p = tools.get_portfolio("INV1001")
    assert p["total_value"] == pytest.approx(812.4 * 248.15 + 1520.0 * 31.62, abs=0.01)
    assert len(p["holdings"]) == 2


def test_investor_id_is_case_and_space_insensitive() -> None:
    assert tools.get_kyc_status(" inv1003 ")["kyc_status"] == "on_hold"


def test_unknown_investor_raises_tool_error() -> None:
    with pytest.raises(tools.ToolError, match="Unknown investor_id"):
        tools.get_sip_status("INV0000")


def test_empty_portfolio() -> None:
    assert tools.get_portfolio("INV1004") == {
        "investor_id": "INV1004", "name": "Vikram Iyer", "holdings": [], "total_value": 0
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("how long does a redemption take", "redemption-timeline"),
        ("what happens if I miss a SIP", "sip-missed"),
        ("why is my kyc on hold", "kyc-on-hold"),
        ("my autopay mandate expired", "mandate"),
    ],
)
def test_search_faq_top_hit(query: str, expected: str) -> None:
    assert tools.search_faq(query, k=1)[0]["id"] == expected


def test_search_faq_light_stemming_matches_word_forms() -> None:
    assert tools._tokens("missed fails pausing") == ["miss", "fail", "paus"]


def test_search_faq_drops_low_scores() -> None:
    assert tools.search_faq("zzzz qqqq", k=3) == []


@pytest.mark.parametrize(("query", "k"), [("", 2), ("sip", 0), ("sip", 9)])
def test_search_faq_validates_input(query: str, k: int) -> None:
    with pytest.raises(tools.ToolError):
        tools.search_faq(query, k)

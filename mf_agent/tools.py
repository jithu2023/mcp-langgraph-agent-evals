"""Tool implementations used by the MCP server.

These are plain, typed functions with no MCP or LangGraph dependency, so they can be
unit-tested directly. The MCP server in ``mcp_server.py`` is a thin wrapper around them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from mf_agent.retrieval import get_retriever, tokens

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class ToolError(ValueError):
    """Raised for bad tool input. The MCP server reports it to the client as a tool error."""


@lru_cache(maxsize=1)
def _investors() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads((DATA_DIR / "investors.json").read_text())
    return data


def _get_investor(investor_id: str) -> dict[str, Any]:
    investor = _investors().get(investor_id.strip().upper())
    if investor is None:
        raise ToolError(f"Unknown investor_id: {investor_id!r}")
    return investor


def get_portfolio(investor_id: str) -> dict[str, Any]:
    """Current holdings with value per fund and the total, in rupees."""
    inv = _get_investor(investor_id)
    holdings = [
        {**h, "value": round(h["units"] * h["nav"], 2)} for h in inv["holdings"]
    ]
    return {
        "investor_id": investor_id.upper(),
        "name": inv["name"],
        "holdings": holdings,
        "total_value": round(sum(h["value"] for h in holdings), 2),
    }


def get_sip_status(investor_id: str) -> dict[str, Any]:
    """All SIPs with status, mandate limit, last debit result and missed instalments in the last 6 months."""
    inv = _get_investor(investor_id)
    return {"investor_id": investor_id.upper(), "sips": inv["sips"]}


def get_kyc_status(investor_id: str) -> dict[str, Any]:
    """KYC status (verified, pending_rekyc or on_hold) and the reason when it is not verified."""
    inv = _get_investor(investor_id)
    return {
        "investor_id": investor_id.upper(),
        "kyc_status": inv["kyc_status"],
        "note": inv["kyc_note"],
    }


# Kept as a module attribute so existing callers and tests can reach the tokenizer.
_tokens = tokens


def search_faq(query: str, k: int = 2) -> list[dict[str, Any]]:
    """Retrieve up to k help articles for a question; an empty list means nothing was close enough.

    The retrieval method (keyword, dense or hybrid) comes from MF_AGENT_RETRIEVAL.
    """
    if not query.strip():
        raise ToolError("query must not be empty")
    if not 1 <= k <= 5:
        raise ToolError("k must be between 1 and 5")
    return get_retriever().search(query, k)

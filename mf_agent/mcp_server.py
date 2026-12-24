"""MCP server exposing the investor-support tools.

Run it over stdio so any MCP client (Claude Desktop, an IDE, or this repo's agent) can use it:

    python -m mf_agent.mcp_server
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from mf_agent import tools

mcp = FastMCP("fund-support")


@mcp.tool()
def get_portfolio(investor_id: str) -> dict[str, Any]:
    """Return the investor's holdings, value per fund and total portfolio value in rupees."""
    return tools.get_portfolio(investor_id)


@mcp.tool()
def get_sip_status(investor_id: str) -> dict[str, Any]:
    """Return every SIP with its status, last debit result and missed instalments (last 6 months)."""
    return tools.get_sip_status(investor_id)


@mcp.tool()
def get_kyc_status(investor_id: str) -> dict[str, Any]:
    """Return KYC status (verified, pending_rekyc or on_hold) and the reason if not verified."""
    return tools.get_kyc_status(investor_id)


@mcp.tool()
def search_faq(query: str, k: int = 2) -> list[dict[str, Any]]:
    """Search the help-centre articles; returns up to k matches with ids for citation, or [] if none fit."""
    return tools.search_faq(query, k)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

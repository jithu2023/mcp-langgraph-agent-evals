"""MCP server exposing the investor-support tools.

Run it over stdio so any MCP client (Claude Desktop, an IDE, or this repo's agent) can use it:

    python -m mf_agent.mcp_server
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError

from mf_agent import tools

mcp = MCPServer("fund-support")

T = TypeVar("T")


def _run(fn: Callable[..., T], *args: Any) -> T:
    """Re-raise bad-input errors as MCP ToolErrors.

    Since MCP SDK v2 an unexpected exception reaches the client only as "Error executing tool <name>",
    so the model would never see why the call failed. ToolError keeps the message, which lets the
    agent (or an LLM) correct the input and try again.
    """
    try:
        return fn(*args)
    except tools.ToolError as exc:
        raise MCPToolError(str(exc)) from exc


@mcp.tool()
def get_portfolio(investor_id: str) -> dict[str, Any]:
    """Return the investor's holdings, value per fund and total portfolio value in rupees."""
    return _run(tools.get_portfolio, investor_id)


@mcp.tool()
def get_sip_status(investor_id: str) -> dict[str, Any]:
    """Return every SIP with its status, mandate limit, last debit result and missed instalments (last 6 months)."""
    return _run(tools.get_sip_status, investor_id)


@mcp.tool()
def get_kyc_status(investor_id: str) -> dict[str, Any]:
    """Return KYC status (verified, pending_rekyc or on_hold) and the reason if not verified."""
    return _run(tools.get_kyc_status, investor_id)


@mcp.tool()
def search_faq(query: str, k: int = 2) -> list[dict[str, Any]]:
    """Search the help-centre articles; returns up to k matches with ids for citation, or [] if none fit."""
    return _run(tools.search_faq, query, k)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

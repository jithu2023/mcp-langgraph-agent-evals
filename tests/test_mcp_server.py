"""Talk to the MCP server the way a real client does (in-memory transport, same protocol)."""

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from mf_agent.mcp_server import mcp

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_server_advertises_four_tools_with_schemas() -> None:
    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        listed = await client.list_tools()
    by_name = {t.name: t for t in listed.tools}
    assert set(by_name) == {"get_portfolio", "get_sip_status", "get_kyc_status", "search_faq"}
    assert by_name["get_sip_status"].inputSchema["required"] == ["investor_id"]
    assert "k" in by_name["search_faq"].inputSchema["properties"]
    assert all(t.description for t in listed.tools)


async def test_call_tool_returns_structured_content() -> None:
    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        res = await client.call_tool("get_kyc_status", {"investor_id": "INV1002"})
    assert not res.isError
    assert res.structuredContent is not None
    assert res.structuredContent["kyc_status"] == "pending_rekyc"


async def test_bad_input_comes_back_as_tool_error_not_a_crash() -> None:
    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        res = await client.call_tool("get_portfolio", {"investor_id": "INV9999"})
    assert res.isError
    assert "Unknown investor_id" in res.content[0].text

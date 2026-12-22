"""Ask the agent a question from the terminal. It starts the MCP server as a subprocess.

    python -m mf_agent.cli "Why did my SIP fail?" --investor INV1002
    python -m mf_agent.cli "How long does a redemption take?" --planner llm
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mf_agent.agent import LLMPlanner, RuleBasedPlanner, ask


async def _main(question: str, investor_id: str | None, planner_name: str) -> None:
    planner = LLMPlanner() if planner_name == "llm" else RuleBasedPlanner()
    params = StdioServerParameters(command=sys.executable, args=["-m", "mf_agent.mcp_server"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        state = await ask(session, question, investor_id, planner)
    print("Plan:", [c["name"] for c in state["plan"]])
    print("Answer:", state["answer"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--investor", default=None)
    p.add_argument("--planner", choices=["rules", "llm"], default="rules")
    a = p.parse_args()
    asyncio.run(_main(a.question, a.investor, a.planner))


if __name__ == "__main__":
    main()

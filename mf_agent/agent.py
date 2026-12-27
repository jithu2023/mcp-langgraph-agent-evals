"""LangGraph agent that answers investor questions by calling tools over MCP.

Graph:  plan -> act -> respond

* ``plan`` decides which tools to call and with which arguments. Two planners exist:
  ``RuleBasedPlanner`` (deterministic, used in tests and CI) and ``LLMPlanner`` (any
  OpenAI-compatible chat API). The LLM planner's output is validated and falls back to the
  rule-based plan if it is malformed or names an unknown tool.
* ``act`` executes the plan through an MCP client (``mcp.client.Client`` or a ``ClientSession``),
  so the agent only ever sees the tools the server advertises.
* ``respond`` writes a grounded answer from tool results only and cites help articles as
  ``[faq:<id>]``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol, TypedDict

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

TOOL_NAMES = {"get_portfolio", "get_sip_status", "get_kyc_status", "search_faq"}
PERSONAL_TOOLS = {"get_portfolio", "get_sip_status", "get_kyc_status"}


class ToolCall(TypedDict):
    name: str
    args: dict[str, Any]


class AgentState(TypedDict, total=False):
    question: str
    investor_id: str | None
    plan: list[ToolCall]
    results: dict[str, Any]
    errors: list[str]
    executed: list[str]
    trace: list[dict[str, Any]]
    answer: str
    citations: list[str]


class ToolCaller(Protocol):
    """Anything that can call an MCP tool: ``mcp.client.Client`` or a ``ClientSession``."""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any: ...


class Planner(Protocol):
    def plan(self, question: str, investor_id: str | None) -> list[ToolCall]: ...


def _has(text: str, words: tuple[str, ...]) -> bool:
    # whole words, allowing a plural ending ("sip" matches "sips" but "me" does not match "mean")
    return any(re.search(rf"\b{re.escape(w.strip())}(s|es)?\b", text) for w in words)


class RuleBasedPlanner:
    """Keyword planner. Predictable, fast and free, so it is the baseline the evals gate on."""

    SIP = ("sip", "instalment", "installment", "debit", "autopay", "mandate")
    KYC = ("kyc", "re-kyc", "rekyc", "pan", "aadhaar")
    PORTFOLIO = ("portfolio", "worth", "holdings", "invested", "total value", "how much do i have")
    PERSONAL = ("my", "me", "i", "mine")
    POLICY = (
        "how", "what", "why", "when", "can i", "long", "tax", "taxed", "exit load", "lock",
        "redeem", "redemption", "statement", "change", "pause", "cancel", "stop", "withdraw",
    )

    def plan(self, question: str, investor_id: str | None) -> list[ToolCall]:
        q = f" {question.lower().strip()} "
        calls: list[ToolCall] = []
        personal = investor_id is not None and _has(q, self.PERSONAL)
        if personal and _has(q, self.PORTFOLIO):
            calls.append({"name": "get_portfolio", "args": {"investor_id": investor_id}})
        if personal and _has(q, self.SIP):
            calls.append({"name": "get_sip_status", "args": {"investor_id": investor_id}})
        if personal and _has(q, self.KYC):
            calls.append({"name": "get_kyc_status", "args": {"investor_id": investor_id}})
        if _has(q, self.POLICY) or not calls:
            calls.append({"name": "search_faq", "args": {"query": question.strip(), "k": 2}})
        return calls


class LLMPlanner:
    """Plans with an OpenAI-compatible chat model (e.g. Groq, OpenAI) using JSON output."""

    SYSTEM = (
        "You route mutual-fund investor questions to tools. Tools: "
        "get_portfolio(investor_id), get_sip_status(investor_id), get_kyc_status(investor_id), "
        "search_faq(query, k). Use account tools only when the question is about the user's own "
        "account and an investor_id is given. Use search_faq for rules, timelines and how-to. "
        'Reply with JSON only: {"calls": [{"name": "...", "args": {...}}]}'
    )

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.fallback = RuleBasedPlanner()

    def plan(self, question: str, investor_id: str | None) -> list[ToolCall]:
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": self.SYSTEM},
                        {"role": "user", "content": json.dumps({"question": question, "investor_id": investor_id})},
                    ],
                },
                timeout=30,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return validate_plan(json.loads(content).get("calls", []), investor_id)
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return self.fallback.plan(question, investor_id)


def validate_plan(raw: list[Any], investor_id: str | None) -> list[ToolCall]:
    """Reject unknown tools, drop account tools without an investor, force the caller's id."""
    calls: list[ToolCall] = []
    for c in raw:
        name = c.get("name") if isinstance(c, dict) else None
        if name not in TOOL_NAMES:
            raise ValueError(f"unknown tool {name!r}")
        args = dict(c.get("args") or {})
        if name in PERSONAL_TOOLS:
            if investor_id is None:
                continue
            args = {"investor_id": investor_id}  # never trust a model-chosen account id
        calls.append({"name": name, "args": args})
    if not calls:
        raise ValueError("empty plan")
    return calls


# ---------------------------------------------------------------- answer composition

def over_mandate_limit(s: dict[str, Any]) -> bool:
    """True when the SIP amount is above the mandate's approved limit, so the bank refuses the debit.

    This is checked from the amounts, not only from the debit status, because the debit fails for
    this reason however much money is in the account.
    """
    limit = s.get("mandate_limit")
    return s["last_debit_status"] == "failed_mandate_limit" or (limit is not None and s["amount"] > limit)


def findings(tool: str, result: Any) -> list[str]:
    """Problems one account tool reported, as search terms (a failed debit reason, a KYC status)."""
    out: list[str] = []
    if tool == "get_sip_status":
        for s in result.get("sips", []):
            if over_mandate_limit(s):
                out.append("mandate limit lower than SIP amount")
            elif s["last_debit_status"] != "success":
                out.append(s["last_debit_status"].removeprefix("failed_").replace("_", " "))
            if s["status"] != "active":
                out.append(s["status"])
    elif tool == "get_kyc_status":
        kyc = result.get("kyc_status")
        if kyc and kyc != "verified":
            out.append(kyc.replace("_", " "))
    return list(dict.fromkeys(out))


def retrieval_hints(results: dict[str, Any]) -> str:
    """Turn every account finding into search terms for the help-article search."""
    return " ".join(h for tool, res in results.items() if tool != "search_faq" for h in findings(tool, res))


def _rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def _describe_sip(s: dict[str, Any]) -> str:
    line = f"{s['fund']} SIP of {_rupees(s['amount'])}"
    status = s["status"]
    if status == "paused":
        return f"{line} is paused until {s.get('pause_until', 'the end of the pause period')}."
    if status == "cancelled":
        return f"{line} is cancelled (last debit: {s['last_debit_status'].replace('_', ' ')})."
    if status == "active" and over_mandate_limit(s):
        limit = s.get("mandate_limit")
        cap = f" ({_rupees(limit)})" if limit is not None else ""
        return (
            f"{line}: the last debit on {s['last_debit']} failed because the SIP amount is higher than "
            f"your mandate limit{cap}, not because of your bank balance; "
            f"{s['missed_last_6m']} missed in the last 6 months. Register a new mandate with a limit of "
            f"at least {_rupees(s['amount'])} so future instalments go through. The SIP is still active."
        )
    if s["last_debit_status"] != "success":
        reason = s["last_debit_status"].removeprefix("failed_").replace("_", " ")
        return (
            f"{line}: the last debit on {s['last_debit']} failed ({reason}); "
            f"{s['missed_last_6m']} missed in the last 6 months. The SIP is still active."
        )
    return f"{line} is active; the last debit on {s['last_debit']} succeeded."


def compose_answer(results: dict[str, Any], errors: list[str]) -> tuple[str, list[str]]:
    parts: list[str] = []
    citations: list[str] = []
    if "get_portfolio" in results:
        p = results["get_portfolio"]
        if p["holdings"]:
            n = len(p["holdings"])
            parts.append(f"Your portfolio is worth {_rupees(p['total_value'])} across {n} fund{'s' if n > 1 else ''}.")
        else:
            parts.append("You don't hold any mutual fund units right now.")
    if "get_sip_status" in results:
        sips = results["get_sip_status"]["sips"]
        parts.extend(_describe_sip(s) for s in sips) if sips else parts.append("You have no SIPs registered.")
    if "get_kyc_status" in results:
        k = results["get_kyc_status"]
        label = {"verified": "verified", "pending_rekyc": "pending re-KYC", "on_hold": "on hold"}[k["kyc_status"]]
        parts.append(f"Your KYC is {label}." + (f" Reason: {k['note']}" if k["note"] else ""))
    for article in results.get("search_faq", [])[:1]:
        parts.append(f"{article['text']} [faq:{article['id']}]")
        citations.append(article["id"])
    if not parts:
        parts.append("I couldn't find anything on that. Please contact support so a person can help.")
    if errors:
        parts.append("Some details could not be fetched right now: " + "; ".join(errors))
    return " ".join(parts), citations


# ---------------------------------------------------------------- graph

def _collect(name: str, res: Any, results: dict[str, Any], errors: list[str]) -> None:
    text = "".join(getattr(c, "text", "") for c in res.content)
    if res.is_error:
        errors.append(f"{name}: {text}")
        return
    structured = res.structured_content
    if structured is None:
        results[name] = json.loads(text)
    elif set(structured) == {"result"}:  # MCPServer wraps non-object return values
        results[name] = structured["result"]
    else:
        results[name] = structured


def build_graph(planner: Planner | None = None) -> Any:
    planner = planner or RuleBasedPlanner()

    def plan_node(state: AgentState) -> AgentState:
        return {"plan": planner.plan(state["question"], state.get("investor_id"))}

    async def act_node(state: AgentState, config: RunnableConfig) -> AgentState:
        session: ToolCaller = config["configurable"]["session"]
        results: dict[str, Any] = {}
        errors: list[str] = []
        # Account tools run first so their findings can sharpen the help-article search.
        ordered = sorted(state["plan"], key=lambda c: c["name"] == "search_faq")
        personal = [c for c in ordered if c["name"] != "search_faq"]
        searches = [c for c in ordered if c["name"] == "search_faq"]
        executed: list[str] = []
        trace: list[dict[str, Any]] = []
        for call in personal:
            res = await session.call_tool(call["name"], call["args"])
            executed.append(call["name"])
            _collect(call["name"], res, results, errors)
            found = findings(call["name"], results[call["name"]]) if call["name"] in results else []
            trace.append({"tool": call["name"], "args": call["args"], "ok": not res.is_error, "findings": found})
        # If the account data shows a problem (failed debit, KYC on hold), fetch the help article
        # that explains it even when the planner did not ask for one.
        if not searches and retrieval_hints(results):
            searches = [{"name": "search_faq", "args": {"query": state["question"], "k": 2}}]
        for call in searches:
            args = dict(call["args"])
            if call["name"] == "search_faq":
                args["query"] = f"{args['query']} {retrieval_hints(results)}".strip()
            res = await session.call_tool(call["name"], args)
            executed.append(call["name"])
            _collect(call["name"], res, results, errors)
            trace.append({"tool": call["name"], "args": args, "ok": not res.is_error, "findings": []})
        return {"results": results, "errors": errors, "executed": executed, "trace": trace}

    def respond_node(state: AgentState) -> AgentState:
        answer, citations = compose_answer(state.get("results", {}), state.get("errors", []))
        return {"answer": answer, "citations": citations}

    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node("act", act_node)
    g.add_node("respond", respond_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "act")
    g.add_edge("act", "respond")
    g.add_edge("respond", END)
    return g.compile()


async def ask(session: ToolCaller, question: str, investor_id: str | None = None,
              planner: Planner | None = None) -> AgentState:
    graph = build_graph(planner)
    result: AgentState = await graph.ainvoke(
        {"question": question, "investor_id": investor_id},
        config={"configurable": {"session": session}},
    )
    return result

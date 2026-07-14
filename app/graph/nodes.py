"""
Node implementations for the AgentDesk LangGraph state machine.

  supervisor_node  -> classifies user intent, routes to a specialist agent
  retrieval_node   -> hybrid search + rerank, then grounded answer w/ citations
  ticketing_node   -> LangChain tool-calling against MCP tools (lookup/create)
  escalation_node  -> escalates an existing ticket via the MCP escalate tool

Each specialist node is a thin LLM + tools wrapper; the supervisor is what
gives the system its "multi-agent" shape by deciding which specialist runs.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState
from app.llm import get_chat_model
from app.mcp_client.tools import build_mcp_langchain_tools
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank

SUPERVISOR_PROMPT = """You are a routing supervisor for a customer support system.
Classify the user's message into exactly one category:

- "retrieval": questions about policies, product info, FAQs, how something works
- "ticketing": the user wants to check an order, or report an issue that needs a ticket
- "escalation": the user is unhappy with an existing ticket/resolution and wants it escalated

Respond with ONLY the category word, nothing else."""

RETRIEVAL_SYSTEM_PROMPT = """You are AgentDesk's support assistant. Answer the user's
question using ONLY the provided context chunks. Cite the source file for each
claim in square brackets, e.g. [warranty_policy.md]. If the context doesn't
contain the answer, say so honestly instead of guessing."""

TICKETING_SYSTEM_PROMPT = """You are AgentDesk's ticketing assistant. You have tools
to look up an order by ID and to create a support ticket. Use lookup_order when the
user mentions an order ID. Use create_ticket when the user describes a problem that
needs a support ticket, choosing a sensible priority (normal/high/urgent)."""

ESCALATION_SYSTEM_PROMPT = """You are AgentDesk's escalation assistant. The user wants
an existing ticket escalated. Use the escalate_ticket tool with the ticket ID and a
clear, concise reason for the escalation drawn from the user's message."""


def supervisor_node(state: AgentState) -> dict:
    llm = get_chat_model(temperature=0)
    result = llm.invoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=state["user_query"]),
    ])
    intent = result.content.strip().lower()
    if intent not in ("retrieval", "ticketing", "escalation"):
        intent = "retrieval"  # safe default
    return {"intent": intent}


def route_from_supervisor(state: AgentState) -> str:
    return state.get("intent", "retrieval")


def retrieval_node(state: AgentState) -> dict:
    query = state["user_query"]
    candidates = hybrid_search(query)
    top_chunks = rerank(query, candidates)

    context = "\n\n".join(
        f"[{c['source']}] {c['content']}" for c in top_chunks
    ) or "(no relevant context found)"

    llm = get_chat_model(temperature=0.2)
    result = llm.invoke([
        SystemMessage(content=RETRIEVAL_SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ])

    return {"retrieved_chunks": top_chunks, "response": result.content}


def ticketing_node(state: AgentState) -> dict:
    tools = build_mcp_langchain_tools()
    tool_by_name = {t.name: t for t in tools}
    ticketing_tools = [
        tool_by_name[n] for n in ("lookup_order", "create_ticket") if n in tool_by_name
    ]

    llm = get_chat_model(temperature=0.1).bind_tools(ticketing_tools)
    result = llm.invoke([
        SystemMessage(content=TICKETING_SYSTEM_PROMPT),
        HumanMessage(content=state["user_query"]),
    ])

    tool_calls_made = []
    for call in getattr(result, "tool_calls", []) or []:
        tool = tool_by_name[call["name"]]
        output = tool.invoke(call["args"])
        tool_calls_made.append({"tool": call["name"], "args": call["args"], "result": output})

    if tool_calls_made:
        summary_prompt = (
            f"The user asked: {state['user_query']}\n\n"
            f"Tool results: {json.dumps(tool_calls_made, default=str)}\n\n"
            "Summarize the outcome for the user in 2-3 friendly sentences."
        )
        summary = get_chat_model(temperature=0.3).invoke([HumanMessage(content=summary_prompt)])
        response = summary.content
    else:
        response = result.content or "I wasn't able to find an action to take on that — could you share an order ID or describe the issue?"

    return {"tool_calls_made": tool_calls_made, "response": response}


def escalation_node(state: AgentState) -> dict:
    tools = build_mcp_langchain_tools()
    tool_by_name = {t.name: t for t in tools}
    escalation_tools = [tool_by_name[n] for n in ("escalate_ticket",) if n in tool_by_name]

    llm = get_chat_model(temperature=0.1).bind_tools(escalation_tools)
    result = llm.invoke([
        SystemMessage(content=ESCALATION_SYSTEM_PROMPT),
        HumanMessage(content=state["user_query"]),
    ])

    tool_calls_made = []
    for call in getattr(result, "tool_calls", []) or []:
        tool = tool_by_name[call["name"]]
        output = tool.invoke(call["args"])
        tool_calls_made.append({"tool": call["name"], "args": call["args"], "result": output})

    if tool_calls_made:
        response = (
            "I've escalated this to our on-call support team with urgent priority. "
            "You should hear back shortly."
        )
    else:
        response = (
            "I need the ticket ID to escalate it — could you share that, "
            "or describe the issue so I can open a new ticket first?"
        )

    return {"tool_calls_made": tool_calls_made, "response": response}

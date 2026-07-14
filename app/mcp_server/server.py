"""
AgentDesk MCP tool server.

Exposes the operational tools an agent needs — order lookup, ticket
creation, ticket escalation — as MCP tools, so any MCP-compatible client
(this project's LangGraph agents, Claude Desktop, another agent framework)
can discover and invoke them dynamically without hardcoded bindings.

Run standalone for local testing with the MCP inspector:
    mcp dev app/mcp_server/server.py

Run as a stdio server (how the LangGraph agent in this project connects):
    python -m app.mcp_server.server
"""
from mcp.server.fastmcp import FastMCP

from app.mcp_server.orders_store import lookup_order as _lookup_order
from app.mcp_server.tickets_store import create_ticket as _create_ticket
from app.mcp_server.tickets_store import escalate_ticket as _escalate_ticket

mcp = FastMCP("agentdesk-tools")


@mcp.tool()
def lookup_order(order_id: str) -> dict:
    """
    Look up an order by its ID and return its current status, item, and
    estimated delivery. Returns {"found": false} if no such order exists.
    """
    order = _lookup_order(order_id)
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, **order}


@mcp.tool()
def create_ticket(customer: str, issue: str, priority: str = "normal") -> dict:
    """
    Create a new support ticket for a customer describing their issue.
    priority must be one of: "normal", "high", "urgent".
    """
    ticket = _create_ticket(customer, issue, priority)
    return {"created": True, **ticket}


@mcp.tool()
def escalate_ticket(ticket_id: int, reason: str) -> dict:
    """
    Escalate an existing ticket to urgent priority with a human-readable
    reason appended to the ticket for the on-call support engineer.
    """
    ticket = _escalate_ticket(ticket_id, reason)
    return {"escalated": True, **ticket}


if __name__ == "__main__":
    mcp.run()

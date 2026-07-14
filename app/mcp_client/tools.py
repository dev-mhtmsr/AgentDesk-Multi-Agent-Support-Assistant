"""
MCP client integration.

Connects to app/mcp_server/server.py as a subprocess over stdio, discovers
its tools at runtime via list_tools(), and wraps each one as a LangChain
StructuredTool so the LangGraph agents can bind and call them exactly like
any other LangChain tool — the agent code never hardcodes what tools exist;
it asks the MCP server.
"""
import asyncio
import sys
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=["-m", "app.mcp_server.server"],
)


async def _call_tool_async(name: str, arguments: dict) -> Any:
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(_SERVER_PARAMS))
        session: ClientSession = await stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        result = await session.call_tool(name, arguments)
        return result.content


async def list_mcp_tools() -> list[dict]:
    """Discover tools currently exposed by the MCP server, with their schemas."""
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(_SERVER_PARAMS))
        session: ClientSession = await stack.enter_async_context(
            ClientSession(read, write)
        )
        await session.initialize()
        response = await session.list_tools()
        return [
            {"name": t.name, "description": t.description, "schema": t.inputSchema}
            for t in response.tools
        ]


def _sync_call(name: str, **kwargs) -> Any:
    """
    Bridges the async MCP call into a sync function, since LangChain's
    `bind_tools` most commonly invokes tools synchronously. Each call opens
    a fresh stdio session; fine for a support-desk workload where tool
    calls are infrequent relative to conversation turns.
    """
    return asyncio.run(_call_tool_async(name, kwargs))


def build_mcp_langchain_tools() -> list[StructuredTool]:
    """
    Discovers tools from the MCP server and wraps each as a LangChain
    StructuredTool, so LangGraph nodes can do `llm.bind_tools(mcp_tools)`
    without knowing anything about MCP directly.
    """
    discovered = asyncio.run(list_mcp_tools())
    tools = []
    for spec in discovered:
        def _make_func(tool_name: str):
            def _func(**kwargs):
                return _sync_call(tool_name, **kwargs)
            return _func

        tools.append(
            StructuredTool.from_function(
                func=_make_func(spec["name"]),
                name=spec["name"],
                description=spec["description"] or spec["name"],
            )
        )
    return tools

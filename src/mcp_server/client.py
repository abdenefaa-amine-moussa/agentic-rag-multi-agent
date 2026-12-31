"""Client MCP (stdio) pour consommer les outils exposés par `src/mcp_server/server.py`."""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import config


async def _call_tool_async(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(config.MCP_SERVER_SCRIPT)],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            # Extraction du contenu JSON retourné par FastMCP
            if not result.content:
                return {"ok": True, "data": None}
            raw_text = getattr(result.content[0], "text", "")
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                parsed = raw_text
            return {"ok": True, "data": parsed}


async def _list_tools_async() -> list[str]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(config.MCP_SERVER_SCRIPT)],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            return [t.name for t in tools.tools]


def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Wrapper synchrone pour appeler un outil MCP depuis un agent."""
    return asyncio.run(_call_tool_async(tool_name, arguments))


def list_mcp_tools() -> list[str]:
    """Retourne la liste des outils exposés par le serveur MCP."""
    return asyncio.run(_list_tools_async())

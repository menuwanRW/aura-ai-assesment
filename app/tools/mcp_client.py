"""MCP client: spawns the stdio MCP server per call (isolated; a crash only fails that call)."""
from __future__ import annotations

import json
import sys

import structlog

log = structlog.get_logger()


class MCPError(Exception):
    pass


class MCPClient:
    async def call(self, tool: str, args: dict) -> dict:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server.server"])
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(tool, args)
        except Exception as exc:
            raise MCPError(f"MCP transport failure: {type(exc).__name__}: {exc}") from exc
        if res.isError:
            raise MCPError("MCP tool error: " + " ".join(getattr(c, "text", "") for c in res.content)[:300])
        if getattr(res, "structuredContent", None):
            return res.structuredContent
        try:
            return json.loads(res.content[0].text)
        except Exception as exc:
            raise MCPError("unparseable MCP response") from exc

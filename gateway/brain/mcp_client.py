"""Tiny MCP client for tests, evals and the CLI: call a brain-gateway tool over streamable HTTP."""
from __future__ import annotations

import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

URL = "http://127.0.0.1:7777/mcp"


async def acall(tool: str, args: dict, repo: str | None = None, url: str = URL) -> str:
    from .db import secrets
    headers = {"Authorization": f"Bearer {secrets()['BRAIN_TOKEN']}"} | ({"X-Brain-Repo": repo} if repo else {})
    async with create_mcp_http_client(headers=headers) as http:
        async with streamable_http_client(url, http_client=http) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as s:
                await s.initialize()
                res = await s.call_tool(tool, args)
                return "\n".join(getattr(c, "text", "") for c in res.content)


def call(tool: str, args: dict, repo: str | None = None) -> str:
    return asyncio.run(acall(tool, args, repo))


async def alist_tools(url: str = URL) -> list[str]:
    from .db import secrets
    async with create_mcp_http_client(headers={"Authorization": f"Bearer {secrets()['BRAIN_TOKEN']}"}) as http:
        async with streamable_http_client(url, http_client=http) as streams:
            async with ClientSession(streams[0], streams[1]) as s:
                await s.initialize()
                return [t.name for t in (await s.list_tools()).tools]

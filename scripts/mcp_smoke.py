"""Smoke-test the MCP server by driving it over stdio like a real client would.

Launches server.py as a subprocess, performs the MCP handshake, lists tools,
and calls ask_kb + search_kb. Verifies the server speaks the protocol correctly.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).resolve().parents[1] / "mcp_server" / "server.py")


async def main() -> None:
    # Use the same interpreter running this script (the venv), so the server
    # subprocess has access to mcp + kb deps.
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Tools:", [t.name for t in tools.tools])

            print("\n-- search_kb --")
            r = await session.call_tool("search_kb", {"query_text": "espresso ratio", "top_k": 2})
            print(r.content[0].text[:300])

            print("\n-- ask_kb --")
            r = await session.call_tool("ask_kb", {"question": "what espresso ratio do I use?"})
            print(r.content[0].text[:400])


if __name__ == "__main__":
    asyncio.run(main())

"""Stdio MCP transport wrapping mcp.client.stdio.stdio_client and ClientSession."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class StdioTransport:
    """Launches a local MCP server (Python or Node.js) over stdio."""

    def __init__(
        self,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command or sys.executable
        self.args = args if args is not None else ["-m", "mcp_eval.sandbox.server"]
        self.env = env

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ClientSession]:
        """Connect to the stdio MCP server and yield an initialized ClientSession."""
        params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session


def extract_tool_text(result: Any) -> str:
    """Extract text payload from an MCP CallToolResult."""
    if not getattr(result, "content", None):
        return ""
    parts: list[str] = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)

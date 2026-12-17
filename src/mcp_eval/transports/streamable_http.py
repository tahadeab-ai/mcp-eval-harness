"""Streamable HTTP MCP transport wrapper for remote HTTP MCP servers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


class StreamableHTTPTransport:
    """Connects to a remote MCP server over Streamable HTTP."""

    def __init__(self, url: str, headers: dict[str, str] | None = None) -> None:
        self.url = url
        self.headers = headers or {}

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ClientSession]:
        """Connect to the remote Streamable HTTP MCP server."""
        async with streamablehttp_client(self.url, headers=self.headers) as (
            read_stream,
            write_stream,
            _,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

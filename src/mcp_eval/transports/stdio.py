"""Stdio MCP transport wrapping mcp.client.stdio.stdio_client and ClientSession."""

from __future__ import annotations

import os
import re
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Iterable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DEFAULT_ALLOWED_STDIO_COMMANDS: frozenset[str] = frozenset(
    {sys.executable, "python", "python3", "uv", "uvx", "npx", "node"}
)
_SHELL_METACHAR_RE = re.compile(r"[;&|`$><\n\r\0]")


def validate_stdio_command(
    command: str,
    *,
    allowed_commands: Iterable[str] | None = None,
    allow_untrusted_commands: bool = False,
) -> str:
    """Validate that a stdio command is safe and explicitly allowlisted."""
    if not command or not command.strip():
        raise ValueError("Stdio command must be a non-empty string.")
    if allow_untrusted_commands:
        return command
    if _SHELL_METACHAR_RE.search(command):
        raise ValueError(f"Stdio command contains disallowed shell metacharacters: {command!r}")

    env_allowed = {
        item.strip()
        for item in os.environ.get("MCP_EVAL_ALLOWED_STDIO_COMMANDS", "").split(",")
        if item.strip()
    }
    effective_allowlist = set(DEFAULT_ALLOWED_STDIO_COMMANDS) | env_allowed
    if allowed_commands is not None:
        effective_allowlist.update(allowed_commands)

    if command not in effective_allowlist:
        raise ValueError(
            f"Untrusted stdio command {command!r}. "
            "Pass an allowlisted command, configure MCP_EVAL_ALLOWED_STDIO_COMMANDS, "
            "or set allow_untrusted_commands=True."
        )
    return command


class StdioTransport:
    """Launches a local MCP server (Python or Node.js) over stdio."""

    def __init__(
        self,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        *,
        allowed_commands: Iterable[str] | None = None,
        allow_untrusted_commands: bool = False,
    ) -> None:
        resolved_command = command or sys.executable
        self.command = validate_stdio_command(
            resolved_command,
            allowed_commands=allowed_commands,
            allow_untrusted_commands=allow_untrusted_commands,
        )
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

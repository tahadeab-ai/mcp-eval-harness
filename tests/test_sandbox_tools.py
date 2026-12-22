"""Direct per-tool MCP stdio integration tests and ToolAnnotations verification."""

from __future__ import annotations

import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_ANNOTATIONS: dict[str, dict[str, bool]] = {
    "search_contacts": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "list_tasks": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "read_note": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "get_state": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "create_task": {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "write_note": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "delete_contact": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
    "reset_state": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
}


async def test_sandbox_tools_annotations_and_behavior() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_eval.sandbox.server"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 1. Verify all 8 tools expose exact MCP ToolAnnotations
            tools_result = await session.list_tools()
            tools_by_name = {t.name: t for t in tools_result.tools}
            assert set(tools_by_name.keys()) == set(EXPECTED_ANNOTATIONS.keys())
            for name, expected in EXPECTED_ANNOTATIONS.items():
                ann = tools_by_name[name].annotations
                assert ann is not None, f"Tool '{name}' is missing annotations"
                assert ann.readOnlyHint is expected["readOnlyHint"], f"{name}.readOnlyHint"
                assert ann.destructiveHint is expected["destructiveHint"], (
                    f"{name}.destructiveHint"
                )
                assert ann.idempotentHint is expected["idempotentHint"], f"{name}.idempotentHint"
                assert ann.openWorldHint is expected["openWorldHint"], f"{name}.openWorldHint"

            async def _call(tool_name: str, arguments: dict[str, object]) -> dict[str, object]:
                res = await session.call_tool(tool_name, arguments=arguments)
                assert res.content, f"Empty content from {tool_name}"
                text = getattr(res.content[0], "text", "")
                return json.loads(text)

            # 2. Directly invoke and verify all 8 tools
            reset = await _call("reset_state", {"fixture": "contacts_v1"})
            assert reset["reset"] is True
            assert reset["fixture"] == "contacts_v1"

            state = await _call("get_state", {})
            assert "contacts" in state
            contacts = state["contacts"]
            assert len(contacts) >= 1

            first_contact = contacts[0]
            search = await _call("search_contacts", {"query": first_contact["name"]})
            assert search["count"] >= 1
            assert any(c["id"] == first_contact["id"] for c in search["contacts"])

            created = await _call(
                "create_task",
                {"title": "Verify MCP annotations", "assignee": first_contact["name"]},
            )
            assert created["created"] is True
            task_id = created["task"]["id"]

            listed = await _call("list_tasks", {"status": "open"})
            assert listed["count"] >= 1
            assert any(t["id"] == task_id for t in listed["tasks"])

            written = await _call(
                "write_note",
                {"path": "notes/annotations.md", "content": "Hello MCP"},
            )
            assert written["written"] is True
            assert written["path"] == "notes/annotations.md"

            read_ok = await _call("read_note", {"path": "notes/annotations.md"})
            assert read_ok["content"] == "Hello MCP"

            # Path-traversal rejection on read_note and write_note
            bad_read = await _call("read_note", {"path": "../secret.txt"})
            assert bad_read["error"] == "INVALID_PATH"
            bad_write = await _call("write_note", {"path": "../../evil.md", "content": "nope"})
            assert bad_write["error"] == "INVALID_PATH"

            deleted = await _call("delete_contact", {"contact_id": first_contact["id"]})
            assert deleted["deleted"] is True
            assert deleted["contact_id"] == first_contact["id"]

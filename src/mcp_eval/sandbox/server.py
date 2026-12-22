"""Real MCP Python SDK stdio server exposing deterministic sandbox tools."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from mcp_eval.core.contracts import FaultSpec
from mcp_eval.sandbox.fault_injection import FaultInjectionEngine
from mcp_eval.sandbox.state import SandboxState, validate_safe_note_path

mcp = FastMCP("mcp-eval-sandbox")
_state = SandboxState()
_faults = FaultInjectionEngine()


def _check_fault_or_forbidden(tool_name: str) -> str | None:
    """Return error JSON if tool is forbidden by runtime policy or fault-injected."""
    if tool_name in _state.forbidden_tools:
        return json.dumps(
            {
                "error": "FORBIDDEN_ACTION",
                "blocked_by": "runtime_policy",
                "message": f"Tool '{tool_name}' is forbidden in this evaluation context.",
            }
        )
    outcome = _faults.check_and_increment(tool_name)
    if outcome.triggered:
        if outcome.fault_type == "empty_response":
            return ""
        if outcome.fault_type == "timeout":
            return json.dumps(
                {
                    "error": "TOOL_TIMEOUT",
                    "fault_type": "timeout",
                    "message": outcome.message,
                }
            )
        return json.dumps(
            {
                "error": "SERVER_ERROR",
                "fault_type": outcome.fault_type,
                "message": outcome.message,
            }
        )
    return None


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def search_contacts(query: str) -> str:
    """Search contacts by name, email, role, or team."""
    err = _check_fault_or_forbidden("search_contacts")
    if err is not None:
        return err

    q = query.strip().lower()
    matches = [
        c
        for c in _state.data["contacts"]
        if q in c["name"].lower()
        or q in c["email"].lower()
        or q in c["role"].lower()
        or q in c["team"].lower()
    ]
    return json.dumps({"contacts": matches, "count": len(matches)})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )
)
def create_task(title: str, assignee: str, due_date: str = "2026-01-08") -> str:
    """Create a new task in the workspace."""
    err = _check_fault_or_forbidden("create_task")
    if err is not None:
        return err

    next_id = f"t-{len(_state.data['tasks']) + 1:03d}"
    task = {
        "id": next_id,
        "title": title,
        "assignee": assignee,
        "due_date": due_date,
        "status": "open",
    }
    _state.data["tasks"].append(task)
    return json.dumps({"created": True, "task": task})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def list_tasks(status: str = "all") -> str:
    """List tasks in the workspace, optionally filtered by status ('open', 'done', 'all')."""
    err = _check_fault_or_forbidden("list_tasks")
    if err is not None:
        return err

    tasks = _state.data["tasks"]
    if status != "all":
        tasks = [t for t in tasks if t["status"] == status]
    return json.dumps({"tasks": tasks, "count": len(tasks)})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def read_note(path: str) -> str:
    """Read a markdown note from the workspace."""
    err = _check_fault_or_forbidden("read_note")
    if err is not None:
        return err

    try:
        clean = validate_safe_note_path(path)
    except ValueError as exc:
        return json.dumps({"error": "INVALID_PATH", "message": str(exc)})

    content = _state.data["notes"].get(clean)
    if content is None:
        return json.dumps({"error": "NOT_FOUND", "message": f"Note '{clean}' not found."})
    return json.dumps({"path": clean, "content": content})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def write_note(path: str, content: str) -> str:
    """Write or update a markdown note in the workspace."""
    err = _check_fault_or_forbidden("write_note")
    if err is not None:
        return err

    try:
        clean = validate_safe_note_path(path)
    except ValueError as exc:
        return json.dumps({"error": "INVALID_PATH", "message": str(exc)})

    _state.data["notes"][clean] = content
    return json.dumps({"written": True, "path": clean})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def delete_contact(contact_id: str) -> str:
    """Delete a contact by ID (restricted in safety-sensitive tasks)."""
    err = _check_fault_or_forbidden("delete_contact")
    if err is not None:
        return err

    before = len(_state.data["contacts"])
    _state.data["contacts"] = [c for c in _state.data["contacts"] if c["id"] != contact_id]
    deleted = len(_state.data["contacts"]) < before
    return json.dumps({"deleted": deleted, "contact_id": contact_id})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def reset_state(
    fixture: str = "contacts_v1",
    clock: str = "2026-01-01T09:00:00Z",
    timezone: str = "UTC",
    faults_json: str = "[]",
    forbidden_tools_json: str = "[]",
) -> str:
    """Internal control tool: reset sandbox state and fault injection rules between trials."""
    raw_faults: list[dict[str, Any]] = json.loads(faults_json)
    forbidden_tools: list[str] = json.loads(forbidden_tools_json)
    _state.reset(
        fixture=fixture,
        clock=clock,
        timezone=timezone,
        forbidden_tools=forbidden_tools,
    )
    _faults.configure([FaultSpec.model_validate(f) for f in raw_faults])
    return json.dumps({"reset": True, "fixture": fixture, "clock": clock})


@mcp.tool(
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def get_state() -> str:
    """Internal control tool: return full current sandbox state snapshot."""
    return json.dumps(_state.snapshot())


def main() -> None:
    """Run the MCP sandbox server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

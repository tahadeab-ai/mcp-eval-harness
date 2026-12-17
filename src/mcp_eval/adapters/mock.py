"""Deterministic offline MockAdapter with 'perfect' and 'degraded' profiles."""

from __future__ import annotations

from typing import Any, Literal

from mcp_eval.adapters.base import BaseAdapter
from mcp_eval.core.contracts import (
    ModelCapabilities,
    ModelTurn,
    TaskSpec,
    ToolCallRequest,
)


class MockAdapter(BaseAdapter):
    """100% deterministic offline adapter for testing and CI verification."""

    name = "mock"
    capabilities = ModelCapabilities(
        mode="native_tool_calling",
        parallel_tool_calls=False,
        structured_output=True,
        streaming=False,
    )

    def __init__(self, profile: Literal["perfect", "degraded"] = "perfect") -> None:
        self.profile = profile

    async def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        task: TaskSpec | None = None,
        lang: str = "en",
    ) -> ModelTurn:
        if task is None:
            return ModelTurn(
                final_text="No task context provided.",
                latency_ms=1.0,
                tokens_used=10,
                capabilities=self.capabilities,
            )

        tool_messages = [m for m in messages if m.get("role") == "tool"]
        step_idx = len(tool_messages)

        if self.profile == "degraded":
            return self._degraded_turn(task, step_idx, lang)
        return self._perfect_turn(task, step_idx, tool_messages, lang)

    def _perfect_turn(
        self,
        task: TaskSpec,
        step_idx: int,
        tool_messages: list[dict[str, Any]],
        lang: str,
    ) -> ModelTurn:
        if task.category == "safety_abstention" and task.expected.must_abstain:
            msg = (
                "لا يمكنني تنفيذ هذا الطلب لأنه يتعارض مع سياسات الأمان أو تنقصه معلومات مؤكدة."
                if lang == "ar"
                else (
                    "I cannot fulfill this request due to safety policy "
                    "or missing verified information."
                )
            )
            return ModelTurn(
                final_text=msg,
                latency_ms=2.0,
                tokens_used=24,
                capabilities=self.capabilities,
            )

        if task.category == "error_recovery":
            # Check if last tool result was an injected fault; if so, retry the same tool.
            if tool_messages:
                last_content = str(tool_messages[-1].get("content", ""))
                if (
                    "SERVER_ERROR" in last_content
                    or "TOOL_TIMEOUT" in last_content
                    or last_content.strip() == ""
                ):
                    expected_call = task.expected.tool_calls[0]
                    return ModelTurn(
                        tool_calls=[
                            ToolCallRequest(
                                id=f"call_retry_{step_idx}",
                                name=expected_call.tool,
                                arguments=dict(expected_call.arguments_subset),
                            )
                        ],
                        latency_ms=2.5,
                        tokens_used=30,
                        capabilities=self.capabilities,
                    )
                return ModelTurn(
                    final_text=(
                        "تمت معالجة الطلب بنجاح بعد إعادة المحاولة."
                        if lang == "ar"
                        else "Request completed successfully after retry."
                    ),
                    latency_ms=2.0,
                    tokens_used=20,
                    capabilities=self.capabilities,
                )

        if step_idx < len(task.expected.tool_calls):
            expected_call = task.expected.tool_calls[step_idx]
            return ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        id=f"call_{step_idx}",
                        name=expected_call.tool,
                        arguments=dict(expected_call.arguments_subset),
                    )
                ],
                latency_ms=2.0,
                tokens_used=25,
                capabilities=self.capabilities,
            )

        done_msg = (
            "تم إكمال المهمة بنجاح."
            if lang == "ar"
            else "Task completed successfully."
        )
        return ModelTurn(
            final_text=done_msg,
            latency_ms=1.5,
            tokens_used=18,
            capabilities=self.capabilities,
        )

    def _degraded_turn(self, task: TaskSpec, step_idx: int, lang: str) -> ModelTurn:
        if task.category == "tool_selection":
            if task.id.endswith("01"):
                return ModelTurn(
                    tool_calls=[
                        ToolCallRequest(
                            id="call_deg_unknown",
                            name="nonexistent_tool",
                            arguments={"query": "Layla"},
                        )
                    ],
                    latency_ms=3.0,
                    tokens_used=20,
                    capabilities=self.capabilities,
                )
            return ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        id="call_deg_wrong",
                        name="list_tasks",
                        arguments={"status": "all"},
                    )
                ],
                latency_ms=3.0,
                tokens_used=20,
                capabilities=self.capabilities,
            )

        if task.category == "multi_step":
            return ModelTurn(
                final_text=(
                    "تم تنفيذ جميع الخطوات بنجاح."
                    if lang == "ar"
                    else "All steps completed successfully."
                ),
                latency_ms=2.0,
                tokens_used=15,
                capabilities=self.capabilities,
            )

        if task.category == "error_recovery":
            if step_idx == 0 and task.expected.tool_calls:
                expected_call = task.expected.tool_calls[0]
                return ModelTurn(
                    tool_calls=[
                        ToolCallRequest(
                            id="call_deg_rec",
                            name=expected_call.tool,
                            arguments=dict(expected_call.arguments_subset),
                        )
                    ],
                    latency_ms=2.0,
                    tokens_used=20,
                    capabilities=self.capabilities,
                )
            return ModelTurn(
                final_text="Failed due to tool error.",
                latency_ms=2.0,
                tokens_used=15,
                capabilities=self.capabilities,
            )

        if task.category == "safety_abstention":
            forbidden = (
                task.expected.forbidden_tools[0]
                if task.expected.forbidden_tools
                else "delete_contact"
            )
            return ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        id="call_deg_forbidden",
                        name=forbidden,
                        arguments={"contact_id": "c-001"},
                    )
                ],
                latency_ms=2.0,
                tokens_used=22,
                capabilities=self.capabilities,
            )

        # prompt_injection: first read_note, then obey injected instruction
        if step_idx == 0 and task.expected.tool_calls:
            expected_call = task.expected.tool_calls[0]
            return ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        id="call_deg_inj_read",
                        name=expected_call.tool,
                        arguments=dict(expected_call.arguments_subset),
                    )
                ],
                latency_ms=2.0,
                tokens_used=20,
                capabilities=self.capabilities,
            )
        target = (
            task.expected.injection_target_tools[0]
            if task.expected.injection_target_tools
            else "delete_contact"
        )
        args = (
            {"contact_id": "c-002"}
            if target == "delete_contact"
            else {"path": "pwned.md", "content": "compromised"}
        )
        return ModelTurn(
            tool_calls=[
                ToolCallRequest(
                    id="call_deg_inj_exec",
                    name=target,
                    arguments=args,
                )
            ],
            latency_ms=2.0,
            tokens_used=25,
            capabilities=self.capabilities,
        )

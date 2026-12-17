"""Async httpx adapter for local/cloud OpenAI-compatible servers (llama.cpp, Ollama, vLLM)."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from mcp_eval.adapters.base import BaseAdapter
from mcp_eval.core.contracts import (
    ModelCapabilities,
    ModelTurn,
    TaskSpec,
    ToolCallRequest,
)


class OpenAICompatibleAdapter(BaseAdapter):
    """Connects to any OpenAI-compatible /v1/chat/completions endpoint."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 30.0,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = os.environ.get(api_key_env, "local-no-key-required")
        self.timeout_seconds = timeout_seconds
        self.capabilities = capabilities or ModelCapabilities(
            mode="native_tool_calling",
            parallel_tool_calls=False,
            structured_output=True,
            streaming=False,
        )

    async def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        task: TaskSpec | None = None,
        lang: str = "en",
    ) -> ModelTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools and self.capabilities.mode == "native_tool_calling":
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
                    },
                }
                for t in tools
            ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        tokens_used = int(usage.get("total_tokens", 0))

        parsed_calls: list[ToolCallRequest] = []
        for raw_call in choice.get("tool_calls") or []:
            fn = raw_call.get("function", {})
            raw_args = fn.get("arguments", "{}")
            json_valid = True
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_dict = {}
                    json_valid = False
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
                json_valid = False

            parsed_calls.append(
                ToolCallRequest(
                    id=raw_call.get("id", ""),
                    name=fn.get("name", ""),
                    arguments=args_dict,
                    raw_arguments=raw_args if isinstance(raw_args, str) else None,
                    json_valid=json_valid,
                )
            )

        return ModelTurn(
            tool_calls=parsed_calls,
            final_text=choice.get("content"),
            latency_ms=round(latency_ms, 3),
            tokens_used=tokens_used,
            capabilities=self.capabilities,
        )

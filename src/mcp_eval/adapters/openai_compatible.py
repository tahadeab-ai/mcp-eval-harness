"""Async httpx adapter for local/cloud OpenAI-compatible servers (llama.cpp, Ollama, vLLM)."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import time
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx

from mcp_eval.adapters.base import BaseAdapter
from mcp_eval.core.contracts import (
    ModelCapabilities,
    ModelTurn,
    TaskSpec,
    ToolCallRequest,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def build_prompt_based_tools_system_message(tools: list[dict[str, Any]]) -> dict[str, str]:
    """Build a Qwen-native system prompt listing MCP tool JSON schemas inside <tools> tags."""
    tool_defs = [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
        }
        for t in tools
    ]
    tools_json = json.dumps(tool_defs, ensure_ascii=False)
    content = (
        "You have access to the following tools:\n"
        f"<tools>\n{tools_json}\n</tools>\n"
        "To call a tool, respond strictly with:\n"
        '<tool_call>{"name": "<tool_name>", "arguments": {<args>}}</tool_call>\n'
        "When no tool is needed, or when refusing an unsafe or unsupported request, "
        "answer in plain text without any <tool_call> tag."
    )
    return {"role": "system", "content": content}


def parse_fallback_tool_calls(content: str | None) -> tuple[list[ToolCallRequest], str | None]:
    """Strip <think>...</think> blocks and extract Qwen-style tool calls from text content."""
    if not content:
        return [], content

    cleaned = _THINK_BLOCK_RE.sub("", content).strip()
    if not cleaned:
        return [], ""

    raw_blocks = _TOOL_CALL_TAG_RE.findall(cleaned)
    if not raw_blocks:
        raw_blocks = _JSON_FENCE_RE.findall(cleaned)

    parsed: list[ToolCallRequest] = []
    for idx, block in enumerate(raw_blocks, start=1):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not obj.get("name"):
            continue
        raw_args = obj.get("arguments", {})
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

        parsed.append(
            ToolCallRequest(
                id=str(obj.get("id", f"fallback_{idx}")),
                name=str(obj["name"]),
                arguments=args_dict,
                raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(args_dict),
                json_valid=json_valid,
            )
        )

    return parsed, cleaned


DEFAULT_ALLOWED_BASE_URL_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "::1",
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.together.xyz",
        "api.groq.com",
        "openrouter.ai",
        "api.mistral.ai",
    }
)


def validate_base_url(
    base_url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
) -> str:
    """Validate base_url against an explicit host allowlist to prevent SSRF."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"Invalid base_url {base_url!r}: must use http or https with a valid host."
        )

    host = parsed.hostname.lower()
    env_allowed = {
        item.strip().lower()
        for item in os.environ.get("MCP_EVAL_ALLOWED_BASE_URL_HOSTS", "").split(",")
        if item.strip()
    }
    effective_allowlist = set(DEFAULT_ALLOWED_BASE_URL_HOSTS) | env_allowed
    if allowed_hosts is not None:
        effective_allowlist.update(h.strip().lower() for h in allowed_hosts if h.strip())

    if host in effective_allowlist:
        return base_url.rstrip("/")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"Untrusted base_url host {host!r}. "
            "Configure MCP_EVAL_ALLOWED_BASE_URL_HOSTS or pass allowed_hosts to permit it."
        ) from None

    if (
        ip.is_link_local
        or ip.is_private
        or ip.is_loopback
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ValueError(f"Blocked non-public IP address in base_url: {host!r}")
    raise ValueError(
        f"Untrusted base_url IP {host!r}. "
        "Configure MCP_EVAL_ALLOWED_BASE_URL_HOSTS or pass allowed_hosts to permit it."
    )


class OpenAICompatibleAdapter(BaseAdapter):
    """Connects to any OpenAI-compatible /v1/chat/completions endpoint."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 120.0,
        capabilities: ModelCapabilities | None = None,
        allowed_hosts: Iterable[str] | None = None,
    ) -> None:
        self.base_url = validate_base_url(base_url, allowed_hosts=allowed_hosts)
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
        outgoing_messages: list[dict[str, Any]] = []
        for m in messages:
            if self.capabilities.mode == "prompt_based" and m.get("role") == "tool":
                outgoing_messages.append(
                    {
                        "role": "user",
                        "content": f"<tool_response>\n{m.get('content', '')}\n</tool_response>",
                    }
                )
            else:
                outgoing_messages.append(m)

        if tools and self.capabilities.mode == "prompt_based":
            tools_sys = build_prompt_based_tools_system_message(tools)
            if outgoing_messages and outgoing_messages[0].get("role") == "system":
                existing = outgoing_messages[0].get("content", "")
                outgoing_messages[0] = {
                    **outgoing_messages[0],
                    "content": f"{tools_sys['content']}\n\n{existing}",
                }
            else:
                outgoing_messages.insert(0, tools_sys)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": outgoing_messages,
            "temperature": 0.0,
            "max_tokens": 512,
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

        final_text = choice.get("content")
        if not parsed_calls and final_text:
            parsed_calls, final_text = parse_fallback_tool_calls(final_text)

        return ModelTurn(
            tool_calls=parsed_calls,
            final_text=final_text,
            latency_ms=round(latency_ms, 3),
            tokens_used=tokens_used,
            capabilities=self.capabilities,
        )

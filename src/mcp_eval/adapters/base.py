"""Base adapter interface for model turns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mcp_eval.core.contracts import ModelCapabilities, ModelTurn, TaskSpec


class BaseAdapter(ABC):
    """Abstract base class for model adapters."""

    name: str = "base"
    capabilities: ModelCapabilities = ModelCapabilities()

    @abstractmethod
    async def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        task: TaskSpec | None = None,
        lang: str = "en",
    ) -> ModelTurn:
        """Generate a single model turn given conversation history and MCP tool schemas."""

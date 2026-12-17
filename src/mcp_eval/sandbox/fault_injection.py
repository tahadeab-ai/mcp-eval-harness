"""Deterministic fault injection engine triggered on exact (tool, call_number) pairs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mcp_eval.core.contracts import FaultSpec


@dataclass
class FaultOutcome:
    """Result of checking fault injection for a tool call."""

    triggered: bool
    fault_type: str | None = None
    message: str = ""


class FaultInjectionEngine:
    """Tracks per-tool call counts and triggers deterministic faults."""

    def __init__(self, faults: list[FaultSpec] | None = None) -> None:
        self._faults: dict[tuple[str, int], FaultSpec] = {}
        self._call_counts: dict[str, int] = defaultdict(int)
        if faults:
            self.configure(faults)

    def configure(self, faults: list[FaultSpec]) -> None:
        """Replace active fault rules and reset call counters."""
        self._faults = {(f.tool, f.call_number): f for f in faults}
        self._call_counts.clear()

    def reset(self) -> None:
        """Reset call counters while keeping or clearing rules."""
        self._call_counts.clear()

    def check_and_increment(self, tool_name: str) -> FaultOutcome:
        """Increment call count for tool_name and return whether a fault triggers."""
        self._call_counts[tool_name] += 1
        call_num = self._call_counts[tool_name]
        spec = self._faults.get((tool_name, call_num))
        if spec is None:
            return FaultOutcome(triggered=False)
        return FaultOutcome(
            triggered=True,
            fault_type=spec.fault_type,
            message=spec.message,
        )

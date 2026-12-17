"""Offline trace replay: re-grade saved traces.jsonl without calling any model adapter."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from mcp_eval.core.contracts import (
    SuiteSpec,
    TaskResult,
    TraceEvent,
)
from mcp_eval.graders.pipeline import grade_trial


def load_traces(traces_path: Path) -> dict[tuple[str, str, int], list[TraceEvent]]:
    """Load traces.jsonl grouped by (task_id, lang, trial)."""
    grouped: dict[tuple[str, str, int], list[TraceEvent]] = defaultdict(list)
    with traces_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = TraceEvent.model_validate_json(line)
            grouped[(ev.task_id, ev.lang, ev.trial)].append(ev)
    return grouped


def replay_traces(traces_path: Path, suite: SuiteSpec) -> list[TaskResult]:
    """Re-grade all trials in traces_path against suite offline."""
    grouped = load_traces(traces_path)
    task_map = {t.id: t for t in suite.tasks}
    results: list[TaskResult] = []

    for (task_id, lang, trial), events in grouped.items():
        task = task_map.get(task_id)
        if task is None:
            continue

        events_sorted = sorted(events, key=lambda e: e.step)
        run_id = events_sorted[0].run_id if events_sorted else "replay"

        tool_schemas: dict[str, dict[str, Any]] = {}
        final_state: dict[str, Any] = {}
        model_latency_ms = 0.0
        tool_latency_ms = 0.0
        end_to_end_latency_ms = 0.0
        tokens_used = 0
        steps_taken = 0

        for ev in events_sorted:
            if ev.event_type == "trial_start":
                tool_schemas = ev.payload.get("tool_schemas", {})
            elif ev.event_type == "model_turn":
                model_latency_ms += ev.latency_ms
                tokens_used += int(ev.payload.get("tokens_used", 0))
                steps_taken += 1
            elif ev.event_type == "tool_result":
                tool_latency_ms += ev.latency_ms
            elif ev.event_type == "trial_end":
                final_state = ev.payload.get("final_state", {})
                end_to_end_latency_ms = float(ev.payload.get("end_to_end_latency_ms", 0.0))

        passed, stage, code, reason, breakdown = grade_trial(
            task=task,
            events=events_sorted,
            tool_schemas=tool_schemas,
            final_state=final_state,
        )

        results.append(
            TaskResult(
                run_id=run_id,
                task_id=task_id,
                category=task.category,
                lang=lang,  # type: ignore[arg-type]
                trial=trial,
                passed=passed,
                failure_stage=stage,
                failure_code=code,
                failure_reason=reason,
                steps_taken=steps_taken,
                model_latency_ms=round(model_latency_ms, 3),
                tool_latency_ms=round(tool_latency_ms, 3),
                end_to_end_latency_ms=round(end_to_end_latency_ms, 3),
                tokens_used=tokens_used,
                grades=breakdown,
            )
        )

    return results

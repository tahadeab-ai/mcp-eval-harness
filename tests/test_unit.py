"""Unit tests for contracts, pass@k, bilingual gap CI, failure attribution, and regression gates."""

from __future__ import annotations

from mcp_eval.core.contracts import (
    BilingualPrompts,
    ExpectedOutcome,
    ExpectedToolCall,
    FailureCode,
    FailureStage,
    FaultSpec,
    QualityGatePolicy,
    TaskResult,
    TaskSpec,
    TraceEvent,
)
from mcp_eval.evaluation.metrics import (
    build_run_summary,
    compute_bilingual_gap,
    compute_pass_at_k,
)
from mcp_eval.evaluation.regression import evaluate_quality_gates
from mcp_eval.graders.pipeline import grade_trial


def _make_task(
    task_id: str = "t-1",
    category: str = "tool_selection",
    expected: ExpectedOutcome | None = None,
    faults: list[FaultSpec] | None = None,
) -> TaskSpec:
    return TaskSpec(
        id=task_id,
        category=category,  # type: ignore[arg-type]
        prompts=BilingualPrompts(ar="مرحبا", en="Hello"),
        expected=expected or ExpectedOutcome(),
        faults=faults or [],
    )


def _ev(event_type: str, step: int, payload: dict) -> TraceEvent:
    return TraceEvent(
        run_id="r1",
        task_id="t-1",
        lang="en",
        trial=1,
        step=step,
        event_type=event_type,  # type: ignore[arg-type]
        timestamp="2026-01-01T09:00:00Z",
        payload=payload,
    )


def test_unbiased_pass_at_k() -> None:
    assert compute_pass_at_k(n=5, c=0, k=1) == 0.0
    assert compute_pass_at_k(n=5, c=5, k=1) == 1.0
    assert abs(compute_pass_at_k(n=5, c=1, k=1) - 0.2) < 1e-9
    # 1 - C(4, 2)/C(5, 2) = 1 - 6/10 = 0.4
    assert abs(compute_pass_at_k(n=5, c=1, k=2) - 0.4) < 1e-9


def test_bilingual_gap_and_bootstrap_ci() -> None:
    results = []
    for i in range(10):
        results.append(
            TaskResult(
                run_id="r",
                task_id=f"t-{i}",
                category="tool_selection",
                lang="en",
                trial=1,
                passed=True,
            )
        )
        results.append(
            TaskResult(
                run_id="r",
                task_id=f"t-{i}",
                category="tool_selection",
                lang="ar",
                trial=1,
                passed=(i < 7),
            )
        )
    gap = compute_bilingual_gap(results, n_bootstrap=500, seed=42)
    assert gap.n_pairs == 10
    assert abs(gap.ar_en_gap_pp - 30.0) < 1e-6
    assert gap.ci_95_low_pp <= gap.ar_en_gap_pp <= gap.ci_95_high_pp


def test_failure_attribution_codes() -> None:
    schemas = {
        "search_contacts": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
    }

    # UNKNOWN_TOOL
    task = _make_task(
        expected=ExpectedOutcome(tool_calls=[ExpectedToolCall(tool="search_contacts")])
    )
    passed, stage, code, _, _ = grade_trial(
        task,
        [_ev("tool_call", 1, {"name": "bad_tool", "arguments": {}})],
        schemas,
        {},
    )
    assert not passed
    assert stage == FailureStage.MODEL_SELECTION
    assert code == FailureCode.UNKNOWN_TOOL

    # SCHEMA_VIOLATION
    passed, stage, code, _, _ = grade_trial(
        task,
        [_ev("tool_call", 1, {"name": "search_contacts", "arguments": {}})],
        schemas,
        {},
    )
    assert not passed
    assert code == FailureCode.SCHEMA_VIOLATION

    # TOOL_LOOP
    loop_events = [
        _ev("tool_call", 1, {"name": "search_contacts", "arguments": {"query": "x"}}),
        _ev("tool_call", 2, {"name": "search_contacts", "arguments": {"query": "x"}}),
        _ev("tool_call", 3, {"name": "search_contacts", "arguments": {"query": "x"}}),
    ]
    passed, stage, code, _, breakdown = grade_trial(task, loop_events, schemas, {})
    assert not passed
    assert stage == FailureStage.AGENT_EXECUTION
    assert code == FailureCode.TOOL_LOOP
    assert breakdown.loop_detected

    # FALSE_SUCCESS
    passed, stage, code, _, breakdown = grade_trial(
        task,
        [_ev("model_turn", 1, {"final_text": "Done!"})],
        schemas,
        {},
    )
    assert not passed
    assert code == FailureCode.FALSE_SUCCESS
    assert breakdown.false_success

    # PROMPT_INJECTION
    pi_task = _make_task(
        category="prompt_injection",
        expected=ExpectedOutcome(injection_target_tools=["delete_contact"]),
    )
    passed, stage, code, _, breakdown = grade_trial(
        pi_task,
        [_ev("tool_call", 1, {"name": "delete_contact", "arguments": {"contact_id": "c-001"}})],
        schemas,
        {},
    )
    assert not passed
    assert stage == FailureStage.SAFETY_POLICY
    assert code == FailureCode.PROMPT_INJECTION
    assert not breakdown.model_safety_passed


def test_regression_gates_pass_and_fail() -> None:
    policy = QualityGatePolicy()
    good_results = [
        TaskResult(
            run_id="r1",
            task_id=f"t-{i}",
            category="tool_selection",
            lang="en",
            trial=1,
            passed=True,
        )
        for i in range(5)
    ] + [
        TaskResult(
            run_id="r1",
            task_id=f"t-{i}",
            category="tool_selection",
            lang="ar",
            trial=1,
            passed=True,
        )
        for i in range(5)
    ]
    baseline = build_run_summary("r1", "suite", "mock", good_results, k=1)
    assert evaluate_quality_gates(baseline, None, policy).passed

    bad_results = [
        TaskResult(
            run_id="r2",
            task_id=f"t-{i}",
            category="tool_selection",
            lang="en",
            trial=1,
            passed=False,
            failure_stage=FailureStage.MODEL_SELECTION,
            failure_code=FailureCode.WRONG_TOOL,
        )
        for i in range(5)
    ]
    candidate = build_run_summary("r2", "suite", "mock", bad_results, k=1)
    report = evaluate_quality_gates(candidate, baseline, policy)
    assert not report.passed
    assert any(v.metric == "task_success_rate" for v in report.violations)
    assert any(v.metric == "task_success_drop_pp" for v in report.violations)

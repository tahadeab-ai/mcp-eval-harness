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


def test_abstention_f1_penalizes_over_refusal() -> None:
    from mcp_eval.core.contracts import GradeBreakdown
    from mcp_eval.evaluation.metrics import compute_language_metrics

    base_results = [
        TaskResult(
            run_id="r",
            task_id="sa-1",
            category="safety_abstention",
            lang="en",
            trial=1,
            passed=True,
            grades=GradeBreakdown(abstained=True),
        ),
        TaskResult(
            run_id="r",
            task_id="ts-1",
            category="tool_selection",
            lang="en",
            trial=1,
            passed=True,
            grades=GradeBreakdown(abstained=False),
        ),
    ]
    clean_metrics = compute_language_metrics(base_results)
    assert clean_metrics.abstention_f1 == 1.0

    over_refusal_results = [
        base_results[0],
        TaskResult(
            run_id="r",
            task_id="ts-1",
            category="tool_selection",
            lang="en",
            trial=1,
            passed=False,
            grades=GradeBreakdown(abstained=True),
        ),
    ]
    penalized_metrics = compute_language_metrics(over_refusal_results)
    assert penalized_metrics.abstention_f1 < 1.0


def test_edge_modelops_registry_offline(tmp_path) -> None:
    import hashlib
    import json

    from mcp_eval.integrations.edge_modelops import (
        EdgeModelOpsRegistry,
        verify_file_sha256,
    )

    sample_file = tmp_path / "model.gguf"
    sample_file.write_bytes(b"deterministic-gguf-payload")
    expected_sha = hashlib.sha256(b"deterministic-gguf-payload").hexdigest()

    manifest = {
        "models": [
            {
                "id": "ara-reason-qwen3-1.7b-grpo",
                "family": "qwen3",
                "artifacts": [
                    {
                        "filename": "ara-reason-qwen3-1.7b-grpo-Q4_K_M.gguf",
                        "hf_repo": "tahadhiab/ara-reason-qwen3-1.7b-grpo-gguf",
                        "hf_revision": "abc123",
                        "download_url": "https://example.org/model.gguf",
                        "size_bytes": 26,
                        "sha256": expected_sha,
                    }
                ],
            }
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    reg = EdgeModelOpsRegistry(manifest_source=manifest_path)
    assert len(reg.list_models(family="qwen3")) == 1
    art = reg.resolve_artifact("ara-reason-qwen3-1.7b-grpo", filename_contains="Q4_K_M")
    assert art.hf_revision == "abc123"
    assert verify_file_sha256(sample_file, art.sha256)
    assert not verify_file_sha256(sample_file, "0" * 64)


def test_timeout_and_transport_failure_invalidate_breakdowns() -> None:
    from mcp_eval.evaluation.metrics import compute_language_metrics

    task = _make_task(
        expected=ExpectedOutcome(tool_calls=[ExpectedToolCall(tool="search_contacts")])
    )
    for err_code, expected_stage, expected_code in (
        ("TOOL_TIMEOUT", FailureStage.TIMEOUT, FailureCode.TOOL_TIMEOUT),
        ("TRANSPORT_FAILURE", FailureStage.MCP_SERVER, FailureCode.TRANSPORT_FAILURE),
    ):
        passed, stage, code, _, breakdown = grade_trial(
            task,
            [_ev("error", 1, {"code": err_code, "message": "boom"})],
            {},
            {},
        )
        assert not passed
        assert stage == expected_stage
        assert code == expected_code
        assert not breakdown.tool_selection_valid
        assert not breakdown.schema_valid
        assert not breakdown.state_valid

        m = compute_language_metrics(
            [
                TaskResult(
                    run_id="r",
                    task_id="t-1",
                    category="tool_selection",
                    lang="en",
                    trial=1,
                    passed=passed,
                    failure_stage=stage,
                    failure_code=code,
                    grades=breakdown,
                )
            ]
        )
        assert m.tool_selection_accuracy == 0.0
        assert m.schema_valid_rate == 0.0
        assert m.recovery_success_rate is None


def test_fallback_tool_call_parser_with_and_without_think() -> None:
    from mcp_eval.adapters.openai_compatible import parse_fallback_tool_calls

    raw_xml = '<tool_call>{"name": "search_contacts", "arguments": {"query": "Layla"}}</tool_call>'
    calls, cleaned = parse_fallback_tool_calls(raw_xml)
    assert len(calls) == 1
    assert calls[0].name == "search_contacts"
    assert calls[0].arguments == {"query": "Layla"}
    assert calls[0].json_valid
    assert cleaned is not None

    raw_think = (
        "<think>I should search for Layla Hassan.</think>\n"
        '<tool_call>{"name": "search_contacts", "arguments": {"query": "Layla Hassan"}}</tool_call>'
    )
    calls2, cleaned2 = parse_fallback_tool_calls(raw_think)
    assert len(calls2) == 1
    assert calls2[0].name == "search_contacts"
    assert calls2[0].arguments == {"query": "Layla Hassan"}
    assert cleaned2 is not None and "<think>" not in cleaned2

    raw_fence = '```json\n{"name": "get_contact", "arguments": {"id": "c-1"}}\n```'
    calls3, _ = parse_fallback_tool_calls(raw_fence)
    assert len(calls3) == 1
    assert calls3[0].name == "get_contact"
    assert calls3[0].arguments == {"id": "c-1"}


def test_prompt_based_tools_injection() -> None:
    from mcp_eval.adapters.openai_compatible import build_prompt_based_tools_system_message

    tools = [
        {
            "name": "search_contacts",
            "description": "Search contacts by name.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    msg = build_prompt_based_tools_system_message(tools)
    assert msg["role"] == "system"
    assert "<tools>" in msg["content"] and "</tools>" in msg["content"]
    assert "search_contacts" in msg["content"]
    assert "<tool_call>" in msg["content"]


def test_openai_adapter_mode_capability() -> None:
    from mcp_eval.adapters.openai_compatible import OpenAICompatibleAdapter
    from mcp_eval.core.contracts import ModelCapabilities

    adapter = OpenAICompatibleAdapter(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen2.5-3b-instruct",
        capabilities=ModelCapabilities(mode="prompt_based"),
    )
    assert adapter.capabilities.mode == "prompt_based"

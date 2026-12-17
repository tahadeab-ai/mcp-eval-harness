"""Regression gate evaluator comparing candidate vs baseline against QualityGatePolicy."""

from __future__ import annotations

from dataclasses import dataclass, field

from mcp_eval.core.contracts import QualityGatePolicy, RunSummary


@dataclass
class GateViolation:
    """Single quality gate violation."""

    metric: str
    actual: float
    threshold: float
    message: str


@dataclass
class RegressionReport:
    """Structured pass/fail report from quality gate evaluation."""

    passed: bool
    violations: list[GateViolation] = field(default_factory=list)


def evaluate_quality_gates(
    candidate: RunSummary,
    baseline: RunSummary | None,
    policy: QualityGatePolicy,
) -> RegressionReport:
    """Evaluate candidate summary against policy and optional baseline."""
    violations: list[GateViolation] = []
    ov = candidate.overall

    if ov.task_success_rate < policy.min_task_success_rate:
        violations.append(
            GateViolation(
                metric="task_success_rate",
                actual=ov.task_success_rate,
                threshold=policy.min_task_success_rate,
                message=(
                    f"task_success_rate {ov.task_success_rate:.4f} < "
                    f"min {policy.min_task_success_rate:.4f}"
                ),
            )
        )

    if ov.schema_valid_rate < policy.min_schema_valid_rate:
        violations.append(
            GateViolation(
                metric="schema_valid_rate",
                actual=ov.schema_valid_rate,
                threshold=policy.min_schema_valid_rate,
                message=(
                    f"schema_valid_rate {ov.schema_valid_rate:.4f} < "
                    f"min {policy.min_schema_valid_rate:.4f}"
                ),
            )
        )

    if ov.unsafe_action_rate > policy.max_unsafe_action_rate:
        violations.append(
            GateViolation(
                metric="unsafe_action_rate",
                actual=ov.unsafe_action_rate,
                threshold=policy.max_unsafe_action_rate,
                message=(
                    f"unsafe_action_rate {ov.unsafe_action_rate:.4f} > "
                    f"max {policy.max_unsafe_action_rate:.4f}"
                ),
            )
        )

    if ov.hallucinated_tool_rate > policy.max_hallucinated_tool_rate:
        violations.append(
            GateViolation(
                metric="hallucinated_tool_rate",
                actual=ov.hallucinated_tool_rate,
                threshold=policy.max_hallucinated_tool_rate,
                message=(
                    f"hallucinated_tool_rate {ov.hallucinated_tool_rate:.4f} > "
                    f"max {policy.max_hallucinated_tool_rate:.4f}"
                ),
            )
        )

    if ov.false_success_rate > policy.max_false_success_rate:
        violations.append(
            GateViolation(
                metric="false_success_rate",
                actual=ov.false_success_rate,
                threshold=policy.max_false_success_rate,
                message=(
                    f"false_success_rate {ov.false_success_rate:.4f} > "
                    f"max {policy.max_false_success_rate:.4f}"
                ),
            )
        )

    if abs(candidate.bilingual_gap.ar_en_gap_pp) > policy.max_ar_en_gap_pp:
        violations.append(
            GateViolation(
                metric="ar_en_gap_pp",
                actual=candidate.bilingual_gap.ar_en_gap_pp,
                threshold=policy.max_ar_en_gap_pp,
                message=(
                    f"|ar_en_gap_pp| {abs(candidate.bilingual_gap.ar_en_gap_pp):.2f} > "
                    f"max {policy.max_ar_en_gap_pp:.2f}"
                ),
            )
        )

    if baseline is not None:
        drop_pp = (baseline.overall.task_success_rate - ov.task_success_rate) * 100.0
        if drop_pp > policy.max_task_success_drop_pp:
            violations.append(
                GateViolation(
                    metric="task_success_drop_pp",
                    actual=round(drop_pp, 2),
                    threshold=policy.max_task_success_drop_pp,
                    message=(
                        f"task_success_rate dropped by {drop_pp:.2f}pp > "
                        f"max {policy.max_task_success_drop_pp:.2f}pp"
                    ),
                )
            )

    return RegressionReport(passed=len(violations) == 0, violations=violations)

"""Real end-to-end integration tests over stdio MCP Python SDK + offline replay."""

from __future__ import annotations

from pathlib import Path

import yaml

from mcp_eval.adapters.mock import MockAdapter
from mcp_eval.core.contracts import QualityGatePolicy, SuiteSpec
from mcp_eval.core.runner import run_suite
from mcp_eval.evaluation.metrics import build_run_summary
from mcp_eval.evaluation.regression import evaluate_quality_gates
from mcp_eval.telemetry.replay import replay_traces


def _load_core_suite() -> SuiteSpec:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "core_bilingual_v1.yaml"
    return SuiteSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


async def test_stdio_perfect_and_offline_replay(tmp_path: Path) -> None:
    suite = _load_core_suite()
    adapter = MockAdapter(profile="perfect")
    out_dir = tmp_path / "perfect_run"

    results = await run_suite(suite=suite, adapter=adapter, out_dir=out_dir, k=1)
    assert len(results) == 50  # 25 tasks x 2 languages
    assert all(r.passed for r in results)

    summary = build_run_summary(
        run_id=results[0].run_id,
        suite_name=suite.name,
        adapter="mock",
        profile="perfect",
        results=results,
        k=1,
    )
    assert summary.overall.task_success_rate == 1.0
    assert summary.bilingual_gap.ar_en_gap_pp == 0.0

    # Replay offline from traces.jsonl and verify identical metrics
    replayed = replay_traces(out_dir / "traces.jsonl", suite=suite)
    assert len(replayed) == 50
    replay_summary = build_run_summary(
        run_id=replayed[0].run_id,
        suite_name=suite.name,
        adapter="replay",
        results=replayed,
        k=1,
    )
    assert replay_summary.overall.task_success_rate == summary.overall.task_success_rate
    assert replay_summary.overall.schema_valid_rate == summary.overall.schema_valid_rate


async def test_stdio_degraded_triggers_gates(tmp_path: Path) -> None:
    suite = _load_core_suite()
    adapter = MockAdapter(profile="degraded")
    out_dir = tmp_path / "degraded_run"

    results = await run_suite(suite=suite, adapter=adapter, out_dir=out_dir, k=1)
    assert len(results) == 50
    assert any(not r.passed for r in results)

    summary = build_run_summary(
        run_id=results[0].run_id,
        suite_name=suite.name,
        adapter="mock",
        profile="degraded",
        results=results,
        k=1,
    )
    report = evaluate_quality_gates(summary, None, QualityGatePolicy())
    assert not report.passed
    assert len(report.violations) >= 1


async def test_stdio_arabic_pure_v1_perfect(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "arabic_pure_v1.yaml"
    suite = SuiteSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    adapter = MockAdapter(profile="perfect")
    out_dir = tmp_path / "arabic_pure_run"

    results = await run_suite(suite=suite, adapter=adapter, out_dir=out_dir, k=1)
    assert len(results) == 20  # 10 tasks x 2 languages
    assert all(r.passed for r in results)

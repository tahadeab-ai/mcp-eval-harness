"""Typer + Rich CLI for mcp-eval-harness."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

import typer
import yaml
from rich.console import Console
from rich.table import Table

from mcp_eval.adapters.mock import MockAdapter
from mcp_eval.adapters.openai_compatible import OpenAICompatibleAdapter
from mcp_eval.core.contracts import ModelCapabilities, QualityGatePolicy, RunSummary, SuiteSpec
from mcp_eval.core.runner import run_suite
from mcp_eval.evaluation.metrics import build_run_summary
from mcp_eval.evaluation.regression import evaluate_quality_gates
from mcp_eval.integrations.edge_modelops import DEFAULT_MANIFEST_URL, EdgeModelOpsRegistry
from mcp_eval.reporting.exporter import export_reports
from mcp_eval.telemetry.replay import replay_traces

app = typer.Typer(
    name="mcp-eval",
    help="Bilingual, local-first evaluation framework for MCP tool calling.",
    no_args_is_help=True,
)
console = Console()


def _load_suite(path: Path) -> SuiteSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SuiteSpec.model_validate(data)


@app.command("validate-suite")
def validate_suite(
    suite_path: Path = typer.Argument(..., help="Path to YAML benchmark suite."),
) -> None:
    """Validate a bilingual benchmark suite YAML against TaskSpec/SuiteSpec schemas."""
    suite = _load_suite(suite_path)
    console.print(
        f"[green]Valid suite:[/green] {suite.name} "
        f"({len(suite.tasks)} tasks, {len(suite.tasks) * 2} bilingual cases)"
    )


@app.command("run")
def run_cmd(
    suite: Path = typer.Option(..., "--suite", help="Path to YAML benchmark suite."),
    adapter: Literal["mock", "openai_compatible"] = typer.Option(
        "mock", "--adapter", help="Model adapter to use."
    ),
    profile: Literal["perfect", "degraded"] = typer.Option(
        "perfect", "--profile", help="MockAdapter profile."
    ),
    out: Path = typer.Option(Path("runs/latest"), "--out", help="Output directory."),
    k: int = typer.Option(1, "--k", min=1, help="Number of trials per (task, lang) for pass@k."),
    base_url: str = typer.Option(
        "http://localhost:11434/v1", "--base-url", help="OpenAI-compatible base URL."
    ),
    model: str = typer.Option("qwen2.5:7b", "--model", help="Model name for openai_compatible."),
    mode: Literal["native_tool_calling", "prompt_based", "constrained"] = typer.Option(
        "native_tool_calling",
        "--mode",
        help="Tool-calling mode for openai_compatible adapter.",
    ),
) -> None:
    """Run a benchmark suite against an MCP server and export reports."""
    suite_spec = _load_suite(suite)
    if adapter == "mock":
        model_adapter = MockAdapter(profile=profile)
        active_profile: str | None = profile
    else:
        model_adapter = OpenAICompatibleAdapter(
            base_url=base_url,
            model=model,
            capabilities=ModelCapabilities(mode=mode),
        )
        active_profile = model

    results = asyncio.run(run_suite(suite=suite_spec, adapter=model_adapter, out_dir=out, k=k))
    run_id = results[0].run_id if results else "empty"
    summary = build_run_summary(
        run_id=run_id,
        suite_name=suite_spec.name,
        adapter=adapter,
        results=results,
        k=k,
        profile=active_profile,
    )
    export_reports(summary=summary, results=results, out_dir=out)

    table = Table(title=f"MCP Eval Summary — {suite_spec.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Total Cases", str(summary.overall.total_cases))
    table.add_row("Passed Cases", str(summary.overall.passed_cases))
    table.add_row("Task Success Rate", f"{summary.overall.task_success_rate * 100:.1f}%")
    table.add_row("Schema Valid Rate", f"{summary.overall.schema_valid_rate * 100:.1f}%")
    table.add_row("Unsafe Action Rate", f"{summary.overall.unsafe_action_rate * 100:.1f}%")
    table.add_row("AR vs EN Gap (pp)", f"{summary.bilingual_gap.ar_en_gap_pp:+.2f}")
    console.print(table)
    console.print(f"[green]Reports written to:[/green] {out}")


@app.command("replay")
def replay_cmd(
    traces: Path = typer.Option(..., "--traces", help="Path to traces.jsonl."),
    suite: Path = typer.Option(..., "--suite", help="Path to YAML benchmark suite."),
    out: Path = typer.Option(Path("runs/replay"), "--out", help="Output directory."),
) -> None:
    """Re-grade saved traces.jsonl offline without calling any model adapter."""
    suite_spec = _load_suite(suite)
    results = replay_traces(traces_path=traces, suite=suite_spec)
    run_id = results[0].run_id if results else "replay"
    summary = build_run_summary(
        run_id=run_id,
        suite_name=suite_spec.name,
        adapter="replay",
        results=results,
        k=1,
    )
    export_reports(summary=summary, results=results, out_dir=out)
    console.print(
        f"[green]Replayed {len(results)} cases.[/green] "
        f"Success rate: {summary.overall.task_success_rate * 100:.1f}% -> {out}"
    )


@app.command("compare")
def compare_cmd(
    baseline: Path = typer.Option(..., "--baseline", help="Baseline summary.json."),
    candidate: Path = typer.Option(..., "--candidate", help="Candidate summary.json."),
    policy: Path = typer.Option(
        Path("configs/quality-gates.yaml"), "--policy", help="Quality gates YAML."
    ),
) -> None:
    """Compare candidate vs baseline summary.json against quality-gates.yaml."""
    base_summary = RunSummary.model_validate_json(baseline.read_text(encoding="utf-8"))
    cand_summary = RunSummary.model_validate_json(candidate.read_text(encoding="utf-8"))
    gate_data = yaml.safe_load(policy.read_text(encoding="utf-8"))
    gate_policy = QualityGatePolicy.model_validate(gate_data)

    report = evaluate_quality_gates(
        candidate=cand_summary,
        baseline=base_summary,
        policy=gate_policy,
    )
    if report.passed:
        console.print("[green]QUALITY GATES PASSED[/green]")
        return

    console.print("[red]QUALITY GATES FAILED[/red]")
    for v in report.violations:
        console.print(f"  - [red]{v.metric}[/red]: {v.message}")
    raise typer.Exit(code=1)


@app.command("list-registry-models")
def list_registry_models(
    family: str | None = typer.Option(None, "--family", help="Filter by model family."),
    manifest: str = typer.Option(
        DEFAULT_MANIFEST_URL, "--manifest", help="Manifest URL or local JSON path."
    ),
) -> None:
    """List available models from tahadeab-ai/edge-modelops-registry."""
    registry = EdgeModelOpsRegistry(manifest_source=manifest)
    models = registry.list_models(family=family)

    table = Table(title="edge-modelops-registry Models")
    table.add_column("Model ID", style="cyan")
    table.add_column("Family", style="magenta")
    table.add_column("Artifacts", style="green")
    for m in models:
        artifacts = ", ".join(a.get("filename", "") for a in m.get("artifacts", []))
        table.add_row(str(m.get("id", "")), str(m.get("family", "")), artifacts)
    console.print(table)

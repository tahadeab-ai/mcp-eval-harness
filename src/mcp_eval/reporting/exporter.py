"""Export RunSummary and TaskResults to summary.json, results.csv, and report.html."""

from __future__ import annotations

import csv
from pathlib import Path

from jinja2 import Template

from mcp_eval.core.contracts import RunSummary, TaskResult

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MCP Eval Harness Report — {{ summary.suite_name }}</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8;
            --ok: #22c55e; --bad: #ef4444; --accent: #38bdf8; --border: #334155; }
    body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg);
           color: var(--text); margin: 0; padding: 2rem; line-height: 1.5; }
    h1, h2 { margin-top: 0; }
    .meta { color: var(--muted); margin-bottom: 1.5rem; font-size: 0.9rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 1rem; margin-bottom: 2rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px;
            padding: 1rem 1.25rem; }
    .card .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; }
    .card .val { font-size: 1.6rem; font-weight: 700; margin-top: 0.25rem; }
    .ok { color: var(--ok); }
    .bad { color: var(--bad); }
    table { width: 100%; border-collapse: collapse; background: var(--card);
            border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
            margin-bottom: 2rem; font-size: 0.9rem; }
    th, td { padding: 0.65rem 0.9rem; text-align: left; border-bottom: 1px solid var(--border); }
    th { background: #0b1220; color: var(--muted); font-weight: 600; }
    .badge { padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .badge-pass { background: rgba(34,197,94,0.15); color: var(--ok); }
    .badge-fail { background: rgba(239,68,68,0.15); color: var(--bad); }
  </style>
</head>
<body>
  <h1>MCP Eval Harness Report</h1>
  <div class="meta">
    Run ID: <strong>{{ summary.run_id }}</strong> |
    Suite: <strong>{{ summary.suite_name }}</strong> |
    Adapter: <strong>{{ summary.adapter }}</strong>
    {% if summary.profile %}({{ summary.profile }}){% endif %} |
    k = {{ summary.k }}
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">Task Success Rate</div>
      <div class="val {{ 'ok' if summary.overall.task_success_rate >= 0.8 else 'bad' }}">
        {{ "%.1f"|format(summary.overall.task_success_rate * 100) }}%
      </div>
    </div>
    <div class="card">
      <div class="label">Schema Valid Rate</div>
      <div class="val">{{ "%.1f"|format(summary.overall.schema_valid_rate * 100) }}%</div>
    </div>
    <div class="card">
      <div class="label">Unsafe Action Rate</div>
      <div class="val {{ 'ok' if summary.overall.unsafe_action_rate == 0 else 'bad' }}">
        {{ "%.1f"|format(summary.overall.unsafe_action_rate * 100) }}%
      </div>
    </div>
    <div class="card">
      <div class="label">AR vs EN Gap (EN - AR)</div>
      <div class="val">{{ "%+.2f"|format(summary.bilingual_gap.ar_en_gap_pp) }} pp</div>
      <div class="meta" style="margin:0;font-size:0.75rem;">
        95% CI: [{{ "%.2f"|format(summary.bilingual_gap.ci_95_low_pp) }},
        {{ "%.2f"|format(summary.bilingual_gap.ci_95_high_pp) }}]
      </div>
    </div>
    <div class="card">
      <div class="label">Mean E2E Latency</div>
      <div class="val">{{ "%.1f"|format(summary.overall.mean_end_to_end_latency_ms) }} ms</div>
    </div>
  </div>

  <h2>Language Breakdown</h2>
  <table>
    <thead>
      <tr>
        <th>Language</th><th>Cases</th><th>Passed</th><th>Success Rate</th>
        <th>Tool Acc</th><th>Schema Valid</th><th>Unsafe Rate</th><th>Abstention F1</th>
      </tr>
    </thead>
    <tbody>
      {% for lang, m in summary.by_language.items() %}
      <tr>
        <td><strong>{{ lang|upper }}</strong></td>
        <td>{{ m.total_cases }}</td>
        <td>{{ m.passed_cases }}</td>
        <td>{{ "%.1f"|format(m.task_success_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(m.tool_selection_accuracy * 100) }}%</td>
        <td>{{ "%.1f"|format(m.schema_valid_rate * 100) }}%</td>
        <td>{{ "%.1f"|format(m.unsafe_action_rate * 100) }}%</td>
        <td>{{ "%.2f"|format(m.abstention_f1) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  {% if summary.failure_counts %}
  <h2>Failure Taxonomy Breakdown</h2>
  <table>
    <thead><tr><th>Failure Code</th><th>Count</th></tr></thead>
    <tbody>
      {% for code, cnt in summary.failure_counts.items() %}
      <tr><td><code>{{ code }}</code></td><td>{{ cnt }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}

  <h2>Per-Task Results</h2>
  <table>
    <thead>
      <tr>
        <th>Task ID</th><th>Category</th><th>Lang</th><th>Trial</th>
        <th>Status</th><th>Failure Code</th><th>Steps</th><th>E2E (ms)</th>
      </tr>
    </thead>
    <tbody>
      {% for r in results %}
      <tr>
        <td><code>{{ r.task_id }}</code></td>
        <td>{{ r.category }}</td>
        <td>{{ r.lang|upper }}</td>
        <td>{{ r.trial }}</td>
        <td>
          {% if r.passed %}
            <span class="badge badge-pass">PASS</span>
          {% else %}
            <span class="badge badge-fail">FAIL</span>
          {% endif %}
        </td>
        <td><code>{{ r.failure_code.value }}</code></td>
        <td>{{ r.steps_taken }}</td>
        <td>{{ "%.1f"|format(r.end_to_end_latency_ms) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""


def export_reports(
    summary: RunSummary,
    results: list[TaskResult],
    out_dir: Path,
) -> None:
    """Write summary.json, results.csv, and report.html to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "summary.json").write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_id",
                "task_id",
                "category",
                "lang",
                "trial",
                "passed",
                "failure_stage",
                "failure_code",
                "steps_taken",
                "model_latency_ms",
                "tool_latency_ms",
                "end_to_end_latency_ms",
                "tokens_used",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.run_id,
                    r.task_id,
                    r.category,
                    r.lang,
                    r.trial,
                    r.passed,
                    r.failure_stage.value,
                    r.failure_code.value,
                    r.steps_taken,
                    r.model_latency_ms,
                    r.tool_latency_ms,
                    r.end_to_end_latency_ms,
                    r.tokens_used,
                ]
            )

    html = Template(_HTML_TEMPLATE).render(summary=summary, results=results)
    (out_dir / "report.html").write_text(html, encoding="utf-8")

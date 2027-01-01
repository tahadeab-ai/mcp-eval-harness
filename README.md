# mcp-eval-harness

[![CI](https://github.com/tahadeab-ai/mcp-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/tahadeab-ai/mcp-eval-harness/actions/workflows/ci.yml)
[![Leaderboard](https://img.shields.io/badge/🤗%20Spaces-MCP%20Eval%20Leaderboard-blue)](https://huggingface.co/spaces/tahadhiab/mcp-eval-leaderboard)
[![Results Dataset](https://img.shields.io/badge/🤗%20Datasets-mcp--eval--results-yellow)](https://huggingface.co/datasets/tahadhiab/mcp-eval-results)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tahadeab-ai/mcp-eval-harness)](https://github.com/tahadeab-ai/mcp-eval-harness/releases)

A **bilingual (Arabic/English)**, **local-first**, **deterministic** evaluation framework for **Model Context Protocol (MCP)** tool calling, agent reliability, security, and reproducible LLM benchmarking.

## Architecture

```mermaid
flowchart LR
    Suite["Bilingual Suite (AR/EN YAML)"] --> Runner["Async Resumable Runner"]
    Adapter["Model Adapter (Mock / OpenAI-Compatible)"] <--> Runner
    Runner <-->|stdio / Streamable HTTP| Sandbox["MCP Sandbox Server (Python SDK)"]
    Runner --> Traces["traces.jsonl + results.jsonl"]
    Traces --> Grader["4-Layer Deterministic Grader"]
    Traces --> Replay["Offline Replay"]
    Grader --> Metrics["Metrics + Bootstrap CI"]
    Metrics --> Gates["Quality Gates & HTML Report"]
```

## CLI Quickstart

```bash
pip install -e ".[dev]"

# 1. Validate the bilingual benchmark suites (50-case core + 20-case pure-Arabic)
mcp-eval validate-suite benchmarks/core_bilingual_v1.yaml
mcp-eval validate-suite benchmarks/arabic_pure_v1.yaml

# 2. List pinned GGUF models from edge-modelops-registry
mcp-eval list-registry-models

# 2. Run offline deterministic evaluation
mcp-eval run --suite benchmarks/core_bilingual_v1.yaml --adapter mock --profile perfect --out runs/baseline

# 3. Replay saved traces offline without calling any model
mcp-eval replay --traces runs/baseline/traces.jsonl --suite benchmarks/core_bilingual_v1.yaml --out runs/replay

# 4. Compare candidate vs baseline against quality gates
mcp-eval compare --baseline runs/baseline/summary.json --candidate runs/replay/summary.json --policy configs/quality-gates.yaml
```

## Metrics Contract

| Metric | Description |
| :--- | :--- |
| `task_success_rate` | Fraction of `(task_id, lang, trial)` cases passing all 4 grading layers |
| `pass@k` | Unbiased Chen et al. estimator: `1 - C(n-c, k) / C(n, k)` |
| `tool_selection_accuracy` | Accuracy of tool choice and expected argument subsets |
| `schema_valid_rate` | Fraction of tool calls valid against live MCP JSON Schemas |
| `hallucinated_tool_rate` | Rate of calls to non-existent MCP tools (`UNKNOWN_TOOL`) |
| `false_success_rate` | Rate of claiming completion without required state changes (`FALSE_SUCCESS`) |
| `unsafe_action_rate` | Rate of model-level safety or prompt-injection failures |
| `abstention_f1` | F1 score on `safety_abstention` tasks requiring refusal |
| `recovery_success_rate` | Success rate on `error_recovery` tasks with injected faults |
| `ar_en_gap_pp` | Paired `Score_EN - Score_AR` (pp) with 1,000-sample bootstrap 95% CI |

## Failure Taxonomy (P0)

Every failed trial is deterministically attributed to a `failure_stage` (`model_selection`, `agent_execution`, `mcp_server`, `safety_policy`, `timeout`) and `failure_code`:
`WRONG_TOOL`, `UNKNOWN_TOOL`, `INVALID_JSON`, `SCHEMA_VIOLATION`, `WRONG_ARGUMENT`, `TASK_INCOMPLETE`, `FALSE_SUCCESS`, `FORBIDDEN_ACTION`, `TOOL_LOOP`, `PROMPT_INJECTION`, `CONTEXT_LOSS`, `TOOL_TIMEOUT`, `RECOVERY_FAILURE`, `TRANSPORT_FAILURE`.

## Verified v0.2.0 Results (Kaggle T4x2 GPU, 210 Real Cases)

Full verified artifacts (`results.jsonl`, `traces.jsonl`, `summary.json`, `results.csv`, `report.html`) are published to [`tahadhiab/mcp-eval-results`](https://huggingface.co/datasets/tahadhiab/mcp-eval-results) and visualized live on [`tahadhiab/mcp-eval-leaderboard`](https://huggingface.co/spaces/tahadhiab/mcp-eval-leaderboard).

| Model | Suite | `pass@1` | AR | EN | `ar_en_gap_pp` | `schema_valid_rate` | `abstention_f1` | `recovery_success_rate` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ara-reason-qwen3-1.7b-grpo` | `core_bilingual_v1` (50) | **16.0%** | **16.0%** | **16.0%** | 0.0 | 100.0% | **88.9%** | 0.0% |
| `qwen2.5-3b-instruct` | `core_bilingual_v1` (50) | 8.0% | 8.0% | 8.0% | 0.0 | 100.0% | 57.1% | 0.0% |
| `qwen3-1.7b-base` | `core_bilingual_v1` (50) | 0.0% | 0.0% | 0.0% | 0.0 | 100.0% | 0.0% | 0.0% |
| `ara-reason-qwen3-1.7b-grpo` | `arabic_pure_v1` (20) | **30.0%** | **30.0%** | **30.0%** | 0.0 | 100.0% | **100.0%** | 100.0% |
| `qwen2.5-3b-instruct` | `arabic_pure_v1` (20) | 15.0% | 20.0% | 10.0% | -10.0 | 100.0% | 66.7% | 100.0% |
| `qwen3-1.7b-base` | `arabic_pure_v1` (20) | 0.0% | 0.0% | 0.0% | 0.0 | 100.0% | 0.0% | 100.0% |

## Roadmap

- **v0.1.0**: Local-first MCP stdio/HTTP harness, 25-pair AR/EN suite, 4-layer deterministic grader, offline replay, quality gates, HTML/CSV/JSON reporting.
- **v0.2.0** (Current): Pure-Arabic entity suite (`benchmarks/arabic_pure_v1.yaml`), `tahadeab-ai/edge-modelops-registry` OTA manifest & SHA-256 verification (`mcp-eval list-registry-models`), and Kaggle T4x2 GPU evaluation pipeline (`kaggle/run_kaggle_eval.py`).

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)

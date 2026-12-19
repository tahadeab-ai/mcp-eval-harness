"""Saturday-ready Kaggle T4x2 GPU evaluation pipeline for mcp-eval-harness."""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from mcp_eval.integrations.edge_modelops import (
    EdgeModelOpsRegistry,
    verify_file_sha256,
)

DEFAULT_MODELS = [
    "ara-reason-qwen3-1.7b-grpo",
]
SUITES = [
    "benchmarks/core_bilingual_v1.yaml",
    "benchmarks/arabic_pure_v1.yaml",
]
HF_RESULTS_REPO = "tahadhiab/mcp-eval-results"


def load_hf_token() -> str:
    """Safely load HF_TOKEN from Kaggle dataset secret or UserSecretsClient."""
    primary = Path("/kaggle/input/hf-token-secret/hf_token.txt")
    if primary.exists():
        return primary.read_text(encoding="utf-8").strip()

    for match in sorted(glob.glob("/kaggle/input/hf-token-secret/*")):
        p = Path(match)
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return str(token).strip()
    except Exception:
        pass

    env_token = os.environ.get("HF_TOKEN", "").strip()
    if env_token:
        return env_token

    raise RuntimeError("HF_TOKEN not found in Kaggle secrets or environment.")


def download_and_verify(model_id: str, weights_dir: Path) -> Path:
    """Resolve GGUF artifact from edge-modelops-registry, download, and verify SHA-256."""
    registry = EdgeModelOpsRegistry()
    artifact = registry.resolve_artifact(model_id, filename_contains="Q4_K_M")
    weights_dir.mkdir(parents=True, exist_ok=True)
    dest = weights_dir / artifact.filename

    if dest.exists() and verify_file_sha256(dest, artifact.sha256):
        return dest

    with httpx.stream("GET", artifact.download_url, follow_redirects=True, timeout=300.0) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=65536):
                f.write(chunk)

    if not verify_file_sha256(dest, artifact.sha256):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 verification failed for {artifact.filename}")
    return dest


def wait_for_server(base_url: str, timeout_s: float = 90.0) -> None:
    """Poll llama-cpp-python OpenAI-compatible server until /models responds."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url}/models", timeout=2.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Local OpenAI-compatible server did not start within {timeout_s}s.")


def upload_results_to_hf(out_dir: Path, model_id: str, token: str) -> None:
    """Upload evaluation artifacts to Hugging Face Hub."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi(token=token)
    api.create_repo(repo_id=HF_RESULTS_REPO, repo_type="dataset", exist_ok=True)
    for fname in ("results.jsonl", "traces.jsonl", "summary.json", "results.csv", "report.html"):
        fpath = out_dir / fname
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=f"{model_id}/{out_dir.name}/{fname}",
                repo_id=HF_RESULTS_REPO,
                repo_type="dataset",
            )


def main() -> None:
    """Run Kaggle GPU evaluation across configured models and bilingual suites."""
    hf_token = load_hf_token()
    weights_dir = Path("/kaggle/working/weights")
    runs_root = Path("/kaggle/working/runs")
    base_url = "http://127.0.0.1:8000/v1"

    for model_id in DEFAULT_MODELS:
        gguf_path = download_and_verify(model_id, weights_dir)
        server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "llama_cpp.server",
                "--model",
                str(gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--n_gpu_layers",
                "-1",
                "--n_ctx",
                "4096",
            ]
        )
        try:
            wait_for_server(base_url)
            for suite_path in SUITES:
                suite_name = Path(suite_path).stem
                out_dir = runs_root / model_id / suite_name
                subprocess.run(
                    [
                        "mcp-eval",
                        "run",
                        "--suite",
                        suite_path,
                        "--adapter",
                        "openai_compatible",
                        "--base-url",
                        base_url,
                        "--model",
                        model_id,
                        "--out",
                        str(out_dir),
                    ],
                    check=True,
                )
                upload_results_to_hf(out_dir, model_id, hf_token)
        finally:
            server_proc.terminate()
            server_proc.wait(timeout=15)


if __name__ == "__main__":
    main()

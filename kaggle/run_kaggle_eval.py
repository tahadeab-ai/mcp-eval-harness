"""Kaggle T4x2 GPU multi-model evaluation pipeline for mcp-eval-harness."""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/tahadeab-ai/mcp-eval-harness.git"
REPO_DIR = Path("/kaggle/working/mcp-eval-harness")
HF_RESULTS_REPO = "tahadhiab/mcp-eval-results"

MODELS: list[dict[str, str]] = [
    {
        "id": "qwen2.5-3b-instruct",
        "source": "hf",
        "hf_repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "quant_match": "Q4_K_M",
    },
    {
        "id": "qwen3-1.7b-base",
        "source": "hf",
        "hf_repo": "Qwen/Qwen3-1.7B-GGUF",
        "quant_match": "Q4_K_M",
    },
    {
        "id": "ara-reason-qwen3-1.7b-grpo",
        "source": "registry",
        "quant_match": "Q4_K_M",
    },
]

SUITE_REL_PATHS = [
    "benchmarks/core_bilingual_v1.yaml",
    "benchmarks/arabic_pure_v1.yaml",
]


def _run_pip(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *args],
        text=True,
        check=check,
    )


def bootstrap_environment() -> None:
    """Clone/update repo and install dependencies before importing mcp_eval."""
    if not REPO_DIR.exists():
        print(f"[bootstrap] Cloning {REPO_URL} -> {REPO_DIR}")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    else:
        print(f"[bootstrap] Updating existing repo at {REPO_DIR}")
        subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

    print("[bootstrap] Installing mcp-eval-harness and huggingface_hub...")
    _run_pip(["-e", str(REPO_DIR), "huggingface_hub"])

    print("[bootstrap] Installing llama-cpp-python[server] with CUDA...")
    installed = False
    for index_url in (
        "https://abetlen.github.io/llama-cpp-python/whl/cu124",
        "https://abetlen.github.io/llama-cpp-python/whl/cu122",
    ):
        res = _run_pip(
            [
                "llama-cpp-python[server]",
                "--only-binary=llama-cpp-python",
                "--extra-index-url",
                index_url,
            ],
            check=False,
        )
        if res.returncode == 0:
            print(f"[bootstrap] Installed CUDA wheel from {index_url}")
            installed = True
            break
    if not installed:
        print("[bootstrap] No matching CUDA wheel for this Python; building with GGML_CUDA=on...")
        env = os.environ.copy()
        env["CMAKE_ARGS"] = "-DGGML_CUDA=on"
        env["FORCE_CMAKE"] = "1"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "llama-cpp-python[server]",
            ],
            env=env,
            text=True,
            check=True,
        )

    print("[bootstrap] Installing nvidia-cuda-runtime-cu12 and nvidia-cublas-cu12...")
    _run_pip(["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"], check=False)

    src_path = str(REPO_DIR / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


if os.environ.get("MCP_EVAL_SKIP_BOOTSTRAP") != "1" and Path("/kaggle/working").exists():
    bootstrap_environment()

import httpx  # noqa: E402

from mcp_eval.integrations.edge_modelops import (  # noqa: E402
    EdgeModelOpsRegistry,
    verify_file_sha256,
)


def load_hf_token() -> str | None:
    """Safely load HF_TOKEN from Kaggle dataset secret or UserSecretsClient."""
    primary = Path("/kaggle/input/hf-token-secret/hf_token.txt")
    if primary.exists():
        return primary.read_text(encoding="utf-8").strip()

    for pattern in (
        "/kaggle/input/hf-token-secret/**/*",
        "/kaggle/input/**/*hf*token*",
        "/kaggle/input/**/*HF*TOKEN*",
    ):
        for match in sorted(glob.glob(pattern, recursive=True)):
            p = Path(match)
            if p.is_file():
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val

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

    print("[warn] HF_TOKEN not found; results will be saved to /kaggle/working/runs only.")
    return None


def download_from_registry(model_id: str, weights_dir: Path, quant_match: str = "Q4_K_M") -> Path:
    """Resolve GGUF artifact from edge-modelops-registry, download, and verify SHA-256."""
    registry = EdgeModelOpsRegistry()
    artifact = registry.resolve_artifact(model_id, filename_contains=quant_match)
    weights_dir.mkdir(parents=True, exist_ok=True)
    dest = weights_dir / artifact.filename

    if dest.exists() and verify_file_sha256(dest, artifact.sha256):
        print(f"[download] Cache hit & verified: {dest.name}")
        return dest

    print(f"[download] Downloading {artifact.filename} from registry...")
    with httpx.stream("GET", artifact.download_url, follow_redirects=True, timeout=600.0) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)

    if not verify_file_sha256(dest, artifact.sha256):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 verification failed for {artifact.filename}")
    print(f"[download] Verified SHA-256 for {dest.name}")
    return dest


def download_from_hf(hf_repo: str, weights_dir: Path, quant_match: str = "Q4_K_M") -> Path:
    """Download a matching GGUF file from Hugging Face Hub."""
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]

    api = HfApi()
    files = api.list_repo_files(repo_id=hf_repo, repo_type="model")
    candidates = [
        f for f in files if f.lower().endswith(".gguf") and quant_match.lower() in f.lower()
    ]
    if not candidates:
        candidates = [f for f in files if f.lower().endswith(".gguf")]
    if not candidates:
        raise RuntimeError(f"No GGUF files found in {hf_repo}")
    filename = sorted(candidates)[0]
    weights_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Downloading {hf_repo}/{filename} via huggingface_hub...")
    local_path = hf_hub_download(
        repo_id=hf_repo,
        filename=filename,
        local_dir=str(weights_dir),
    )
    return Path(local_path)


def resolve_model_gguf(model_cfg: dict[str, str], weights_dir: Path) -> Path:
    """Resolve and download GGUF weights according to model config."""
    quant_match = model_cfg.get("quant_match", "Q4_K_M")
    if model_cfg["source"] == "registry":
        return download_from_registry(model_cfg["id"], weights_dir, quant_match=quant_match)
    return download_from_hf(model_cfg["hf_repo"], weights_dir, quant_match=quant_match)


def wait_for_server(base_url: str, timeout_s: float = 180.0) -> None:
    """Poll llama-cpp-python OpenAI-compatible server until /models responds."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url}/models", timeout=3.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Local OpenAI-compatible server did not start within {timeout_s}s.")


def build_cuda_env() -> dict[str, str]:
    """Return a copy of os.environ with CUDA library directories prepended to LD_LIBRARY_PATH."""
    import site

    candidates: list[str] = [
        "/usr/local/cuda/lib64",
        *sorted(glob.glob("/usr/local/cuda-12*/lib64")),
    ]
    site_dirs = list(site.getsitepackages())
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_dirs.append(user_site)
    except Exception:
        pass
    for sp in site_dirs:
        candidates.extend(sorted(glob.glob(f"{sp}/nvidia/*/lib")))

    existing = [p for p in candidates if Path(p).is_dir()]
    deduped = list(dict.fromkeys(existing))

    env = os.environ.copy()
    current_ld = env.get("LD_LIBRARY_PATH", "")
    parts = [*deduped, *([current_ld] if current_ld else [])]
    env["LD_LIBRARY_PATH"] = ":".join(parts)
    if deduped:
        print(f"[cuda] Prepended {len(deduped)} CUDA lib dirs to LD_LIBRARY_PATH")
    return env


def verify_gpu_offload(cuda_env: dict[str, str]) -> None:
    """Assert llama_cpp supports GPU offload in a fresh subprocess with cuda_env."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(), "
            "'llama_supports_gpu_offload() returned False'",
        ],
        env=cuda_env,
        check=True,
    )
    print("[gpu] llama_cpp.llama_supports_gpu_offload() == True")


def smoke_check_server(
    base_url: str,
    model_id: str,
    *,
    strict_tool_call: bool = True,
) -> None:
    """Pre-flight gate using prompt_based <tools> injection."""
    from mcp_eval.adapters.openai_compatible import (
        build_prompt_based_tools_system_message,
        parse_fallback_tool_calls,
    )

    tools = [
        {
            "name": "search_contacts",
            "description": "Search contacts by name or email.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    sys_msg = build_prompt_based_tools_system_message(tools)
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            sys_msg,
            {"role": "user", "content": "Find Layla Hassan"},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    resp = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=15.0)
    elapsed_s = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    if "choices" not in data or not data["choices"]:
        raise RuntimeError(f"Smoke check returned unexpected payload for {model_id}: {data}")
    prompt_tokens = int(data.get("usage", {}).get("prompt_tokens", 0))
    if prompt_tokens <= 100:
        raise RuntimeError(
            f"Smoke gate failed for {model_id}: prompt_tokens={prompt_tokens} (expected > 100). "
            "Tool schemas may not have reached the model."
        )
    msg = data["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        fallback_calls, _ = parse_fallback_tool_calls(msg.get("content"))
        tool_calls = [c.model_dump() for c in fallback_calls]
    if not tool_calls and strict_tool_call:
        raise RuntimeError(
            f"Smoke gate failed for {model_id}: 0 parsed tool calls in {elapsed_s:.2f}s "
            f"(prompt_tokens={prompt_tokens}). Message: {msg}"
        )
    if elapsed_s >= 15.0 and strict_tool_call:
        raise RuntimeError(
            f"Smoke gate failed for {model_id}: took {elapsed_s:.2f}s (>= 15s limit)."
        )
    status = "PASSED" if tool_calls else "WARN (0 tool calls)"
    print(
        f"[smoke] {status} for {model_id} in {elapsed_s:.2f}s "
        f"(prompt_tokens={prompt_tokens}, calls={len(tool_calls)})"
    )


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
    print(f"[upload] Uploaded {model_id}/{out_dir.name} to {HF_RESULTS_REPO}")


def main() -> None:
    """Run Kaggle GPU evaluation across configured models and bilingual suites."""
    cuda_env = build_cuda_env()
    verify_gpu_offload(cuda_env)
    hf_token = load_hf_token()
    weights_dir = Path("/kaggle/working/weights")
    runs_root = Path("/kaggle/working/runs")
    base_url = "http://127.0.0.1:8000/v1"

    for model_cfg in MODELS:
        model_id = model_cfg["id"]
        print(f"\n=== Evaluating model: {model_id} ===")
        gguf_path = resolve_model_gguf(model_cfg, weights_dir)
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
                "--chat_format",
                "qwen",
            ],
            env=cuda_env,
        )
        try:
            wait_for_server(base_url)
            for rel_suite in SUITE_REL_PATHS:
                suite_path = REPO_DIR / rel_suite
                if not suite_path.exists():
                    raise FileNotFoundError(f"Suite file not found: {suite_path}")
                suite_name = suite_path.stem
                out_dir = runs_root / model_id / suite_name
                out_dir.mkdir(parents=True, exist_ok=True)
                smoke_check_server(
                    base_url,
                    model_id,
                    strict_tool_call=(model_id == "qwen2.5-3b-instruct"),
                )
                print(f"[run] {model_id} on {suite_name} -> {out_dir}")
                subprocess.run(
                    [
                        "mcp-eval",
                        "run",
                        "--suite",
                        str(suite_path),
                        "--adapter",
                        "openai_compatible",
                        "--base-url",
                        base_url,
                        "--model",
                        model_id,
                        "--mode",
                        "prompt_based",
                        "--out",
                        str(out_dir),
                    ],
                    check=True,
                )
                summary_path = out_dir / "summary.json"
                if model_id == "qwen2.5-3b-instruct" and summary_path.exists():
                    import json

                    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
                    tool_lat = float(summary_data["overall"]["mean_tool_latency_ms"])
                    assert tool_lat > 0.0, (
                        f"Expected mean_tool_latency_ms > 0 for {model_id}/{suite_name}, "
                        f"got {tool_lat}"
                    )
                    print(f"[verify] {model_id}/{suite_name} mean_tool_latency_ms={tool_lat:.3f}")
                if hf_token:
                    upload_results_to_hf(out_dir, model_id, hf_token)
        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    main()

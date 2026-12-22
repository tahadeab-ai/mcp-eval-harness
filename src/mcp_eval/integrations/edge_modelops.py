"""Client for tahadeab-ai/edge-modelops-registry OTA manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MANIFEST_URL = (
    "https://raw.githubusercontent.com/tahadeab-ai/edge-modelops-registry/"
    "main/registry/manifest.json"
)


@dataclass
class RegistryArtifact:
    """Pinned GGUF/model artifact resolved from edge-modelops-registry."""

    model_id: str
    family: str
    filename: str
    hf_repo: str
    hf_revision: str
    download_url: str
    size_bytes: int
    sha256: str


class EdgeModelOpsRegistry:
    """Loads and queries the edge-modelops-registry OTA manifest."""

    def __init__(self, manifest_source: str | Path = DEFAULT_MANIFEST_URL) -> None:
        self.manifest_source = manifest_source
        self._manifest: dict[str, Any] | None = None

    def load_manifest(self, timeout_seconds: float = 15.0) -> dict[str, Any]:
        """Load manifest JSON from a local file path or HTTPS URL."""
        if self._manifest is not None:
            return self._manifest

        src_str = str(self.manifest_source)
        if src_str.startswith(("http://", "https://")):
            with httpx.Client(timeout=timeout_seconds) as client:
                resp = client.get(src_str)
                resp.raise_for_status()
                self._manifest = resp.json()
        else:
            path = Path(self.manifest_source)
            self._manifest = json.loads(path.read_text(encoding="utf-8"))
        assert self._manifest is not None
        return self._manifest

    def list_models(self, family: str | None = None) -> list[dict[str, Any]]:
        """Return models from the manifest, optionally filtered by family."""
        manifest = self.load_manifest()
        models: list[dict[str, Any]] = manifest.get("models", [])
        if family is not None:
            return [m for m in models if m.get("family") == family]
        return models

    def resolve_artifact(
        self,
        model_id: str,
        filename_contains: str = "Q4_K_M",
    ) -> RegistryArtifact:
        """Resolve a pinned artifact for model_id matching filename_contains."""
        models = self.list_models()
        for m in models:
            if m.get("id") != model_id:
                continue
            for art in m.get("artifacts", []):
                fname = art.get("filename", "")
                if filename_contains in fname:
                    return RegistryArtifact(
                        model_id=model_id,
                        family=m.get("family", ""),
                        filename=fname,
                        hf_repo=art.get("hf_repo") or m.get("hf_repo", ""),
                        hf_revision=art.get("hf_revision") or m.get("hf_revision", ""),
                        download_url=art["download_url"],
                        size_bytes=int(art.get("size_bytes", 0)),
                        sha256=art["sha256"],
                    )
            raise ValueError(
                f"No artifact matching '{filename_contains}' found for model '{model_id}'."
            )
        raise ValueError(f"Model '{model_id}' not found in edge-modelops-registry.")


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify file SHA-256 checksum using 8KB streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8192):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.strip().lower()

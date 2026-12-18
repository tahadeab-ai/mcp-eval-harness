"""Security tests for StdioTransport command allowlisting and OpenAICompatibleAdapter SSRF protection."""

from __future__ import annotations

import sys

import pytest

from mcp_eval.adapters.openai_compatible import OpenAICompatibleAdapter
from mcp_eval.transports.stdio import StdioTransport


def test_stdio_transport_allows_default_python() -> None:
    transport = StdioTransport()
    assert transport.command == sys.executable


def test_stdio_transport_rejects_untrusted_command() -> None:
    with pytest.raises(ValueError, match="Untrusted stdio command"):
        StdioTransport(command="/usr/bin/curl")


def test_stdio_transport_rejects_shell_metacharacters() -> None:
    with pytest.raises(ValueError, match="shell metacharacters"):
        StdioTransport(command="python; rm -rf /")


def test_stdio_transport_allows_untrusted_with_explicit_opt_in() -> None:
    transport = StdioTransport(command="/custom/mcp-server", allow_untrusted_commands=True)
    assert transport.command == "/custom/mcp-server"


def test_openai_compatible_allows_localhost_and_official_domains() -> None:
    local = OpenAICompatibleAdapter(base_url="http://localhost:11434/v1")
    assert local.base_url == "http://localhost:11434/v1"

    official = OpenAICompatibleAdapter(base_url="https://api.openai.com/v1")
    assert official.base_url == "https://api.openai.com/v1"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1:8000/v1",
        "http://192.168.1.10:11434/v1",
        "https://evil.example.com/v1",
        "file:///etc/passwd",
    ],
)
def test_openai_compatible_blocks_ssrf_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleAdapter(base_url=bad_url)


def test_openai_compatible_allows_explicitly_allowlisted_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_EVAL_ALLOWED_BASE_URL_HOSTS", "10.0.0.5")
    adapter = OpenAICompatibleAdapter(base_url="http://10.0.0.5:8000/v1")
    assert adapter.base_url == "http://10.0.0.5:8000/v1"

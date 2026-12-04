"""MCP-backed tools for the (synchronous) agent graph.

`McpTools` keeps one MCP client session per server open on a background event loop and
exposes the two tools the graph needs with the same shapes as the local ones:
`profile(data_path, target)` (a Profiler) and `run(code, data_dir, timeout_s)` (a Sandbox).
`stdio_servers()` describes the real servers as subprocesses: the process boundary that the
week 3-4 plan asked for. Tests pass in-process MCPServer objects instead.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Self

from anyio.from_thread import start_blocking_portal
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from dsagent.sandbox.runner import SandboxResult

PASS_ENV = ("DOCKER_HOST", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "PYTHONPATH")


class McpToolError(RuntimeError):
    """A tool call returned an MCP error result."""


def stdio_servers(root: Path, *, timeout_s: int = 120, memory: str = "2g",
                  cpus: float = 2) -> dict[str, StdioServerParameters]:
    env = {k: os.environ[k] for k in PASS_ENV if k in os.environ}
    base = [sys.executable, "-m", "dsagent.mcp_servers"]
    return {
        "data": StdioServerParameters(command=base[0], args=[*base[1:], "data", "--root",
                                                             str(root)], env=env),
        "sandbox": StdioServerParameters(
            command=base[0], args=[*base[1:], "sandbox", "--root", str(root),
                                   "--timeout", str(timeout_s), "--memory", memory,
                                   "--cpus", str(cpus)], env=env),
    }


class McpTools:
    """Use as a context manager: `with McpTools(servers) as tools: ...`."""

    def __init__(self, servers: dict[str, Any]):
        self.servers = servers
        self.calls: list[dict[str, Any]] = []  # audit: every tool call made through MCP
        self._stack: ExitStack | None = None
        self._clients: dict[str, Client] = {}

    def __enter__(self) -> Self:
        self._stack = ExitStack()
        try:
            self._portal = self._stack.enter_context(start_blocking_portal())
            for name, server in self.servers.items():
                cm = self._portal.wrap_async_context_manager(Client(server))
                self._clients[name] = self._stack.enter_context(cm)
        except BaseException:
            self._stack.close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        if self._stack:
            self._stack.close()
        self._clients.clear()

    # ---- generic
    def list_tools(self, server: str) -> list[str]:
        result = self._portal.call(self._clients[server].list_tools)
        return [t.name for t in result.tools]

    def call(self, server: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._portal.call(self._clients[server].call_tool, tool, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        self.calls.append({"server": server, "tool": tool, "ok": not result.is_error})
        if result.is_error:
            raise McpToolError(f"{server}.{tool}: {text}")
        if result.structured_content is not None:
            return dict(result.structured_content)
        return json.loads(text)

    # ---- the shapes the graph uses
    def profile(self, data_path: str, target: str) -> dict[str, Any]:
        return self.call("data", "profile_dataset", {"csv_path": str(data_path), "target": target})

    def run(self, code: str, data_dir: Path | None = None,
            timeout_s: int | None = None) -> SandboxResult:
        r = self.call("sandbox", "run_python", {
            "code": code, "data_dir": str(data_dir) if data_dir else None,
            "timeout_s": timeout_s})
        return SandboxResult(exit_code=r["exit_code"], stdout=r["stdout"], stderr=r["stderr"],
                             timed_out=r["timed_out"], oom_killed=r["oom_killed"],
                             duration_s=r["duration_s"], output_dir=Path(r["output_dir"]),
                             artifacts=r["artifacts"])

    def describe(self) -> dict[str, Any]:
        return {**self.call("sandbox", "describe_sandbox", {}), "via": "mcp"}

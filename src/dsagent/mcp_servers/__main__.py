"""`python -m dsagent.mcp_servers data|sandbox [--root DIR]`: serve one MCP server on stdio.

`dsagent mcp ...` does the same through the CLI.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dsagent-mcp")
    ap.add_argument("server", choices=["data", "sandbox"])
    ap.add_argument("--root", type=Path, default=Path.cwd(),
                    help="only files under this directory can be read or mounted")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--memory", default="2g")
    ap.add_argument("--cpus", type=float, default=2)
    args = ap.parse_args(argv)
    serve(args.server, args.root, timeout_s=args.timeout, memory=args.memory, cpus=args.cpus)


def serve(server: str, root: Path, *, timeout_s: int = 120, memory: str = "2g",
          cpus: float = 2) -> None:
    from dsagent.mcp_servers.servers import data_server, sandbox_server

    if server == "data":
        data_server(root).run()
    else:
        from dsagent.sandbox.runner import SandboxRunner
        sandbox_server(root, SandboxRunner(timeout_s=timeout_s, memory=memory,
                                           cpus=cpus)).run()


if __name__ == "__main__":
    main()

"""Run agent-written Python in an isolated Docker container.

Isolation (each layer matters on its own):
- no network                          network_mode="none"
- CPU / memory / process caps         nano_cpus, mem_limit (= memswap), pids_limit
- wall-clock timeout                  container killed after `timeout_s`
- read-only root filesystem           only /output and /tmp are writable
- data mounted read-only              agent can't damage the source dataset
- unprivileged user, no capabilities  cap_drop=ALL, no-new-privileges
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import docker
from docker.errors import ImageNotFound
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

IMAGE = "dsagent-sandbox:0.1"
DOCKERFILE_DIR = Path(__file__).parent
MAX_OUTPUT_CHARS = 20_000  # keep tracebacks/logs from flooding the LLM context


@dataclass
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    duration_s: float
    output_dir: Path
    artifacts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and not self.oom_killed

    def for_llm(self) -> str:
        """Compact text the agent reads after each execution."""
        status = (
            "TIMED OUT" if self.timed_out
            else "KILLED: out of memory" if self.oom_killed
            else f"exit code {self.exit_code}"
        )
        parts = [f"[{status}, {self.duration_s:.1f}s]"]
        if self.stdout:
            parts.append(f"STDOUT:\n{self.stdout}")
        if self.stderr:
            parts.append(f"STDERR:\n{self.stderr}")
        if self.artifacts:
            parts.append("ARTIFACTS: " + ", ".join(self.artifacts))
        return "\n".join(parts)


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"


def _parse_mem(mem: str) -> int:
    units = {"k": 1024, "m": 1024**2, "g": 1024**3}
    mem = mem.strip().lower()
    return int(float(mem[:-1]) * units[mem[-1]]) if mem[-1] in units else int(mem)


class SandboxRunner:
    def __init__(
        self,
        *,
        image: str = IMAGE,
        timeout_s: int = 120,
        memory: str = "2g",
        cpus: float = 2,
        pids_limit: int = 256,
        workspace: Path | None = None,
        dockerfile_dir: Path = DOCKERFILE_DIR,
    ) -> None:
        self.client = docker.from_env()
        self.image = image
        self.timeout_s = timeout_s
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.workspace = workspace or Path(tempfile.gettempdir()) / "dsagent-sandbox"
        self.dockerfile_dir = Path(dockerfile_dir)

    def describe(self) -> dict:
        """What a run record needs to reproduce the execution environment."""
        try:
            image_id = self.client.images.get(self.image).id
        except ImageNotFound:
            image_id = None
        return {
            "image": self.image, "image_id": image_id,
            "dockerfile_sha256": hashlib.sha256(
                (self.dockerfile_dir / "Dockerfile").read_bytes()).hexdigest(),
            "limits": {"timeout_s": self.timeout_s, "memory": self.memory, "cpus": self.cpus,
                       "pids": self.pids_limit, "network": "none"},
        }

    def ensure_image(self, rebuild: bool = False) -> None:
        """Build the sandbox image if missing.

        Uses the docker CLI (BuildKit) because the Dockerfile uses build secrets.
        Behind a TLS-intercepting proxy, set DSAGENT_BUILD_CA=/path/to/ca.pem.
        """
        if not rebuild:
            try:
                self.client.images.get(self.image)
                return
            except ImageNotFound:
                pass
        cmd = ["docker", "build", "-t", self.image]
        ca = os.environ.get("DSAGENT_BUILD_CA")
        if ca:
            cmd += ["--secret", f"id=extra_ca,src={ca}", "--network", "host"]
            proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
            if proxy:
                cmd += ["--build-arg", f"HTTPS_PROXY={proxy}"]
        cmd.append(str(self.dockerfile_dir))
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    def run(self, code: str, data_dir: Path | None = None, timeout_s: int | None = None) -> SandboxResult:
        timeout_s = timeout_s or self.timeout_s
        job_dir = self.workspace / uuid.uuid4().hex[:12]
        code_dir, out_dir = job_dir / "code", job_dir / "output"
        code_dir.mkdir(parents=True)
        out_dir.mkdir()
        (code_dir / "main.py").write_text(code)
        # The container user isn't the host user, so the output dir must be writable by anyone.
        os.chmod(out_dir, 0o777)

        volumes = {
            str(code_dir.resolve()): {"bind": "/work", "mode": "ro"},
            str(out_dir.resolve()): {"bind": "/output", "mode": "rw"},
        }
        if data_dir is not None:
            volumes[str(Path(data_dir).resolve())] = {"bind": "/data", "mode": "ro"}

        mem = _parse_mem(self.memory)
        container = self.client.containers.run(
            self.image,
            ["python", "/work/main.py"],
            detach=True,
            network_mode="none",
            mem_limit=mem,
            memswap_limit=mem,  # no swap: hitting the cap kills instead of thrashing
            nano_cpus=int(self.cpus * 1e9),
            pids_limit=self.pids_limit,
            read_only=True,
            tmpfs={"/tmp": "rw,size=256m"},
            volumes=volumes,
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            working_dir="/work",
        )
        start = time.monotonic()
        timed_out = False
        try:
            exit_code = container.wait(timeout=timeout_s)["StatusCode"]
        except (ReadTimeout, RequestsConnectionError):
            timed_out = True
            container.kill()
            exit_code = None
        duration = time.monotonic() - start
        try:
            container.reload()
            oom = bool(container.attrs["State"].get("OOMKilled"))
            stdout = container.logs(stdout=True, stderr=False).decode(errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode(errors="replace")
        finally:
            container.remove(force=True)

        artifacts = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
        return SandboxResult(
            exit_code=exit_code,
            stdout=_truncate(stdout),
            stderr=_truncate(stderr),
            timed_out=timed_out,
            oom_killed=oom or exit_code == 137 and not timed_out,
            duration_s=duration,
            output_dir=out_dir,
            artifacts=artifacts,
        )

"""Docker sandbox — ephemeral container off a prebuilt image (real isolation).

Provides the blackboxed-environment / isolated-execution bonus with genuine
network isolation:
  * network == "none"  -> `docker run --network none`
  * network == "proxy" -> attached to a user-defined bridge where only the
    egress proxy is reachable (the gateway-control story; see proxy.py)

Read-only mounts are bind-mounted `:ro`; the role's rw dir is bind-mounted `:rw`.
Containers are `--rm` (ephemeral + reproducible). If the Docker CLI is missing,
construction raises and the factory falls back to the subprocess backend, so a
machine without Docker still verifies the whole harness.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..logging_setup import get_logger
from .base import ExecResult, Sandbox

DEFAULT_IMAGE = "python:3.12-slim"
# The isolated bridge the web-research ("proxy") profile attaches to. Only the
# egress proxy is meant to be reachable on it; create it with ensure_network().
EGRESS_NETWORK = "harness-egress"


class DockerUnavailable(RuntimeError):
    pass


def ensure_network(name: str = EGRESS_NETWORK) -> bool:
    """Create the isolated egress bridge if it doesn't already exist.

    The proxy profile attaches containers to this network (see _network_args);
    without it Docker would error at run time. Idempotent — a no-op if the
    network is already present or if Docker is unavailable. Returns True when the
    network exists (or was created), False when Docker isn't usable.
    """

    if shutil.which("docker") is None:
        return False
    inspect = subprocess.run(
        ["docker", "network", "inspect", name],
        capture_output=True, text=True, timeout=10,
    )
    if inspect.returncode == 0:
        return True
    created = subprocess.run(
        ["docker", "network", "create", "--internal", name],
        capture_output=True, text=True, timeout=15,
    )
    return created.returncode == 0


class DockerSandbox(Sandbox):
    backend = "docker"

    def __init__(self, profile, image: str = DEFAULT_IMAGE) -> None:
        super().__init__(profile)
        if shutil.which("docker") is None:
            raise DockerUnavailable("docker CLI not found")
        # Verify the daemon is actually reachable.
        probe = subprocess.run(
            ["docker", "info"], capture_output=True, text=True, timeout=10
        )
        if probe.returncode != 0:
            raise DockerUnavailable("docker daemon not reachable")
        self.image = image
        self._log = get_logger("sandbox")

    def _mount_args(self, exec_cwd: Path) -> list[str]:
        args: list[str] = []
        for ro in self.profile.mounts_ro:
            if ro.exists():
                args += ["-v", f"{ro.resolve()}:/mnt/ro/{ro.name}:ro"]
        # The working dir is mounted rw at /work.
        args += ["-v", f"{exec_cwd.resolve()}:/work:rw"]
        return args

    def _network_args(self) -> list[str]:
        if self.profile.network == "none":
            return ["--network", "none"]
        if self.profile.network == "proxy":
            # Attach to the isolated egress bridge. Call ensure_network() once
            # before running proxy-profile workloads to create it if absent.
            return ["--network", EGRESS_NETWORK]
        return ["--network", "none"]

    def run(self, command: str, cwd: Path, timeout: float = 60.0) -> ExecResult:
        guard = self._guard_exec()
        if guard is not None:
            return guard
        cwd.mkdir(parents=True, exist_ok=True)
        argv = [
            "docker", "run", "--rm",
            "--read-only",  # rootfs read-only; only mounts are writable
            "--tmpfs", "/tmp",
            *self._network_args(),
            "-w", "/work",
            *self._mount_args(cwd),
            self.image,
            "bash", "-lc", command,
        ]
        self._log.debug("[docker:%s] %s", self.profile.name, command)
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=timeout
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as e:
            return ExecResult(
                exit_code=124,
                stdout=e.stdout or "",
                stderr=(e.stderr or "") + f"\n[timed out after {timeout}s]",
                timed_out=True,
            )

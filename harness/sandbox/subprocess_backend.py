"""Subprocess sandbox — the always-available execution backend.

Runs a command in a child process scoped to the execution dir with a scrubbed
environment. This is not a security boundary as strong as a container, but it is
reproducible and never breaks the demo when Docker is absent (PLAN §5). For
`network == "none"` profiles we point proxy env vars at a black hole so naive
HTTP libraries fail fast; the Docker backend provides true `--network none`
isolation when available.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ..logging_setup import get_logger
from .base import ExecResult, Sandbox

_BLACKHOLE = "http://127.0.0.1:9"  # closed port — fails connections promptly


class SubprocessSandbox(Sandbox):
    backend = "subprocess"

    def __init__(self, profile) -> None:
        super().__init__(profile)
        self._log = get_logger("sandbox")

    def _env(self) -> dict[str, str]:
        # Minimal, secret-free environment.
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.profile.network == "none":
            # Best-effort egress block for HTTP-aware libraries.
            env["HTTP_PROXY"] = env["HTTPS_PROXY"] = _BLACKHOLE
            env["http_proxy"] = env["https_proxy"] = _BLACKHOLE
            env["NO_PROXY"] = ""
        return env

    def run(self, command: str, cwd: Path, timeout: float = 60.0) -> ExecResult:
        guard = self._guard_exec()
        if guard is not None:
            return guard
        cwd.mkdir(parents=True, exist_ok=True)
        self._log.debug("[%s] run: %s (cwd=%s)", self.profile.name, command, cwd)
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                env=self._env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as e:
            return ExecResult(
                exit_code=124,
                stdout=e.stdout or "",
                stderr=(e.stderr or "") + f"\n[timed out after {timeout}s]",
                timed_out=True,
            )

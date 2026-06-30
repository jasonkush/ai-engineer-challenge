"""Sandbox interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .profile import SandboxProfile


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Sandbox:
    """A place to run a command under a role's profile.

    `allow_exec` gates execution: profiles that may only reason cannot run code.
    """

    def __init__(self, profile: SandboxProfile) -> None:
        self.profile = profile

    def run(self, command: str, cwd: Path, timeout: float = 60.0) -> ExecResult:
        raise NotImplementedError

    def _guard_exec(self) -> ExecResult | None:
        if not self.profile.allow_exec:
            return ExecResult(
                exit_code=126,
                stdout="",
                stderr=f"sandbox profile '{self.profile.name}' forbids code execution",
            )
        return None

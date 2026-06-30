"""Sandbox factory — choose Docker when requested and available, else subprocess."""

from __future__ import annotations

from ..logging_setup import get_logger
from .base import Sandbox
from .profile import SandboxProfile
from .subprocess_backend import SubprocessSandbox

_log = get_logger("sandbox")


def make_sandbox(profile: SandboxProfile, backend: str = "subprocess") -> Sandbox:
    if backend == "docker":
        try:
            from .docker_backend import DockerSandbox

            return DockerSandbox(profile)
        except Exception as e:  # DockerUnavailable or import error
            _log.warning("docker backend unavailable (%s); using subprocess", e)
    return SubprocessSandbox(profile)

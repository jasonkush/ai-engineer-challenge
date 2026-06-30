"""Sandboxing — one uniform filesystem interface, per-role profiles.

Every agent acts through the same interface; a per-role `SandboxProfile` declares
mounts (ro/rw), network policy (none | proxy), and whether code execution is
allowed. Two backends implement the interface:

  * SubprocessSandbox — always available; restricts cwd + env (the demo fallback
    so a missing Docker never breaks verification).
  * DockerSandbox     — ephemeral container off a prebuilt image for real
    isolation (network none / egress proxy network).

`make_sandbox` selects Docker when requested and available, else subprocess.
The agent (reasoning) sandbox is kept distinct from the execution (build/test)
sandbox — see profiles below.
"""

from .base import ExecResult, Sandbox
from .profile import SandboxProfile, profile_for
from .factory import make_sandbox

__all__ = ["ExecResult", "Sandbox", "SandboxProfile", "profile_for", "make_sandbox"]

"""Per-role sandbox profiles.

A profile is the declarative contract for how a role is allowed to act:
  * mounts_ro / mounts_rw — read-only shared/prior artifacts vs the role's own
    read-write scratch/output dir
  * network — "none" (default; reasoning agents, auditor are hermetic) or
    "proxy" (web-research egress via the allowlist proxy — gateway control)
  * allow_exec — code execution (only the implementer's execution sandbox)
  * allowed_hosts — egress allowlist when network == "proxy"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SandboxProfile:
    name: str
    network: str = "none"  # "none" | "proxy"
    mounts_ro: list[Path] = field(default_factory=list)
    mounts_rw: list[Path] = field(default_factory=list)
    allow_exec: bool = False
    allowed_hosts: list[str] = field(default_factory=list)


# A conservative default egress allowlist for the web-research role. Kept tiny on
# purpose: the proxy denies everything else (deny-by-default gateway).
DEFAULT_RESEARCH_ALLOWLIST = [
    "api.anthropic.com",  # server-side web_search/web_fetch run on Anthropic infra
    "duckduckgo.com",
    "en.wikipedia.org",
    "raw.githubusercontent.com",
]


def profile_for(role: str, *, workspace: Path, exec_dir: Path) -> SandboxProfile:
    """Build the profile for a role.

    Reasoning roles get read-only access to the shared workspace and a hermetic
    (no-network) profile. The implementer's *execution* sandbox is the only one
    that may run code, scoped to the build/output dir. Web-research is the only
    egress profile.
    """

    shared_ro = [workspace / "artifacts", workspace / "research", workspace / "memory"]

    if role == "implementer":
        return SandboxProfile(
            name="execution",
            network="none",
            mounts_ro=shared_ro,
            mounts_rw=[exec_dir],
            allow_exec=True,
        )
    if role == "web_research":
        return SandboxProfile(
            name="web_research",
            network="proxy",
            mounts_ro=shared_ro,
            mounts_rw=[workspace / "research"],
            allow_exec=False,
            allowed_hosts=list(DEFAULT_RESEARCH_ALLOWLIST),
        )
    if role == "auditor":
        # Hermetic: deterministic checks must not depend on the network.
        return SandboxProfile(
            name="auditor",
            network="none",
            mounts_ro=shared_ro + [exec_dir],
            mounts_rw=[workspace / "audit"],
            allow_exec=True,  # may boot the artifact / run tests, no network
        )
    # planner / prd / spec / orchestrator: reasoning only.
    return SandboxProfile(
        name=role,
        network="none",
        mounts_ro=shared_ro,
        mounts_rw=[workspace / "memory"],
        allow_exec=False,
    )

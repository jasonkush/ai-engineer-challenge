"""Allowlist egress proxy — gateway control (bonus).

Deny-by-default outbound gateway for the web-research role. Two layers:

  * host_allowed(url, allowlist) — the policy decision (also used by the
    on_tool_call hook to gate/log egress before any bytes leave).
  * AllowlistProxy — an httpx wrapper that performs the fetch only if the host
    is on the allowlist, raising EgressBlocked otherwise. The single choke point
    every research fetch flows through, so the trail records every egress.

In the default offline configuration nothing actually leaves the box: research
uses Anthropic's server-side web_search/web_fetch (which run on Anthropic infra)
or a deterministic fixture, and this proxy stays a policy gate. Flip
HARNESS_ALLOW_NETWORK=1 to let the self-hosted proxy path make real requests.
"""

from __future__ import annotations

from urllib.parse import urlparse

from ..logging_setup import get_logger


class EgressBlocked(RuntimeError):
    pass


def host_allowed(url: str, allowlist: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    for allowed in allowlist:
        allowed = allowed.lower()
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


class AllowlistProxy:
    """The one choke point research egress flows through."""

    def __init__(self, allowlist: list[str], *, enabled: bool) -> None:
        self.allowlist = allowlist
        self.enabled = enabled
        self._log = get_logger("proxy")

    def fetch(self, url: str, timeout: float = 15.0) -> str:
        if not host_allowed(url, self.allowlist):
            self._log.warning("egress DENIED: %s (not on allowlist)", url)
            raise EgressBlocked(f"host for {url!r} is not on the egress allowlist")
        if not self.enabled:
            self._log.info("egress allowed but network disabled: %s", url)
            raise EgressBlocked(
                "network egress is disabled (set HARNESS_ALLOW_NETWORK=1 to enable)"
            )
        import httpx

        self._log.info("egress ALLOWED: %s", url)
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        return resp.text

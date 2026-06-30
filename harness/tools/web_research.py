"""web_research(query, purpose) — the shared agent-as-tool.

Dispatch flow when any expert calls it:
  1. emit `on_tool_call` (the hook logs/gates egress — gateway control).
  2. fetch: prefer Anthropic server-side web_search/web_fetch when live + allowed
     (runs on Anthropic infra, no raw Docker egress); else the self-hosted
     AllowlistProxy path; else a deterministic offline note.
  3. write distilled notes to workspace/research/<slug>.md (shared memory).
  4. return {path, summary} — a pointer + short summary, never a raw page dump.

Returning a path keeps the caller's context window small and makes the research
shared memory any later agent can read on demand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..agents.context import RunContext
from ..hooks import HookContext
from ..logging_setup import get_logger
from ..sandbox.profile import DEFAULT_RESEARCH_ALLOWLIST
from ..sandbox.proxy import AllowlistProxy, EgressBlocked


@dataclass
class ResearchResult:
    path: str
    summary: str


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "note"


class WebResearchTool:
    role = "web_research"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self.log = get_logger("web_research")
        self.proxy = AllowlistProxy(
            DEFAULT_RESEARCH_ALLOWLIST, enabled=ctx.settings.allow_network
        )

    def __call__(self, query: str, purpose: str, *, step_id: str = "tool", attempt: int = 0) -> ResearchResult:
        hctx = HookContext(
            role=self.role,
            step_id=step_id,
            attempt=attempt,
            inputs={"query": query, "purpose": purpose},
            extra={"tool": "web_research"},
        )
        # on_tool_call gates/logs the egress before anything leaves the box.
        self.ctx.registry.emit("on_tool_call", hctx)

        body, source = self._gather(query)
        slug = _slug(query)
        note = (
            f"# Research: {query}\n\n"
            f"_Purpose:_ {purpose}\n"
            f"_Source:_ {source}\n\n"
            f"{body}\n"
        )
        path = self.ctx.memory.research / f"{slug}.md"
        path.write_text(note, encoding="utf-8")
        # Index in MANIFEST so later agents can discover it.
        self.ctx.memory.index(f"research/{slug}.md", f"research notes: {query}")
        summary = body.splitlines()[0] if body else "(no content)"
        self.log.info("research written: %s (%s)", path.name, source)
        return ResearchResult(path=str(path), summary=summary[:200])

    def _gather(self, query: str) -> tuple[str, str]:
        """Return (distilled_body, source_label)."""

        # Preferred path: Anthropic server-side web_search. Runs on Anthropic
        # infra over the SDK's existing api.anthropic.com connection, so it needs
        # no raw Docker egress and works in the default config (no
        # HARNESS_ALLOW_NETWORK). The offline backend returns None here, so the
        # offline pipeline falls through to the deterministic stub below.
        try:
            text = self.ctx.backend.web_search(query=query, max_uses=5)
        except Exception as e:  # never let a research failure break the caller
            self.log.warning("web_search failed: %s", e)
            text = None
        if text:
            return f"Fetched via Anthropic web_search:\n\n{text}", "anthropic:web_search"

        # Self-hosted allowlist-proxy path (gateway control). Disabled offline.
        if self.ctx.settings.allow_network:
            url = f"https://duckduckgo.com/html/?q={query.replace(' ', '+')}"
            try:
                html = self.proxy.fetch(url)
                text = re.sub(r"<[^>]+>", " ", html)
                snippet = " ".join(text.split())[:600]
                return f"Fetched via allowlist proxy:\n\n{snippet}", "allowlist-proxy:duckduckgo.com"
            except EgressBlocked as e:
                self.log.warning("proxy blocked: %s", e)

        # Deterministic offline distillation — no egress.
        body = (
            f"(offline) Distilled notes for '{query}'. Favor a small, well-typed "
            "interface; keep state behind a thin module boundary; expose only the "
            "capabilities the spec requires and cover each with a test."
        )
        return body, "offline-stub"

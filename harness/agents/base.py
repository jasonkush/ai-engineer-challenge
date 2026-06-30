"""Agent base — wraps every LLM call in the hook lifecycle.

The base turns "call the backend to produce a typed artifact" into a hooked,
logged, exception-captured invocation. This is the one place the required
log-trail / exception / traceback behaviour lives, applied uniformly to every
expert (PDF req 2a) via the hook registry.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from pydantic import BaseModel

from ..hooks import HookContext
from ..logging_setup import get_logger
from .context import RunContext

T = TypeVar("T", bound=BaseModel)


class Agent:
    role: str = "agent"

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self.log = get_logger(self.role)

    def research(self, query: str, purpose: str, *, attempt: int = 0):
        """Call the shared web_research agent-as-tool.

        Available to every agent that subclasses Agent (the experts and the
        auditor); the summarizer deliberately does not subclass Agent, so it
        has no web access. Dispatches through the single per-run WebResearchTool
        so egress is gated/logged once and notes land in shared memory.
        """

        return self.ctx.research_tool()(
            query, purpose, step_id=self.role, attempt=attempt
        )

    def parse(
        self,
        *,
        step_id: str,
        attempt: int,
        system: str,
        user: str,
        schema: type[T],
        fixture: Callable[[], T],
        inputs: dict | None = None,
        temperature: float | None = None,
        think: bool = True,
    ) -> T:
        """Hooked structured-output call. Emits pre/post/error events."""

        hctx = HookContext(
            role=self.role,
            step_id=step_id,
            attempt=attempt,
            inputs=inputs or {"system_len": len(system), "user_preview": user[:400]},
        )
        self.ctx.registry.emit("pre_invoke", hctx)
        try:
            artifact = self.ctx.backend.parse(
                role=self.role,
                system=system,
                user=user,
                schema=schema,
                fixture=fixture,
                temperature=temperature,
                think=think,
            )
            hctx.output = artifact
            self.ctx.registry.emit("post_invoke", hctx)
            return artifact
        except BaseException as e:  # noqa: BLE001 — capture + re-raise with trail
            hctx.error = e
            self.ctx.registry.emit("on_error", hctx)
            raise

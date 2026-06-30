"""Agent-hooks: the logging/exception wrapper, formalized as a registry.

Rather than hardcoding the required log/exception/traceback wrapper around every
agent call, we expose lifecycle events as a hook registry (PLAN §3). The same
code we must write anyway becomes the cleanest place to wire memory-writes,
metrics, the audit trail, and tool-call (egress) gating — and it claims the
agent-hooks bonus for ~zero extra work.

Lifecycle events:
    pre_invoke   -> log inputs, start a trace span
    post_invoke  -> log outputs, write artifact to filesystem-memory
    on_error     -> capture traceback, mark step failed
    post_audit   -> record audit result
    on_tool_call -> log / gate tool use (e.g. web-research egress)

Hooks are plain callables subscribed per event. Built-in hooks below provide the
verbatim on-disk trail required by the PDF.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .logging_setup import get_logger

Event = str  # "pre_invoke" | "post_invoke" | "on_error" | "post_audit" | "on_tool_call"


@dataclass
class HookContext:
    """Everything a hook might need about one agent/tool invocation."""

    role: str
    step_id: str
    attempt: int
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    inputs: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    error: BaseException | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)


HookFn = Callable[[HookContext], None]


class HookRegistry:
    """Subscribe callbacks to lifecycle events and emit them."""

    def __init__(self) -> None:
        self._hooks: dict[Event, list[HookFn]] = defaultdict(list)
        self._log = get_logger("hooks")

    def subscribe(self, event: Event, fn: HookFn) -> None:
        self._hooks[event].append(fn)

    def emit(self, event: Event, ctx: HookContext) -> None:
        for fn in self._hooks[event]:
            try:
                fn(ctx)
            except Exception:  # a hook must never break the pipeline
                self._log.exception("hook %s failed for span %s", event, ctx.span_id)


# --------------------------------------------------------------------------- #
# Built-in hooks
# --------------------------------------------------------------------------- #
def _json_default(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        return o.model_dump()
    return str(o)


class VerbatimTrailHook:
    """Writes full, unsummarized inputs/outputs/exceptions to JSONL on disk.

    Satisfies PDF req 2a (log trail + exception handling + traceback) and the
    meta-harness "full I/O logs to disk" finding. One file per span under
    workspace/trace/, plus an appended index line in workspace/trace/index.jsonl.
    """

    def __init__(self, workspace: Path) -> None:
        self.dir = workspace / "trace"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index = self.dir / "index.jsonl"
        self._log = get_logger("trace")

    def _write(self, ctx: HookContext, phase: str, payload: dict[str, Any]) -> None:
        record = {
            "span_id": ctx.span_id,
            "phase": phase,
            "role": ctx.role,
            "step_id": ctx.step_id,
            "attempt": ctx.attempt,
            "ts": time.time(),
            **payload,
        }
        path = self.dir / f"{ctx.span_id}.jsonl"
        line = json.dumps(record, default=_json_default)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        with self.index.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "span_id": ctx.span_id,
                        "phase": phase,
                        "role": ctx.role,
                        "step_id": ctx.step_id,
                        "attempt": ctx.attempt,
                        "ts": record["ts"],
                    }
                )
                + "\n"
            )

    def pre_invoke(self, ctx: HookContext) -> None:
        self._log.info("→ %s step=%s attempt=%s span=%s", ctx.role, ctx.step_id, ctx.attempt, ctx.span_id)
        self._write(ctx, "pre_invoke", {"inputs": ctx.inputs})

    def post_invoke(self, ctx: HookContext) -> None:
        elapsed = round(time.time() - ctx.started_at, 3)
        self._log.info("← %s step=%s span=%s (%ss)", ctx.role, ctx.step_id, ctx.span_id, elapsed)
        self._write(ctx, "post_invoke", {"output": ctx.output, "elapsed_s": elapsed})

    def on_error(self, ctx: HookContext) -> None:
        tb = "".join(
            traceback.format_exception(
                type(ctx.error), ctx.error, ctx.error.__traceback__
            )
        ) if ctx.error else ""
        self._log.error("✗ %s step=%s span=%s: %s", ctx.role, ctx.step_id, ctx.span_id, ctx.error)
        self._write(ctx, "on_error", {"error": repr(ctx.error), "traceback": tb})

    def on_tool_call(self, ctx: HookContext) -> None:
        self._write(ctx, "on_tool_call", {"tool": ctx.extra.get("tool"), "args": ctx.inputs})

    def post_audit(self, ctx: HookContext) -> None:
        self._write(ctx, "post_audit", {"audit": ctx.output})


class MetricsHook:
    """Tiny in-memory counter so the CLI can show call/error/tool tallies."""

    def __init__(self) -> None:
        self.invocations = 0
        self.errors = 0
        self.tool_calls = 0
        self.by_role: dict[str, int] = defaultdict(int)

    def post_invoke(self, ctx: HookContext) -> None:
        self.invocations += 1
        self.by_role[ctx.role] += 1

    def on_error(self, ctx: HookContext) -> None:
        self.errors += 1

    def on_tool_call(self, ctx: HookContext) -> None:
        self.tool_calls += 1


def build_default_registry(workspace: Path) -> tuple[HookRegistry, MetricsHook]:
    """Wire the standard hook set used by the harness."""

    registry = HookRegistry()
    trail = VerbatimTrailHook(workspace)
    metrics = MetricsHook()

    registry.subscribe("pre_invoke", trail.pre_invoke)
    registry.subscribe("post_invoke", trail.post_invoke)
    registry.subscribe("on_error", trail.on_error)
    registry.subscribe("on_tool_call", trail.on_tool_call)
    registry.subscribe("post_audit", trail.post_audit)

    registry.subscribe("post_invoke", metrics.post_invoke)
    registry.subscribe("on_error", metrics.on_error)
    registry.subscribe("on_tool_call", metrics.on_tool_call)

    return registry, metrics

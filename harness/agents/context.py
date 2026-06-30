"""RunContext — the shared services every agent acts through."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tools.web_research import WebResearchTool

from ..config import Settings
from ..hooks import HookRegistry, MetricsHook
from ..llm.base import LLMBackend
from ..memory import Memory
from ..state import WorkflowEngine


@dataclass
class RunContext:
    settings: Settings
    backend: LLMBackend
    memory: Memory
    registry: HookRegistry
    metrics: MetricsHook
    engine: WorkflowEngine
    exec_dir: Path  # where the implementer's built code + tests live
    # Optional fault injection for demonstrating the re-run loop deterministically.
    # e.g. "missing_tool" -> implementer's first attempt drops a tool, the
    # auditor catches it, and the re-dispatch (attempt 2) converges.
    fault: str | None = None
    # Lazily-built, shared web_research tool. One instance per run so every agent
    # (via Agent.research) and the orchestrator hit the same egress gate and
    # shared research memory. Not a constructor arg — see research_tool().
    _research_tool: "WebResearchTool | None" = field(
        default=None, repr=False, compare=False
    )

    def research_tool(self) -> "WebResearchTool":
        """Return the shared web_research tool, building it on first use.

        Lazy + cached so the import stays local (WebResearchTool imports
        RunContext) and so every caller shares one egress gate / proxy.
        """

        if self._research_tool is None:
            from ..tools.web_research import WebResearchTool

            self._research_tool = WebResearchTool(self)
        return self._research_tool

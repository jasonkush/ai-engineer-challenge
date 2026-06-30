"""Shared tool surface exposed to experts.

web_research is an agent-as-tool: not a pipeline peer, but a `web_research(query,
purpose)` tool any expert can call. The harness dispatches it to the single
web-research agent (the only egress profile), which writes distilled notes to
shared filesystem-memory and returns a path + short summary — keeping the
caller's context small and the research reusable by any later agent.
"""

from .web_research import WebResearchTool

__all__ = ["WebResearchTool"]

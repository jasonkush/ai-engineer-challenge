"""Agents: the orchestrator, the expert pipeline, and the auditor.

≥3 experts (Planner, PRD, Spec, Implementer) + a separate Auditor gate + the
streaming Orchestrator, mapped onto Planning → PRD → Spec → Implementation.
Web-research is exposed as a shared tool, not a pipeline peer.
"""

from .context import RunContext
from .orchestrator import Orchestrator

__all__ = ["RunContext", "Orchestrator"]

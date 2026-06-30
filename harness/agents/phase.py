"""A data-driven pipeline phase.

The orchestrator iterates a list of PhaseDefs. Each declares its step id, the
role that runs it, the artifact schema it produces, the prior artifacts it
depends on, the stable system prompt, and a `build` callback that — given the
loaded dependency artifacts and the current attempt — returns the user prompt
and the deterministic offline fixture. Making the pipeline *data* keeps the
delegation graph small and visibly ours (PLAN §5: hand-rolled, not framework
magic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel

from .context import RunContext

# (user_prompt, fixture)
BuildResult = tuple[str, Callable[[], BaseModel]]


@dataclass
class PhaseDef:
    step_id: str
    role: str
    schema: type[BaseModel]
    deps: list[tuple[str, type[BaseModel]]]
    system: str
    build: Callable[[RunContext, dict[str, BaseModel], int], BuildResult]
    # One human sentence shown to the user when the step starts — "what's
    # happening now". Static data (no LLM call), so it's free and deterministic.
    summary: str = ""
    # Optional second pass over the parsed artifact, run by the orchestrator
    # right after the structured `parse`. The implementer uses it to turn its
    # cheap, reliable *manifest* (file paths + one-line purposes) into a full
    # build by streaming each file body in its own small call — so large builds
    # never truncate the way a single all-files-in-one-JSON call did. Most phases
    # leave it None; offline it's a no-op (the fixture is already complete).
    refine: Callable[[RunContext, BaseModel, int], BaseModel] | None = None
    # Whether this phase's call uses adaptive thinking (live backend only).
    # Mechanical, well-specified transformations (clarify/plan/prd/spec) gain
    # little from extended reasoning and pay its latency on every call; the
    # implementer's manifest call keeps it (it decides file structure).
    think: bool = True

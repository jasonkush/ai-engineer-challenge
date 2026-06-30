"""Typed artifacts exchanged between pipeline phases.

These Pydantic models ARE the validation-rules layer. Every phase hands the next
a typed artifact; the auditor's deterministic checks are expressed as relationships
between these models (PRD covers ClarifiedIntent, Spec covers PRD, Implementation
exposes Spec tools, ...). Using `client.messages.parse()` against these schemas
means malformed LLM output fails closed at the type boundary.

Every artifact carries a stable, kebab-friendly `id` on its line items so that
"X covers Y" can be checked as set-containment over ids rather than fuzzy text.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Phase 0 — Intake / clarification (owned by the orchestrator)
# --------------------------------------------------------------------------- #
class IntentItem(BaseModel):
    """A single, atomic thing the user wants. The unit of downstream coverage."""

    id: str = Field(description="Stable kebab-case id, e.g. 'search-notes'.")
    text: str = Field(description="One concrete requirement in the user's terms.")
    category: Literal["functional", "data", "interface", "nonfunctional"] = "functional"


class Decision(BaseModel):
    """An assumption pinned by the orchestrator to resolve an ambiguity.

    Appended to ClarifiedIntent when a judge `split` routes to workflow-level
    resolution. Keeps the deterministic 'PRD covers intent' check consistent by
    making the disambiguation part of the intent of record.
    """

    id: str
    statement: str = Field(description="The decision, e.g. 'DB conflict -> upsert'.")
    rationale: str


class ClarifiedIntent(BaseModel):
    """The persisted output of intake. The root of the coverage chain."""

    task: str = Field(description="One-line restatement of the whole task.")
    items: list[IntentItem]
    output_spec: str = Field(
        description="Where the built artifact lives and how it is exercised "
        "(e.g. a CLI, an HTTP service, a library module, a server over stdio)."
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Clarifying questions for the user when the request is "
        "ambiguous. The orchestrator asks these before planning; empty means "
        "the intent is clear enough to proceed.",
    )
    decisions: list[Decision] = Field(default_factory=list)

    def item_ids(self) -> set[str]:
        return {i.id for i in self.items}


# --------------------------------------------------------------------------- #
# Phase 1 — Planner
# --------------------------------------------------------------------------- #
class PlanStep(BaseModel):
    id: str
    description: str
    addresses: list[str] = Field(
        default_factory=list, description="IntentItem ids this step advances."
    )


class Plan(BaseModel):
    summary: str
    steps: list[PlanStep]


# --------------------------------------------------------------------------- #
# Phase 2 — PRD agent
# --------------------------------------------------------------------------- #
class Requirement(BaseModel):
    id: str
    text: str
    covers: list[str] = Field(
        default_factory=list,
        description="IntentItem ids this requirement satisfies.",
    )


class PRD(BaseModel):
    overview: str
    requirements: list[Requirement]

    def covered_intent_ids(self) -> set[str]:
        out: set[str] = set()
        for r in self.requirements:
            out.update(r.covers)
        return out

    def requirement_ids(self) -> set[str]:
        return {r.id for r in self.requirements}


# --------------------------------------------------------------------------- #
# Phase 3 — Spec agent
# --------------------------------------------------------------------------- #
class ToolParam(BaseModel):
    name: str
    type: Literal["string", "integer", "number", "boolean", "array", "object"] = "string"
    description: str = ""
    required: bool = True


class ToolSpec(BaseModel):
    """A capability the built artifact must expose (a function/command/route/tool)."""

    name: str
    description: str
    params: list[ToolParam] = Field(default_factory=list)
    covers: list[str] = Field(
        default_factory=list, description="Requirement ids this tool satisfies."
    )


class Spec(BaseModel):
    overview: str
    tools: list[ToolSpec]

    def tool_names(self) -> set[str]:
        return {t.name for t in self.tools}

    def covered_requirement_ids(self) -> set[str]:
        out: set[str] = set()
        for t in self.tools:
            out.update(t.covers)
        return out


# --------------------------------------------------------------------------- #
# Phase 4 — Implementer
# --------------------------------------------------------------------------- #
class SourceFile(BaseModel):
    path: str = Field(description="Path relative to the implementation output dir.")
    content: str


class Implementation(BaseModel):
    summary: str
    files: list[SourceFile]
    tools_exposed: list[str] = Field(
        description="Names of tools the built artifact actually exposes."
    )
    entrypoint: str = Field(description="File that boots the artifact, e.g. 'main.py'.")
    boot_check: str = Field(
        description="A shell command that exits 0 if the artifact imports/boots."
    )
    test_command: str = Field(
        description="A shell command that runs the artifact's tests (exit 0 = pass)."
    )

    def exposed(self) -> set[str]:
        return set(self.tools_exposed)


# --------------------------------------------------------------------------- #
# Auditor — deterministic checks + ensemble LLM judge
# --------------------------------------------------------------------------- #
class DeterministicCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class FacetVerdict(BaseModel):
    facet: Literal["correctness", "completeness", "spec_adherence"]
    verdict: Literal["pass", "fail"]
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    """One judge call's structured verdict over ALL facets (not one facet/judge)."""

    facets: list[FacetVerdict]
    overall: Literal["pass", "fail"]
    notes: str = ""


FacetState = Literal["confident_pass", "split", "confident_fail"]


class FacetAggregate(BaseModel):
    facet: Literal["correctness", "completeness", "spec_adherence"]
    fail_votes: int
    pass_votes: int
    state: FacetState
    reasons: list[str] = Field(default_factory=list)


class AuditResult(BaseModel):
    """The auditor's full verdict for one attempt at one step."""

    step_id: str
    attempt: int
    deterministic: list[DeterministicCheck]
    deterministic_passed: bool
    judged: bool = False
    facet_aggregates: list[FacetAggregate] = Field(default_factory=list)
    # Decision routing — see PLAN §2 decision policy.
    decision: Literal["proceed", "expert_rerun", "workflow_resolve"] = "proceed"
    decision_reason: str = ""
    # Which pipeline step a failure routes back to (for expert_rerun).
    responsible_step: str | None = None

    def split_facets(self) -> list[FacetAggregate]:
        return [f for f in self.facet_aggregates if f.state == "split"]


# --------------------------------------------------------------------------- #
# Run retrieval — the orchestrator searching its own past-run history
# --------------------------------------------------------------------------- #
class RunMatch(BaseModel):
    """Which past run (if any) the user wants to resume, from a free-text cue.

    Produced by the run retriever (live model ranking, or offline lexical
    overlap). `run_id` is null when nothing is a clear match — the caller then
    starts a fresh run instead of resuming the wrong one.
    """

    run_id: str | None = Field(
        default=None, description="Id of the best-matching past run, or null if none."
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""

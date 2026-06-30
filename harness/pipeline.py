"""The generic build pipeline — task-agnostic, driven by a free-text goal.

The harness runs the same flow for *any* request the user types:

    Planning → PRD → Spec → Implementation  (+ Auditor gate)

Each phase declares (per `PhaseDef`): the stable system prompt sent to the live
backend, and a deterministic `fixture` used by the offline backend. The live
prompts carry the user's free-text goal and the upstream artifacts; the offline
fixtures synthesize a small, schema-valid, mutually-consistent build derived from
those same artifacts, so the full coverage chain
(intent → PRD → spec → implementation) holds and the auditor's deterministic
checks pass with no API key. This keeps the whole harness verifiable offline
while real generation happens live.

There is no sample task baked in here — the goal is whatever the user enters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .agents.context import RunContext
from .agents.phase import BuildResult, PhaseDef
from .models import (
    ClarifiedIntent,
    Implementation,
    IntentItem,
    Plan,
    PlanStep,
    PRD,
    Requirement,
    SourceFile,
    Spec,
    ToolSpec,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _ident(text: str) -> str:
    """A safe python identifier fragment from arbitrary text."""

    s = re.sub(r"[^0-9a-zA-Z]+", "_", text.lower()).strip("_")
    if not s or s[0].isdigit():
        s = f"x_{s}"
    return s[:40]


def _dep_json(deps: dict, *step_ids: str) -> str:
    out = []
    for sid in step_ids:
        art = deps.get(sid)
        if art is not None:
            out.append(f"### {sid}\n{art.model_dump_json(indent=2)}")
    return "\n\n".join(out)


def _prior_audit_digest(ctx: RunContext) -> str:
    """On a re-dispatch, read the auditor's verdict verbatim from disk.

    The auditor writes a human-readable digest per attempt (PLAN §2:
    "the re-dispatched expert reads the full logs on demand ... it is never
    handed an inlined summary"). `last_audit_path` is stored once, on the
    "audit" pseudo-step's row (one verdict location per run), so this reads
    whatever the most recent sweep wrote — meaningful only when the caller
    is actually re-running after a failed audit (attempt > 1).
    """

    step = ctx.engine.get_step("audit")
    if step is None or not step.last_audit_path:
        return ""
    path = Path(step.last_audit_path)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _research_block(result) -> str:
    return f"## Research notes ({result.path})\n{result.summary}\n\n"


# --------------------------------------------------------------------------- #
# Deterministic offline fixtures (the keyless oracle)
#
# These produce a minimal but *real* build for any goal: one capability per
# intent item, a Python module that implements each capability as a function,
# and a self-checking test (no pytest dependency). The coverage ids line up so
# the auditor's deterministic checks pass.
# --------------------------------------------------------------------------- #
def _intent(goal: str) -> ClarifiedIntent:
    return ClarifiedIntent(
        task=goal,
        items=[IntentItem(id="core", text=goal, category="functional")],
        output_spec=(
            "A small, self-contained Python module that implements the request, "
            "with a self-checking test runnable as `python test_main.py`."
        ),
        open_questions=[],
    )


def _plan(intent: ClarifiedIntent) -> Plan:
    return Plan(
        summary=f"Implement the request as a small Python module: {intent.task}",
        steps=[
            PlanStep(
                id=f"p-{item.id}",
                description=f"Implement: {item.text}",
                addresses=[item.id],
            )
            for item in intent.items
        ],
    )


def _prd(intent: ClarifiedIntent) -> PRD:
    # One requirement per intent item; any extra item (e.g. from a revision)
    # gets its own requirement so PRD coverage of intent stays total.
    reqs = [
        Requirement(id=f"r-{i.id}", text=f"Address: {i.text}", covers=[i.id])
        for i in intent.items
    ]
    return PRD(overview="Functional requirements traced to intent.", requirements=reqs)


def _spec(prd: PRD) -> Spec:
    tools: list[ToolSpec] = []
    for r in prd.requirements:
        base = r.covers[0] if r.covers else r.id
        tools.append(
            ToolSpec(
                name=f"op_{_ident(base)}",
                description=f"Capability satisfying requirement {r.id}.",
                params=[],
                covers=[r.id],
            )
        )
    # Ensure every requirement is covered by some capability (extra revision
    # requirements attach to the first tool rather than inventing a new one).
    covered = {c for t in tools for c in t.covers}
    for rid in prd.requirement_ids():
        if rid not in covered and tools:
            tools[0].covers.append(rid)
    return Spec(overview="Capability surface covering every requirement.", tools=tools)


def _main_py(tools: list[str]) -> str:
    lines = ['"""Generated module (offline deterministic build)."""', ""]
    for t in tools:
        lines += [f"def {t}():", f'    return "{t}-ok"', ""]
    return "\n".join(lines)


def _test_py(tools: list[str]) -> str:
    lines = ['"""Self-checking test — runs with plain `python test_main.py`."""', "import main", ""]
    for t in tools:
        lines += [f"def test_{t}():", f'    assert main.{t}() == "{t}-ok"', ""]
    lines += ["", 'if __name__ == "__main__":']
    for t in tools:
        lines.append(f"    test_{t}()")
    lines.append('    print("all tests passed")')
    return "\n".join(lines)


def _fence_strip(text: str) -> str:
    """Strip a leading ```lang / trailing ``` fence if the model wrapped a file."""

    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    lines = lines[1:]  # drop the opening ``` / ```python line
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


_IMPL_FILE_SYS = (
    "You are the Implementer, writing ONE file of a larger build. Output ONLY the "
    "complete, final contents of the requested file — no prose, no explanation, no "
    "markdown fences. The code must be correct, runnable, and consistent with the "
    "spec, the build manifest, and the files already written."
)


def fill_file_bodies(ctx: RunContext, impl: Implementation, attempt: int) -> Implementation:
    """Live second pass: turn the implement *manifest* into a full build.

    The structured `parse` produced an Implementation whose `files[].content`
    holds a one-line purpose (not code). Here each file's real body is generated
    in its own raw `stream()` call, given the spec, the whole manifest, and the
    files already written. Small per-file calls carry no JSON-escaping overhead
    and stay well under the token cap, so a 16-tool build no longer truncates into
    `*-ok` stubs the way one all-files-in-one-JSON call did.

    Offline (the fake backend) the fixture already emitted complete file bodies,
    so this returns the artifact unchanged — keeping the deterministic offline
    build byte-identical and the test suite fast.
    """

    if ctx.backend.name != "anthropic":
        return impl

    spec = ctx.memory.read_artifact("spec", Spec)
    spec_json = spec.model_dump_json(indent=2) if spec is not None else "(no spec on disk)"
    manifest = "\n".join(
        f"- {f.path}: {f.content.strip() or '(no description)'}" for f in impl.files
    )

    written: list[SourceFile] = []
    for f in impl.files:
        prior = (
            "\n\n".join(f"### {w.path}\n```\n{w.content}\n```" for w in written)
            or "(none yet)"
        )
        user = (
            f"Build summary: {impl.summary}\n"
            f"Entrypoint: {impl.entrypoint}  |  Test command: {impl.test_command}\n"
            f"Capabilities the build must expose: {', '.join(impl.tools_exposed)}\n\n"
            f"## Spec\n{spec_json}\n\n"
            f"## File manifest (every file in this build)\n{manifest}\n\n"
            f"## Files already written\n{prior}\n\n"
            f"## Now write this file in full\n"
            f"Path: {f.path}\n"
            f"Purpose: {f.content.strip() or '(infer from the manifest and spec)'}\n\n"
            "Output only the complete file contents."
        )
        # No thinking here: the manifest call already made the structural
        # decisions, and this is the dominant-latency loop (one call per
        # file, sequential) — each call is now "fill in this exact file",
        # a mechanical transcription task that doesn't need extended reasoning.
        result = ctx.backend.stream(
            role="implementer", system=_IMPL_FILE_SYS, user=user, think=False
        )
        written.append(SourceFile(path=f.path, content=_fence_strip(result.text)))

    return impl.model_copy(update={"files": written})


def _implementation(spec: Spec, attempt: int, fault: str | None) -> Implementation:
    # Fault injection: on the first attempt, drop the last spec tool so the
    # auditor's "implementation exposes spec tools" check fails and the
    # orchestrator re-dispatches the implementer. The re-dispatch converges.
    tools = sorted(spec.tool_names())
    if fault == "missing_tool" and attempt <= 1 and tools:
        tools = tools[:-1]

    files = [
        SourceFile(path="main.py", content=_main_py(tools)),
        SourceFile(path="test_main.py", content=_test_py(tools)),
    ]
    note = "" if not (fault == "missing_tool" and attempt <= 1) else " (a tool omitted — fault injected)"
    return Implementation(
        summary=f"Python module exposing {len(tools)} capability(ies){note}.",
        files=files,
        tools_exposed=tools,
        entrypoint="main.py",
        boot_check='python -c "import main"',
        test_command="python test_main.py",
    )


# --------------------------------------------------------------------------- #
# Pipeline assembly
# --------------------------------------------------------------------------- #
@dataclass
class Pipeline:
    task: str  # the user's free-text goal
    phases: list[PhaseDef]


def build_pipeline(goal: str) -> Pipeline:
    """Assemble the generic phases for a free-text `goal`."""

    def clarify_build(ctx: RunContext, deps, attempt) -> BuildResult:
        user = (
            f"User request:\n{goal}\n\n"
            "Produce a ClarifiedIntent: enumerate the atomic capabilities the user "
            "wants as items with stable kebab-case ids, and pin an output_spec "
            "describing the shape of the deliverable (CLI, library, service, …). "
            "If anything material is ambiguous, list concise clarifying questions "
            "in `open_questions`; otherwise leave it empty."
        )
        return user, lambda: _intent(goal)

    def plan_build(ctx: RunContext, deps, attempt) -> BuildResult:
        intent: ClarifiedIntent = deps["clarify"]  # type: ignore[assignment]
        user = (
            "Given the clarified intent, produce a Plan whose steps reference the "
            "intent item ids they address.\n\n" + _dep_json(deps, "clarify")
        )
        return user, lambda: _plan(intent)

    def prd_build(ctx: RunContext, deps, attempt) -> BuildResult:
        intent: ClarifiedIntent = deps["clarify"]  # type: ignore[assignment]
        audit_note = _prior_audit_digest(ctx) if attempt > 1 else ""
        prefix = (
            f"## Your previous PRD failed the audit — fix these issues:\n{audit_note}\n\n"
            if audit_note
            else ""
        )
        user = (
            prefix
            + "Write a PRD. Every intent item id MUST be covered by at least one "
            "requirement (set `covers`).\n\n" + _dep_json(deps, "clarify", "plan")
        )
        return user, lambda: _prd(intent)

    def spec_build(ctx: RunContext, deps, attempt) -> BuildResult:
        prd: PRD = deps["prd"]  # type: ignore[assignment]
        # Ground the capability surface in how this kind of integration is
        # actually built, rather than specifying tools from the PRD alone.
        # Only on the first attempt: a re-dispatch is fixing a known audit
        # failure, not re-researching a question that hasn't changed.
        research_block = ""
        if attempt == 1:
            research = ctx.research_tool()(
                f"capability surface and integration conventions for: {goal}",
                purpose="inform spec design",
                step_id="spec",
                attempt=attempt,
            )
            research_block = _research_block(research)
        audit_note = _prior_audit_digest(ctx) if attempt > 1 else ""
        prefix = (
            f"## Your previous Spec failed the audit — fix these issues:\n{audit_note}\n\n"
            if audit_note
            else ""
        )
        user = (
            prefix
            + research_block
            + "Write a Spec enumerating the capabilities the build will expose. "
            "Every requirement id MUST be covered by at least one capability "
            "(set `covers`).\n\n" + _dep_json(deps, "prd")
        )
        return user, lambda: _spec(prd)

    def implement_build(ctx: RunContext, deps, attempt) -> BuildResult:
        spec: Spec = deps["spec"]  # type: ignore[assignment]
        # Ground the implementation in real libraries/APIs for this goal, not
        # just the abstract spec — this is the harness's actual "research"
        # contribution to the build, not a one-off demo call. Only on the
        # first attempt: a re-dispatch is fixing a known audit failure (see
        # audit_note below), not re-researching a question that hasn't changed.
        research_block = ""
        if attempt == 1:
            research = ctx.research_tool()(
                f"implementation approach, libraries, and integration details for: {goal}",
                purpose="inform implementation",
                step_id="implement",
                attempt=attempt,
            )
            research_block = _research_block(research)
        audit_note = _prior_audit_digest(ctx) if attempt > 1 else ""
        prefix = (
            f"## Your previous implementation failed the audit — fix these issues:\n{audit_note}\n\n"
            if audit_note
            else ""
        )
        user = (
            prefix
            + research_block
            + "Produce a BUILD MANIFEST for a self-contained, runnable artifact that "
            "satisfies the spec (prefer Python + stdlib unless the request demands "
            "otherwise). List every source file: set each file's `path`, and in its "
            "`content` field put a ONE-LINE description of that file's purpose — do "
            "NOT write the actual code here; each file's full body is generated in a "
            "separate per-file step. `tools_exposed` MUST include every capability in "
            "the spec. Also give the `entrypoint`, a `boot_check` shell command that "
            "exits 0 if it imports/boots, and a `test_command` that runs its tests "
            "(exit 0 = pass).\n\n" + _dep_json(deps, "spec")
        )
        return user, lambda: _implementation(spec, attempt, ctx.fault)

    sys_clarify = (
        "You own intake. Convert the user's free-text request into a precise, "
        "typed ClarifiedIntent. Be exhaustive about atomic capabilities and pin "
        "the output spec. Surface clarifying questions only when an answer would "
        "change the build. This artifact is the root of the coverage chain."
    )
    sys_plan = "You are the Planner. Produce an ordered Plan traced to intent item ids."
    sys_prd = "You are the PRD agent. Produce requirements that cover every intent item."
    sys_spec = "You are the Spec agent. Produce a capability surface that covers every requirement."
    sys_impl = (
        "You are the Implementer. First plan the build as a manifest: the set of "
        "source files (each with its path and a one-line purpose), the capabilities "
        "it exposes, its entrypoint, and runnable boot_check and test_command. "
        "Expose exactly the spec's capabilities. Each file's full source is written "
        "afterwards in its own per-file step, so keep `content` to a brief purpose "
        "here, not code."
    )

    phases = [
        PhaseDef("clarify", "orchestrator", ClarifiedIntent, [], sys_clarify, clarify_build,
                 summary="Understanding the request and pinning down exactly what to build.",
                 think=False),
        PhaseDef("plan", "planner", Plan, [("clarify", ClarifiedIntent)], sys_plan, plan_build,
                 summary="Sketching an ordered plan to get there.", think=False),
        PhaseDef("prd", "prd", PRD, [("clarify", ClarifiedIntent), ("plan", Plan)], sys_prd, prd_build,
                 summary="Turning the plan into concrete, traceable requirements.", think=False),
        PhaseDef("spec", "spec", Spec, [("prd", PRD)], sys_spec, spec_build,
                 summary="Designing the capability surface that covers every requirement.", think=False),
        PhaseDef("implement", "implementer", Implementation, [("spec", Spec)], sys_impl, implement_build,
                 summary="Writing the source and its tests.", refine=fill_file_bodies),
    ]
    return Pipeline(task=goal, phases=phases)

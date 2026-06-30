"""Deterministic per-agent checks — the free, zero-variance half of the score.

These assert the structural integrity of an agent's typed output against its
inputs, using the same coverage relationships the auditor enforces
(`harness/agents/auditor.py`): plan steps trace to intent ids, the PRD covers
every intent item, the spec covers every requirement, the implementation exposes
every spec tool. Reusing the model methods (`item_ids()`, `covered_intent_ids()`,
`requirement_ids()`, `tool_names()`, ...) keeps the benchmark honest — it grades
the same invariants production gates on.

Each scorer returns `list[DeterministicCheck]`; the runner turns the pass-rate
into the deterministic sub-score (mean of `passed`).
"""

from __future__ import annotations

from pydantic import BaseModel

from ..models import (
    ClarifiedIntent,
    DeterministicCheck,
    Implementation,
    Plan,
    PRD,
    Spec,
)


def _check(name: str, passed: bool, detail: str = "") -> DeterministicCheck:
    return DeterministicCheck(name=name, passed=passed, detail="" if passed else detail)


def _unique(ids: list[str]) -> bool:
    return len(ids) == len(set(ids))


def score_clarify(intent: ClarifiedIntent, deps: dict) -> list[DeterministicCheck]:
    item_ids = [i.id for i in intent.items]
    return [
        _check("has_items", bool(intent.items), "no intent items enumerated"),
        _check("item_ids_unique", _unique(item_ids), f"duplicate ids: {item_ids}"),
        _check("has_output_spec", bool(intent.output_spec.strip()), "output_spec empty"),
    ]


def score_plan(plan: Plan, deps: dict) -> list[DeterministicCheck]:
    intent: ClarifiedIntent | None = deps.get("clarify")  # type: ignore[assignment]
    intent_ids = intent.item_ids() if intent else set()
    addressed = {a for s in plan.steps for a in s.addresses}
    step_ids = [s.id for s in plan.steps]
    checks = [
        _check("has_steps", bool(plan.steps), "no plan steps"),
        _check("step_ids_unique", _unique(step_ids), f"duplicate step ids: {step_ids}"),
    ]
    if intent_ids:
        stray = addressed - intent_ids
        missing = intent_ids - addressed
        checks.append(_check("addresses_valid_ids", not stray, f"unknown intent ids: {sorted(stray)}"))
        checks.append(_check("covers_all_intent", not missing, f"unaddressed intent items: {sorted(missing)}"))
    return checks


def score_prd(prd: PRD, deps: dict) -> list[DeterministicCheck]:
    intent: ClarifiedIntent | None = deps.get("clarify")  # type: ignore[assignment]
    intent_ids = intent.item_ids() if intent else set()
    req_ids = [r.id for r in prd.requirements]
    checks = [
        _check("has_requirements", bool(prd.requirements), "no requirements"),
        _check("requirement_ids_unique", _unique(req_ids), f"duplicate requirement ids: {req_ids}"),
    ]
    if intent_ids:
        covered = prd.covered_intent_ids()
        stray = covered - intent_ids
        missing = intent_ids - covered
        checks.append(_check("covers_valid_intent", not stray, f"unknown intent ids: {sorted(stray)}"))
        checks.append(_check("covers_all_intent", not missing, f"uncovered intent items: {sorted(missing)}"))
    return checks


def score_spec(spec: Spec, deps: dict) -> list[DeterministicCheck]:
    prd: PRD | None = deps.get("prd")  # type: ignore[assignment]
    req_ids = prd.requirement_ids() if prd else set()
    names = [t.name for t in spec.tools]
    checks = [
        _check("has_tools", bool(spec.tools), "no capabilities specified"),
        _check("tool_names_unique", _unique(names), f"duplicate tool names: {names}"),
    ]
    if req_ids:
        covered = spec.covered_requirement_ids()
        stray = covered - req_ids
        missing = req_ids - covered
        checks.append(_check("covers_valid_reqs", not stray, f"unknown requirement ids: {sorted(stray)}"))
        checks.append(_check("covers_all_reqs", not missing, f"uncovered requirements: {sorted(missing)}"))
    return checks


def score_implement(impl: Implementation, deps: dict) -> list[DeterministicCheck]:
    spec: Spec | None = deps.get("spec")  # type: ignore[assignment]
    paths = {f.path for f in impl.files}
    checks = [
        _check("has_files", bool(impl.files), "no source files"),
        _check("entrypoint_present", impl.entrypoint in paths,
               f"entrypoint {impl.entrypoint!r} not among files {sorted(paths)}"),
        _check("has_boot_check", bool(impl.boot_check.strip()), "no boot_check"),
        _check("has_test_command", bool(impl.test_command.strip()), "no test_command"),
    ]
    if spec:
        missing = spec.tool_names() - impl.exposed()
        checks.append(_check("exposes_spec_tools", not missing, f"unexposed tools: {sorted(missing)}"))
    return checks


SCORERS = {
    "clarify": (ClarifiedIntent, score_clarify),
    "plan": (Plan, score_plan),
    "prd": (PRD, score_prd),
    "spec": (Spec, score_spec),
    "implement": (Implementation, score_implement),
}


def score_artifact(agent: str, artifact: BaseModel, deps: dict) -> list[DeterministicCheck]:
    """Dispatch to the per-agent scorer for a pipeline step id."""

    if agent not in SCORERS:
        raise KeyError(f"no deterministic scorer for agent {agent!r}")
    _, fn = SCORERS[agent]
    return fn(artifact, deps)  # type: ignore[arg-type]

"""Auditor — the centerpiece gate (PDF req 2b; PLAN §2).

Two-layer validation, cheap gate first:

  1. Deterministic checks (run first) — the validation rules, expressed over the
     typed artifacts + the built artifact:
       * PRD covers every clarified-intent item
       * Spec covers every PRD requirement
       * Implementation exposes every Spec capability
       * the built artifact boots (boot_check exits 0)
       * tests pass (test_command exits 0)
     Boot/test run in a hermetic auditor sandbox (no network).

  2. Ensemble LLM-judge (only if deterministic passes) — N identical-prompt
     judges at high temperature (self-consistency). Each returns a structured
     JudgeVerdict over ALL facets; agreement is measured per facet then rolled
     up: >=2 fail -> confident_fail, ==1 fail -> split, else confident_pass.

All verdicts are written verbatim to disk; the orchestrator routes on the
result. Gating the judges behind the deterministic checks is the cost-awareness
lever — tokens are only spent once the artifact clears the hard gates.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..models import (
    AuditResult,
    ClarifiedIntent,
    DeterministicCheck,
    FacetAggregate,
    FacetVerdict,
    Implementation,
    JudgeVerdict,
    PRD,
    Spec,
)
from ..sandbox import make_sandbox, profile_for
from .base import Agent
from .context import RunContext

_FACETS = ["correctness", "completeness", "spec_adherence"]


class Auditor(Agent):
    role = "auditor"

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        profile = profile_for("auditor", workspace=ctx.memory.root, exec_dir=ctx.exec_dir)
        self.sandbox = make_sandbox(profile, ctx.settings.sandbox_backend)

    # -- public ------------------------------------------------------------ #
    def sweep(self, attempt: int) -> AuditResult:
        """Run deterministic checks, then (if they pass) the ensemble judge."""

        checks, responsible = self._deterministic_checks()
        det_passed = all(c.passed for c in checks)

        result = AuditResult(
            step_id="audit",
            attempt=attempt,
            deterministic=checks,
            deterministic_passed=det_passed,
        )

        if not det_passed:
            result.decision = "expert_rerun"
            result.responsible_step = responsible
            result.decision_reason = "; ".join(
                f"{c.name}: {c.detail}" for c in checks if not c.passed
            )
            self._persist(result, judges=[])
            return result

        # Gate cleared — spend tokens on the ensemble judge.
        judges = self._run_judges()
        aggregates = self._aggregate(judges)
        result.judged = True
        result.facet_aggregates = aggregates

        if any(a.state == "confident_fail" for a in aggregates):
            result.decision = "expert_rerun"
            result.responsible_step = "implement"
            result.decision_reason = "judge confident_fail: " + "; ".join(
                r for a in aggregates if a.state == "confident_fail" for r in a.reasons
            )
        elif any(a.state == "split" for a in aggregates):
            result.decision = "workflow_resolve"
            result.decision_reason = "judge split on: " + ", ".join(
                a.facet for a in aggregates if a.state == "split"
            )
        else:
            result.decision = "proceed"
            result.decision_reason = "all facets confident_pass"

        self._persist(result, judges)
        return result

    # -- layer 1: deterministic ------------------------------------------- #
    # Coverage checks (cheap set-diffs over already-parsed artifacts, no
    # sandbox) are factored out so the orchestrator can also run each one
    # inline, right after the producing step, via `coverage_check()` below —
    # catching e.g. a spec that drops a PRD requirement before the expensive
    # `implement` step ever runs off it, instead of only at this final sweep.
    def _check_prd_covers_intent(self) -> DeterministicCheck | None:
        m = self.ctx.memory
        intent = m.read_artifact("clarify", ClarifiedIntent)
        prd = m.read_artifact("prd", PRD)
        if not (intent and prd):
            return None
        missing = intent.item_ids() - prd.covered_intent_ids()
        return DeterministicCheck(
            name="prd_covers_intent",
            passed=not missing,
            detail="" if not missing else f"uncovered intent items: {sorted(missing)}",
        )

    def _check_spec_covers_prd(self) -> DeterministicCheck | None:
        m = self.ctx.memory
        prd = m.read_artifact("prd", PRD)
        spec = m.read_artifact("spec", Spec)
        if not (prd and spec):
            return None
        missing = prd.requirement_ids() - spec.covered_requirement_ids()
        return DeterministicCheck(
            name="spec_covers_prd",
            passed=not missing,
            detail="" if not missing else f"uncovered requirements: {sorted(missing)}",
        )

    def _check_impl_exposes_spec_tools(self) -> DeterministicCheck | None:
        m = self.ctx.memory
        spec = m.read_artifact("spec", Spec)
        impl = m.read_artifact("implement", Implementation)
        if not (spec and impl):
            return None
        missing = spec.tool_names() - impl.exposed()
        return DeterministicCheck(
            name="impl_exposes_spec_tools",
            passed=not missing,
            detail="" if not missing else f"unexposed tools: {sorted(missing)}",
        )

    def coverage_check(self, step_id: str) -> DeterministicCheck | None:
        """The one cheap coverage check for a just-produced step, if it has one."""

        checks = {
            "prd": self._check_prd_covers_intent,
            "spec": self._check_spec_covers_prd,
            "implement": self._check_impl_exposes_spec_tools,
        }
        check = checks.get(step_id)
        return check() if check else None

    def persist_coverage_failure(self, step_id: str, check: DeterministicCheck, attempt: int) -> str:
        """Write a verdict-style note for an inline coverage failure, so the
        re-dispatched step's prompt can read the reason verbatim from disk —
        same mechanism and location the final audit verdict uses."""

        out = self.ctx.memory.audit / f"attempt-{step_id}-{attempt}"
        out.mkdir(parents=True, exist_ok=True)
        path = out / "verdict.md"
        path.write_text(
            f"# Coverage check failed — `{step_id}` (attempt {attempt})\n\n"
            f"- ❌ `{check.name}` — {check.detail}\n\n"
            "## Decision: **expert_rerun**\n"
            f"- responsible step: `{step_id}`\n- reason: {check.detail}\n",
            encoding="utf-8",
        )
        self.ctx.engine.set_audit("audit", str(path))
        return str(path)

    def _deterministic_checks(self) -> tuple[list[DeterministicCheck], str | None]:
        m = self.ctx.memory
        impl = m.read_artifact("implement", Implementation)

        checks: list[DeterministicCheck] = []
        responsible: str | None = None

        for check in (
            self._check_prd_covers_intent(),
            self._check_spec_covers_prd(),
            self._check_impl_exposes_spec_tools(),
        ):
            if check is None:
                continue
            checks.append(check)
            if not check.passed and responsible is None:
                responsible = {
                    "prd_covers_intent": "prd",
                    "spec_covers_prd": "spec",
                    "impl_exposes_spec_tools": "implement",
                }[check.name]

        # Built artifact boots + tests pass (run in the hermetic auditor sandbox)
        if impl:
            boot = self.sandbox.run(impl.boot_check, cwd=self.ctx.exec_dir, timeout=60)
            checks.append(DeterministicCheck(
                name="artifact_boots",
                passed=boot.ok,
                detail="" if boot.ok else (boot.stderr or boot.stdout)[-500:],
            ))
            if not boot.ok and responsible is None:
                responsible = "implement"

            tests = self.sandbox.run(impl.test_command, cwd=self.ctx.exec_dir, timeout=120)
            checks.append(DeterministicCheck(
                name="tests_pass",
                passed=tests.ok,
                detail="" if tests.ok else (tests.stdout + "\n" + tests.stderr)[-800:],
            ))
            if not tests.ok and responsible is None:
                responsible = "implement"

        return checks, responsible

    # -- layer 2: ensemble judge ------------------------------------------ #
    def _judge_prompt(self) -> tuple[str, str]:
        m = self.ctx.memory
        intent = m.read_artifact("clarify", ClarifiedIntent)
        spec = m.read_artifact("spec", Spec)
        impl = m.read_artifact("implement", Implementation)
        system = (
            "You are an impartial build auditor. Judge the implementation against "
            "the spec and intent across three facets: correctness, completeness, "
            "spec_adherence. Return a structured verdict for ALL facets."
        )
        user = (
            "## ClarifiedIntent\n"
            f"{intent.model_dump_json(indent=2) if intent else '{}'}\n\n"
            "## Spec\n"
            f"{spec.model_dump_json(indent=2) if spec else '{}'}\n\n"
            "## Implementation (summary + exposed tools)\n"
            f"summary: {impl.summary if impl else ''}\n"
            f"tools_exposed: {impl.tools_exposed if impl else []}\n"
        )
        return system, user

    def _judge_fixture(self) -> JudgeVerdict:
        # Offline oracle: deterministic checks already passed, so the judges
        # confidently pass every facet. (Split/fail routing is unit-tested
        # directly against the aggregation logic.)
        return JudgeVerdict(
            facets=[
                FacetVerdict(facet=f, verdict="pass", score=0.9, reasons=["meets spec"])
                for f in _FACETS
            ],
            overall="pass",
            notes="deterministic gate passed; implementation matches spec surface",
        )

    def _run_judges(self) -> list[JudgeVerdict]:
        system, user = self._judge_prompt()
        verdicts: list[JudgeVerdict] = []
        for i in range(self.ctx.settings.judge_count):
            v = self.parse(
                step_id="audit",
                attempt=i,
                system=system,
                user=user,
                schema=JudgeVerdict,
                fixture=self._judge_fixture,
                inputs={"judge": i + 1},
                temperature=self.ctx.settings.judge_temperature,
            )
            verdicts.append(v)
        return verdicts

    def _aggregate(self, judges: list[JudgeVerdict]) -> list[FacetAggregate]:
        # Tally pass/fail per facet across all judges, then roll up.
        votes: dict[str, list[FacetVerdict]] = defaultdict(list)
        for j in judges:
            for fv in j.facets:
                votes[fv.facet].append(fv)

        aggregates: list[FacetAggregate] = []
        for facet in _FACETS:
            fvs = votes.get(facet, [])
            fail = sum(1 for fv in fvs if fv.verdict == "fail")
            passed = sum(1 for fv in fvs if fv.verdict == "pass")
            if fail >= 2:
                state = "confident_fail"
            elif fail == 1:
                state = "split"
            else:
                state = "confident_pass"
            reasons = [r for fv in fvs if fv.verdict == "fail" for r in fv.reasons]
            aggregates.append(FacetAggregate(
                facet=facet, fail_votes=fail, pass_votes=passed, state=state, reasons=reasons
            ))
        return aggregates

    # -- persistence (verbatim verdicts to disk) -------------------------- #
    def _persist(self, result: AuditResult, judges: list[JudgeVerdict]) -> None:
        out = self.ctx.memory.audit / f"attempt-{result.attempt}"
        out.mkdir(parents=True, exist_ok=True)
        for i, j in enumerate(judges, 1):
            (out / f"judge_{i}.json").write_text(j.model_dump_json(indent=2), encoding="utf-8")
        (out / "aggregate.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        (out / "verdict.md").write_text(self._digest(result), encoding="utf-8")
        self.ctx.engine.set_audit("audit", str(out / "verdict.md"))

    def _digest(self, result: AuditResult) -> str:
        lines = [f"# Audit verdict — attempt {result.attempt}", ""]
        lines.append("## Deterministic checks")
        for c in result.deterministic:
            mark = "✅" if c.passed else "❌"
            lines.append(f"- {mark} `{c.name}`" + (f" — {c.detail}" if c.detail else ""))
        if result.judged:
            lines.append("\n## Ensemble judge (per facet)")
            for a in result.facet_aggregates:
                lines.append(f"- `{a.facet}`: {a.state} (fail {a.fail_votes}/pass {a.pass_votes})")
                for r in a.reasons:
                    lines.append(f"    - {r}")
        lines.append(f"\n## Decision: **{result.decision}**")
        if result.responsible_step:
            lines.append(f"- responsible step: `{result.responsible_step}`")
        if result.decision_reason:
            lines.append(f"- reason: {result.decision_reason}")
        return "\n".join(lines) + "\n"

"""Benchmark runner.

For each case it drives the agent through its **real production prompt** by
reusing the pipeline's phase `build` closures (`harness/pipeline.py`), so the
benchmark measures exactly what runs in production — not a re-implementation:

  1. build `deps` for the agent: synthesize the upstream chain from the offline
     fixtures, then override with any artifacts the case supplies inline;
  2. call the matching phase's `build(ctx, deps, attempt=2)` to get the exact
     `(user_prompt, fixture)` — `attempt=2` avoids the implementer's
     first-attempt fault injection;
  3. `backend.parse(role=phase.role, ...)` — live model or offline fixture —
     repeated `trials` times to expose run-to-run variance;
  4. score each trial: deterministic checks (free) + rubric judge (ensemble),
     and attribute token cost;
  5. aggregate trials into a case, cases into an agent. Per agent we report a
     bootstrap 95% CI on the composite, latency p50/p95, $ cost, per-criterion
     rubric means, and a failure-tag tally.

Offline the deterministic sub-scores are real; the rubric resolves to a fixture
and tokens are zero (no spend), so the framework runs end-to-end with no key.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from statistics import mean
from types import SimpleNamespace

from pydantic import BaseModel, Field

from ..config import cost_usd
from ..llm.base import LLMBackend
from ..pipeline import build_pipeline
from .dataset import BenchCase, STEP_ROLES
from .judge import AggregatedRubric, RubricJudge
from .scorers import score_artifact
from .stats import bootstrap_ci, percentile
from .taxonomy import QUALITY_THRESHOLD, classify


class TrialResult(BaseModel):
    """One generation+scoring of a case (there are `trials` of these per case)."""

    composite: float
    deterministic_score: float
    rubric_overall: float
    rubric_stdev: float
    latency_s: float
    agent_input_tokens: int
    agent_output_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int
    failing_checks: list[str] = Field(default_factory=list)
    per_criterion: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class CaseResult(BaseModel):
    case_id: str
    difficulty: str = "medium"
    weight: float = 1.0
    trials: int = 1
    composite: float
    composite_samples: list[float] = Field(default_factory=list)
    deterministic_score: float
    rubric_overall: float
    rubric_stdev: float = 0.0
    per_criterion: dict[str, float] = Field(default_factory=dict)
    latency_s: float
    latency_samples: list[float] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    cost_usd: float = 0.0
    deterministic_checks: list[dict] = Field(default_factory=list)
    failure_tags: list[str] = Field(default_factory=list)
    error: str | None = None


class AgentResult(BaseModel):
    agent: str
    role: str
    n_cases: int
    deterministic: float
    rubric: float
    composite: float
    composite_ci: tuple[float, float] = (0.0, 0.0)
    per_criterion: dict[str, float] = Field(default_factory=dict)
    judge_agreement: float = 1.0  # 1 - mean inter-judge stdev (1.0 == unanimous)
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_s: float = 0.0  # total wall time across the agent's cases/trials
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failure_tags: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseResult]


class RunReport(BaseModel):
    timestamp: str
    mode: str  # "offline" | "live"
    agent_model: str
    judge_model: str
    det_weight: float
    trials: int = 1
    judge_count: int = 1
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    agents: list[AgentResult]


def _wmean(pairs: list[tuple[float, float]]) -> float:
    """Weighted mean of (value, weight) pairs; 0.0 if empty/zero-weight."""

    total_w = sum(w for _, w in pairs)
    if total_w <= 0:
        return 0.0
    return round(sum(v * w for v, w in pairs) / total_w, 4)


class _NullEngine:
    """Stand-in for WorkflowEngine: the benchmark never re-dispatches, so
    there is no audit verdict on disk for `_prior_audit_digest` to read."""

    def get_step(self, step_id: str) -> None:
        return None


class _NullResearch:
    """Stand-in for WebResearchTool: keeps the benchmark offline and free."""

    def __call__(self, query: str, purpose: str, *, step_id: str = "tool", attempt: int = 0):
        return SimpleNamespace(path="(benchmark — research skipped)", summary="")


class BenchRunner:
    def __init__(
        self,
        agent_backend: LLMBackend,
        judge: RubricJudge,
        *,
        agent_model: str,
        judge_model: str,
        det_weight: float = 0.5,
        trials: int = 1,
    ) -> None:
        self.backend = agent_backend
        self.judge = judge
        self.agent_model = agent_model
        self.judge_model = judge_model
        self.det_weight = det_weight
        self.trials = max(1, trials)
        # Minimal duck-typed RunContext: phase closures read ctx.fault, plus
        # ctx.engine.get_step()/ctx.research_tool() (no-ops here — the
        # benchmark scores prompts, not a live run with audit/research state).
        self._ctx = SimpleNamespace(
            fault=None, engine=_NullEngine(), research_tool=lambda: _NullResearch()
        )

    # -- deps -------------------------------------------------------------- #
    def _phases(self, goal: str) -> dict:
        return {p.step_id: p for p in build_pipeline(goal).phases}

    def _deps_for(self, goal: str, agent: str, case: BenchCase) -> dict[str, BaseModel]:
        """Synthesize the upstream chain from fixtures, then apply case overrides."""

        phases = self._phases(goal)
        deps: dict[str, BaseModel] = {}
        for step_id, phase in phases.items():
            if step_id == agent:
                break
            if step_id in case.upstream:
                deps[step_id] = phase.schema.model_validate(case.upstream[step_id])
            else:
                _, fixture = phase.build(self._ctx, deps, 2)
                deps[step_id] = fixture()
        return deps

    # -- one trial --------------------------------------------------------- #
    def _run_trial(self, phase, deps, user, fixture, agent, case, ref_json):
        """Return (TrialResult, checks-or-None). `checks` is None on a failed gen."""

        t0 = time.perf_counter()
        try:
            artifact = self.backend.parse(
                role=phase.role, system=phase.system, user=user,
                schema=phase.schema, fixture=fixture, think=phase.think,
            )
        except Exception as e:  # a failed generation scores zero, doesn't crash the run
            trial = TrialResult(
                composite=0.0, deterministic_score=0.0, rubric_overall=0.0,
                rubric_stdev=0.0, latency_s=round(time.perf_counter() - t0, 3),
                agent_input_tokens=0, agent_output_tokens=0,
                judge_input_tokens=0, judge_output_tokens=0,
                error=f"{type(e).__name__}: {e}",
            )
            return trial, None
        a_in, a_out = self.backend.last_input_tokens, self.backend.last_output_tokens

        checks = score_artifact(agent, artifact, deps)
        det = round(sum(1 for c in checks if c.passed) / len(checks), 4) if checks else 0.0
        rubric = self.judge.score(
            goal=case.goal, role=phase.role,
            candidate_json=artifact.model_dump_json(indent=2),
            rubric=case.rubric, reference_json=ref_json,
        )
        composite = round(self.det_weight * det + (1 - self.det_weight) * rubric.overall, 4)
        trial = TrialResult(
            composite=composite,
            deterministic_score=det,
            rubric_overall=rubric.overall,
            rubric_stdev=rubric.overall_stdev,
            latency_s=round(time.perf_counter() - t0, 3),
            agent_input_tokens=a_in,
            agent_output_tokens=a_out,
            judge_input_tokens=rubric.input_tokens,
            judge_output_tokens=rubric.output_tokens,
            failing_checks=[c.name for c in checks if not c.passed],
            per_criterion=rubric.per_criterion,
        )
        return trial, checks

    # -- one case ---------------------------------------------------------- #
    def run_case(self, case: BenchCase) -> CaseResult:
        agent = case.agent
        if agent not in STEP_ROLES:
            return CaseResult(
                case_id=case.id, difficulty=case.difficulty, weight=case.weight,
                composite=0.0, deterministic_score=0.0, rubric_overall=0.0,
                latency_s=0.0, failure_tags=["generation_error"],
                error=f"unknown agent {agent!r}",
            )
        phase = self._phases(case.goal)[agent]
        deps = self._deps_for(case.goal, agent, case)
        user, fixture = phase.build(self._ctx, deps, 2)
        ref_json = None
        if case.reference is not None:
            ref_json = phase.schema.model_validate(case.reference).model_dump_json(indent=2)

        trials: list[TrialResult] = []
        rep_checks: list[dict] = []
        per_acc: dict[str, list[float]] = defaultdict(list)
        for i in range(self.trials):
            trial, checks = self._run_trial(phase, deps, user, fixture, agent, case, ref_json)
            trials.append(trial)
            if i == 0 and checks is not None:
                rep_checks = [c.model_dump() for c in checks]
            for k, v in trial.per_criterion.items():
                per_acc[k].append(v)

        samples = [t.composite for t in trials]
        per_criterion = {k: round(mean(v), 4) for k, v in per_acc.items()}
        weak = [k for k, v in per_criterion.items() if v <= QUALITY_THRESHOLD]
        failing_union = sorted({c for t in trials for c in t.failing_checks})
        errors = sorted({t.error for t in trials if t.error})
        err = "; ".join(errors) or None

        in_tok = sum(t.agent_input_tokens for t in trials)
        out_tok = sum(t.agent_output_tokens for t in trials)
        j_in = sum(t.judge_input_tokens for t in trials)
        j_out = sum(t.judge_output_tokens for t in trials)
        cost = round(
            cost_usd(self.agent_model, in_tok, out_tok)
            + cost_usd(self.judge_model, j_in, j_out),
            6,
        )
        return CaseResult(
            case_id=case.id,
            difficulty=case.difficulty,
            weight=case.weight,
            trials=self.trials,
            composite=round(mean(samples), 4),
            composite_samples=samples,
            deterministic_score=round(mean(t.deterministic_score for t in trials), 4),
            rubric_overall=round(mean(t.rubric_overall for t in trials), 4),
            rubric_stdev=round(mean(t.rubric_stdev for t in trials), 4),
            per_criterion=per_criterion,
            latency_s=round(mean(t.latency_s for t in trials), 3),
            latency_samples=[t.latency_s for t in trials],
            input_tokens=in_tok,
            output_tokens=out_tok,
            judge_input_tokens=j_in,
            judge_output_tokens=j_out,
            cost_usd=cost,
            deterministic_checks=rep_checks,
            failure_tags=classify(error=err, failing_checks=failing_union, weak_criteria=weak),
            error=err,
        )

    # -- aggregate --------------------------------------------------------- #
    def run(self, cases: list[BenchCase]) -> list[AgentResult]:
        by_agent: dict[str, list[BenchCase]] = {}
        for c in cases:
            by_agent.setdefault(c.agent, []).append(c)

        results: list[AgentResult] = []
        for agent, group in by_agent.items():
            cr = [self.run_case(c) for c in group]
            det = _wmean([(r.deterministic_score, r.weight) for r in cr])
            rub = _wmean([(r.rubric_overall, r.weight) for r in cr])
            comp = _wmean([(r.composite, r.weight) for r in cr])
            ci = bootstrap_ci([r.composite for r in cr], weights=[r.weight for r in cr])

            per_acc: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for r in cr:
                for k, v in r.per_criterion.items():
                    per_acc[k].append((v, r.weight))
            per_criterion = {k: _wmean(vals) for k, vals in per_acc.items()}

            lat_samples = [s for r in cr for s in r.latency_samples]
            agreement = round(1.0 - mean([r.rubric_stdev for r in cr]), 4) if cr else 1.0
            tags = Counter(t for r in cr for t in r.failure_tags)
            results.append(AgentResult(
                agent=agent, role=STEP_ROLES.get(agent, agent), n_cases=len(cr),
                deterministic=det, rubric=rub, composite=comp, composite_ci=ci,
                per_criterion=per_criterion, judge_agreement=agreement,
                latency_p50=round(percentile(lat_samples, 0.5), 2),
                latency_p95=round(percentile(lat_samples, 0.95), 2),
                latency_s=round(sum(lat_samples), 2),
                input_tokens=sum(r.input_tokens for r in cr),
                output_tokens=sum(r.output_tokens for r in cr),
                cost_usd=round(sum(r.cost_usd for r in cr), 6),
                failure_tags=dict(tags),
                cases=cr,
            ))
        # Stable order matching the pipeline.
        order = list(STEP_ROLES)
        results.sort(key=lambda r: order.index(r.agent) if r.agent in order else 99)
        return results

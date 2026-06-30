"""LLM-as-judge — the rubric scorer.

Mirrors the auditor's self-consistency idea (`harness/agents/auditor.py`): run an
ensemble of N identical-prompt judges on a cheap model (Haiku by default) and
average their scores. Each judge scores every rubric criterion from 0.0 to 1.0.
When a `reference` exemplar is present it is shown as a strong example, but the
judge is told not to penalize valid alternative approaches.

Calls go through `backend.parse` with a `temperature` set — which, in the
Anthropic backend, disables thinking and skips the `effort` param, so the call is
Haiku-safe and run-to-run stable. Offline the judge resolves to a deterministic
fixture (every criterion 1.0) so the framework and the deterministic sub-scores
are exercised with no key; the rubric numbers only mean something under `--live`.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import pstdev

from pydantic import BaseModel, Field

from ..llm.base import LLMBackend


class CriterionScore(BaseModel):
    criterion: str
    score: float = Field(ge=0.0, le=1.0)
    note: str = ""


class RubricVerdict(BaseModel):
    """One judge's score over every rubric criterion, plus an overall."""

    criteria: list[CriterionScore]
    overall: float = Field(ge=0.0, le=1.0)


class AggregatedRubric(BaseModel):
    """Ensemble result: mean overall + per-criterion means + raw verdicts."""

    overall: float
    n_judges: int
    per_criterion: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    # Spread of the N judges' `overall` scores — an inter-rater (dis)agreement
    # signal. Low stdev == the ensemble is self-consistent on this case; high
    # stdev flags a case the judge can't grade reliably. This is the cheap,
    # single-model stand-in for the paper's inter-annotator agreement (κ); a
    # second judge *model* would measure cross-model agreement but costs tokens.
    overall_stdev: float = 0.0
    # Judge token usage (summed over the ensemble) so the judge's cost is counted.
    input_tokens: int = 0
    output_tokens: int = 0


_SYSTEM = (
    "You are a strict, fair evaluator of ONE agent's output inside a multi-agent "
    "software-build pipeline (clarify -> plan -> prd -> spec -> implement). "
    "Score each rubric criterion from 0.0 (fails it) to 1.0 (fully meets it), and "
    "give an `overall` from 0.0 to 1.0. Judge only this agent's output against the "
    "rubric and the goal — not the whole product. If a reference exemplar is "
    "provided, treat it as a strong example of a good answer, but do NOT penalize "
    "valid alternative approaches that also satisfy the rubric. Return a score for "
    "every criterion listed."
)


class RubricJudge:
    role = "bench_judge"

    def __init__(self, backend: LLMBackend, *, count: int = 3, temperature: float = 0.0) -> None:
        self.backend = backend
        self.count = max(1, count)
        self.temperature = temperature

    def _fixture(self, rubric: list[str]) -> RubricVerdict:
        # Offline oracle: no model to grade with, so report a clean pass. The
        # deterministic sub-score still runs for real, so regressions in the
        # coverage chain are caught keyless; rubric numbers need --live.
        return RubricVerdict(
            criteria=[CriterionScore(criterion=c, score=1.0, note="offline") for c in rubric],
            overall=1.0,
        )

    def _prompt(self, goal: str, role: str, candidate_json: str, rubric: list[str],
                reference_json: str | None) -> str:
        bullets = "\n".join(f"- {c}" for c in rubric) or "- (general quality)"
        parts = [
            f"## Goal\n{goal}",
            f"## Agent under test\n{role}",
            f"## Rubric (score each 0.0-1.0)\n{bullets}",
            f"## Candidate output (JSON)\n{candidate_json}",
        ]
        if reference_json:
            parts.append(f"## Reference exemplar (a strong example; not the only valid answer)\n{reference_json}")
        parts.append("Score every criterion and give an overall.")
        return "\n\n".join(parts)

    def score(self, *, goal: str, role: str, candidate_json: str, rubric: list[str],
              reference_json: str | None = None) -> AggregatedRubric:
        user = self._prompt(goal, role, candidate_json, rubric, reference_json)
        overalls: list[float] = []
        per: dict[str, list[float]] = defaultdict(list)
        notes: list[str] = []
        in_tok = out_tok = 0
        for _ in range(self.count):
            verdict = self.backend.parse(
                role=self.role,
                system=_SYSTEM,
                user=user,
                schema=RubricVerdict,
                fixture=lambda: self._fixture(rubric),
                temperature=self.temperature,
            )
            in_tok += self.backend.last_input_tokens
            out_tok += self.backend.last_output_tokens
            overalls.append(verdict.overall)
            for c in verdict.criteria:
                per[c.criterion.strip().lower()].append(c.score)
                if c.note and c.note != "offline":
                    notes.append(f"{c.criterion}: {c.note}")
        mean = sum(overalls) / len(overalls)
        stdev = pstdev(overalls) if len(overalls) > 1 else 0.0
        per_mean = {k: sum(v) / len(v) for k, v in per.items()}
        return AggregatedRubric(
            overall=round(mean, 4),
            n_judges=self.count,
            per_criterion={k: round(v, 4) for k, v in per_mean.items()},
            notes=notes[:6],
            overall_stdev=round(stdev, 4),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

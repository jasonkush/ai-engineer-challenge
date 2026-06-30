"""Benchmark datasets — hand-authored cases, one `.jsonl` per agent.

A case is the agent's *input* plus how to grade its output:

  * `goal`      — the user request the run is for.
  * `upstream`  — optional pre-built dependency artifacts (e.g. a ClarifiedIntent
                  for the planner), as plain dicts keyed by pipeline step id. When
                  omitted, the runner derives them from the offline fixtures so a
                  case can be as small as a goal + rubric.
  * `rubric`    — the quality criteria the LLM judge scores (0..1 each).
  * `reference` — an optional gold exemplar artifact (dict). When present it is
                  shown to the judge as a strong example; valid alternatives are
                  not penalized. Cheap to add incrementally; never required.
  * `weight`    — relative weight of this case in the agent's mean (default 1.0).

Keying by pipeline step id (`clarify`, `plan`, `prd`, `spec`, `implement`) keeps
the dataset aligned with `build_pipeline(...).phases`, which is what the runner
drives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# The agents we benchmark, by pipeline step id, with the human-facing role name.
STEP_ROLES: dict[str, str] = {
    "clarify": "orchestrator",
    "plan": "planner",
    "prd": "prd",
    "spec": "spec",
    "implement": "implementer",
}

# Default location of the committed datasets (repo-root/benchmarks/datasets).
DATASETS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "datasets"


class BenchCase(BaseModel):
    id: str
    agent: str = Field(description="Pipeline step id this case grades, e.g. 'plan'.")
    goal: str
    # Difficulty tier — lets the report disaggregate by difficulty (the paper's
    # "don't aggregate only") and makes the ceiling effect visible: if `hard`
    # cases also score ~1.0, the dataset isn't discriminating.
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    upstream: dict[str, dict] = Field(default_factory=dict)
    rubric: list[str] = Field(default_factory=list)
    reference: dict | None = None
    weight: float = 1.0


def load_cases(path: Path) -> list[BenchCase]:
    """Load one `.jsonl` file of cases. Blank lines and `#` comments are skipped."""

    cases: list[BenchCase] = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{i}: invalid JSON — {e}") from e
        data.setdefault("agent", path.stem)
        cases.append(BenchCase.model_validate(data))
    return cases


def load_all(datasets_dir: Path | None = None, agents: list[str] | None = None) -> list[BenchCase]:
    """Load every `<agent>.jsonl` under `datasets_dir`, optionally filtered."""

    root = datasets_dir or DATASETS_DIR
    cases: list[BenchCase] = []
    for step in STEP_ROLES:
        if agents and step not in agents:
            continue
        path = root / f"{step}.jsonl"
        if path.exists():
            cases.extend(load_cases(path))
    return cases

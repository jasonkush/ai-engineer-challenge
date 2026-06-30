"""Agent benchmarking — a repeatable quality baseline for the harness.

Each agent is scored on a set of hand-authored cases. A case carries the agent's
*input* (a goal + any upstream artifacts), a **rubric** (the quality criteria),
and an optional **reference** (a gold exemplar). The runner drives each agent
through its *real production prompt* (it reuses the pipeline's phase `build`
closures), then scores the output two ways:

  * deterministic checks — free, zero-variance structural integrity over the
    typed artifacts (the same coverage relationships the auditor enforces);
  * an LLM-as-judge rubric score — an ensemble of cheap (Haiku) judges.

Results are written to `benchmarks/results/` and diffed against a committed
`baseline.json`, so after any harness or model change you can re-run and see
whether quality improved or degraded.

Offline (no API key) the framework runs end-to-end against the FakeBackend: the
deterministic sub-scores are real, the rubric resolves to a fixture. Meaningful
rubric numbers need `--live`.
"""

from .dataset import BenchCase, load_cases, load_all
from .report import write_run, render_markdown, load_baseline, promote_baseline
from .run import run_benchmark
from .runner import BenchRunner, AgentResult, CaseResult, RunReport

__all__ = [
    "BenchCase",
    "load_cases",
    "load_all",
    "BenchRunner",
    "AgentResult",
    "CaseResult",
    "RunReport",
    "run_benchmark",
    "write_run",
    "render_markdown",
    "load_baseline",
    "promote_baseline",
]

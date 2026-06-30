"""Top-level orchestration: load cases, pick backends, run, report.

`run_benchmark` is what the CLI's `bench` subcommand calls. Offline by default —
it forces the FakeBackend even if a key is present, so iterating on the framework
costs nothing; `live=True` selects the real models (and is the run you should
promote to baseline). The judge always runs on its own (cheap) model, mirroring
how the summarizer uses a separate backend.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..llm import make_backend
from ..llm.fake_backend import FakeBackend
from .dataset import load_all
from .judge import RubricJudge
from .report import promote_baseline, utc_stamp, write_run
from .runner import BenchRunner, RunReport


def run_benchmark(
    settings: Settings,
    *,
    live: bool = False,
    model: str | None = None,
    judge_model: str | None = None,
    agents: list[str] | None = None,
    update_baseline: bool = False,
    trials: int | None = None,
    datasets_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[RunReport, Path, Path]:
    agent_model = model or settings.model
    j_model = judge_model or settings.bench_judge_model
    n_trials = trials if trials is not None else settings.bench_trials

    if live:
        agent_backend = make_backend(agent_model, base_url=settings.base_url, api_key=settings.llm_api_key)
        judge_backend = make_backend(j_model, base_url=settings.base_url, api_key=settings.llm_api_key)
        # If no key resolved, make_backend hands back a fake — call it what it is.
        mode = "live" if agent_backend.name == "anthropic" else "offline"
    else:
        agent_backend = FakeBackend()
        judge_backend = FakeBackend()
        mode = "offline"

    judge = RubricJudge(
        judge_backend,
        count=settings.bench_judge_count,
        temperature=settings.bench_judge_temperature,
    )
    runner = BenchRunner(
        agent_backend, judge,
        agent_model=agent_model, judge_model=j_model,
        det_weight=settings.bench_det_weight,
        trials=n_trials,
    )

    cases = load_all(datasets_dir, agents)
    if not cases:
        raise ValueError("no benchmark cases found — check benchmarks/datasets/*.jsonl")

    agent_results = runner.run(cases)
    report = RunReport(
        timestamp=utc_stamp(),
        mode=mode,
        agent_model=agent_model,
        judge_model=j_model,
        det_weight=settings.bench_det_weight,
        trials=n_trials,
        judge_count=settings.bench_judge_count,
        total_input_tokens=sum(a.input_tokens for a in agent_results),
        total_output_tokens=sum(a.output_tokens for a in agent_results),
        total_cost_usd=round(sum(a.cost_usd for a in agent_results), 6),
        agents=agent_results,
    )
    json_path, md_path = write_run(report, results_dir)
    if update_baseline:
        promote_baseline(report, results_dir)
    return report, json_path, md_path

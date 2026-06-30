"""Benchmark tests — run entirely offline against the deterministic fake backend.

They prove the framework wires up end-to-end (loads the committed datasets, drives
every agent through its real production prompt, writes the report + baseline) and
— critically — that the deterministic scorers actually *catch a regression*, which
is the whole point of having a baseline.
"""

from __future__ import annotations

import pytest

from harness.bench import load_all, run_benchmark
from harness.bench.dataset import STEP_ROLES
from harness.bench.judge import RubricJudge
from harness.bench.runner import BenchRunner
from harness.bench.scorers import score_plan, score_spec
from harness.config import Settings
from harness.llm.fake_backend import FakeBackend
from harness.models import ClarifiedIntent, IntentItem, Plan, PlanStep, PRD, Requirement, Spec, ToolSpec


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def test_datasets_load_for_every_agent():
    cases = load_all()
    assert cases, "no benchmark cases found"
    agents = {c.agent for c in cases}
    assert agents == set(STEP_ROLES), f"missing datasets for {set(STEP_ROLES) - agents}"
    # Every case carries a rubric (the required hand-authoring).
    assert all(c.rubric for c in cases)


# --------------------------------------------------------------------------- #
# Runner (offline)
# --------------------------------------------------------------------------- #
def test_runner_scores_every_agent_offline():
    runner = BenchRunner(
        FakeBackend(), RubricJudge(FakeBackend(), count=2),
        agent_model="fake", judge_model="fake",
    )
    results = runner.run(load_all())
    assert {r.agent for r in results} == set(STEP_ROLES)
    for r in results:
        # Offline fixtures are internally consistent -> deterministic checks pass,
        # and the offline judge returns a clean pass.
        assert r.deterministic == 1.0, f"{r.agent} deterministic={r.deterministic}"
        assert r.rubric == 1.0
        assert r.composite == 1.0
        assert r.n_cases >= 1


# --------------------------------------------------------------------------- #
# Regression detection — the reason the benchmark exists
# --------------------------------------------------------------------------- #
def _intent() -> ClarifiedIntent:
    return ClarifiedIntent(
        task="t",
        items=[IntentItem(id="a", text="A"), IntentItem(id="b", text="B")],
        output_spec="CLI",
    )


def test_deterministic_scorer_catches_uncovered_intent():
    intent = _intent()
    good = Plan(summary="s", steps=[
        PlanStep(id="p1", description="do a", addresses=["a"]),
        PlanStep(id="p2", description="do b", addresses=["b"]),
    ])
    bad = Plan(summary="s", steps=[PlanStep(id="p1", description="do a", addresses=["a"])])

    good_pass = [c.passed for c in score_plan(good, {"clarify": intent})]
    bad_checks = score_plan(bad, {"clarify": intent})
    assert all(good_pass)
    # The 'covers_all_intent' check must fail when item 'b' is left unaddressed.
    failed = {c.name for c in bad_checks if not c.passed}
    assert "covers_all_intent" in failed


def test_deterministic_scorer_catches_stray_coverage_id():
    prd = PRD(overview="o", requirements=[Requirement(id="r-a", text="A", covers=["a"])])
    spec = Spec(overview="o", tools=[
        ToolSpec(name="op_a", description="d", covers=["r-a", "r-ghost"]),  # r-ghost doesn't exist
    ])
    failed = {c.name for c in score_spec(spec, {"prd": prd}) if not c.passed}
    assert "covers_valid_reqs" in failed


# --------------------------------------------------------------------------- #
# Report + baseline
# --------------------------------------------------------------------------- #
def test_run_benchmark_writes_report_and_baseline(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    results_dir = tmp_path / "results"

    report, json_path, md_path = run_benchmark(
        settings, live=False, update_baseline=True, results_dir=results_dir,
    )
    assert report.mode == "offline"
    assert json_path.exists() and md_path.exists()
    assert (results_dir / "baseline.json").exists()
    assert json_path.name.startswith("run-")

    md = md_path.read_text(encoding="utf-8")
    assert "Benchmark" in md and "Composite" in md
    # A second run diffs against the promoted baseline (unchanged -> no regression).
    report2, _, md2 = run_benchmark(settings, live=False, results_dir=results_dir)
    assert "vs baseline" in md2.read_text(encoding="utf-8")


def test_run_benchmark_agent_filter(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    report, _, _ = run_benchmark(
        settings, live=False, agents=["plan"], results_dir=tmp_path / "r",
    )
    assert {a.agent for a in report.agents} == {"plan"}

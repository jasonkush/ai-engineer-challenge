"""Benchmark reporting — JSON detail + a human report diffed against a baseline.

  * `write_run`        — full per-run detail to `results/run-<ts>.json` (gitignored)
                         and the human report to `results/latest.md`.
  * `load_baseline`    — the committed `results/baseline.json` (the reference point).
  * `promote_baseline` — copy a run to `baseline.json` (the `--update-baseline` path).

The report is multi-dimensional per the paper it was revised against: each agent
row carries the composite with a bootstrap 95% CI, deterministic/rubric splits,
inter-judge agreement, latency p50/p95, and $ cost. Below the table it
disaggregates the rubric per criterion, tallies a failure taxonomy, and states
the benchmark's limitations — so a number that moves is also explainable.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from .runner import RunReport

RESULTS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "results"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def load_baseline(results_dir: Path | None = None) -> RunReport | None:
    path = (results_dir or RESULTS_DIR) / "baseline.json"
    if not path.exists():
        return None
    try:
        return RunReport.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError:
        # A baseline written by an older report schema can't be diffed against;
        # treat it as absent (the next --update-baseline rewrites it new-shape).
        return None


def _delta(cur: float, base: float | None) -> str:
    if base is None:
        return "—"
    d = round(cur - base, 4)
    if abs(d) < 1e-4:
        return "–  0.00"
    arrow = "▲" if d > 0 else "▼"
    return f"{arrow} {d:+.2f}"


def render_markdown(report: RunReport, baseline: RunReport | None = None) -> str:
    base_by_agent = {a.agent: a for a in baseline.agents} if baseline else {}
    lines = [
        "# Benchmark — latest run",
        "",
        f"- **when:** {report.timestamp}",
        f"- **mode:** {report.mode}  ·  **agent model:** `{report.agent_model}`  ·  "
        f"**judge model:** `{report.judge_model}`",
        f"- **composite weighting:** {report.det_weight:.2f} deterministic / "
        f"{1 - report.det_weight:.2f} rubric  ·  **trials/case:** {report.trials}  ·  "
        f"**judges/case:** {report.judge_count}",
        f"- **run cost:** ${report.total_cost_usd:.4f}  "
        f"({report.total_input_tokens:,} in / {report.total_output_tokens:,} out tokens)",
    ]
    if report.mode == "offline":
        lines.append("- _offline run: deterministic scores are real; rubric is a "
                     "fixture (1.00) and cost is $0. Promote a `--live` run as the baseline._")
    if baseline:
        lines.append(f"- **baseline:** {baseline.timestamp} ({baseline.mode})")
    lines += [
        "",
        "| Agent | Role | Cases | Composite | 95% CI | Δ vs base | Det | Rubric | "
        "Judge agr | p50 s | p95 s | Cost $ |",
        "|---|---|--:|--:|:--:|:--:|--:|--:|--:|--:|--:|--:|",
    ]
    for a in report.agents:
        b = base_by_agent.get(a.agent)
        lo, hi = a.composite_ci
        lines.append(
            f"| `{a.agent}` | {a.role} | {a.n_cases} | {a.composite:.2f} | "
            f"[{lo:.2f}, {hi:.2f}] | {_delta(a.composite, b.composite if b else None)} | "
            f"{a.deterministic:.2f} | {a.rubric:.2f} | {a.judge_agreement:.2f} | "
            f"{a.latency_p50:.1f} | {a.latency_p95:.1f} | {a.cost_usd:.4f} |"
        )

    overall = (sum(a.composite for a in report.agents) / len(report.agents)) if report.agents else 0.0
    base_overall = None
    if baseline and baseline.agents:
        base_overall = sum(a.composite for a in baseline.agents) / len(baseline.agents)
    lines += [
        "",
        f"**Mean composite:** {overall:.2f}  ({_delta(overall, base_overall)} vs baseline)",
        "",
    ]

    # Per-criterion rubric breakdown — disaggregate, don't aggregate only.
    lines.append("## Rubric by criterion")
    for a in report.agents:
        if not a.per_criterion:
            continue
        lines.append(f"\n**`{a.agent}`**")
        for crit, score in sorted(a.per_criterion.items(), key=lambda kv: kv[1]):
            flag = "  ⚠️" if score <= 0.7 else ""
            lines.append(f"- {score:.2f} — {crit}{flag}")
    lines.append("")

    # Failure taxonomy — counts per categorical failure mode across all cases.
    tally: Counter[str] = Counter()
    for a in report.agents:
        for tag, n in a.failure_tags.items():
            tally[tag] += n
    lines.append("## Failure taxonomy")
    if tally:
        for tag, n in tally.most_common():
            lines.append(f"- **{tag}:** {n}")
    else:
        lines.append("- _none — no case tripped a failure category._")
    lines.append("")

    # Per-case attention: errors + failing checks + tags, so a regression is actionable.
    detail = []
    for a in report.agents:
        for c in a.cases:
            fails = [ch["name"] for ch in c.deterministic_checks if not ch["passed"]]
            if fails or c.error or c.failure_tags:
                bits = []
                if c.error:
                    bits.append(c.error)
                if fails:
                    bits.append("failed checks: " + ", ".join(fails))
                if c.failure_tags:
                    bits.append("tags: " + ", ".join(c.failure_tags))
                detail.append(f"- `{a.agent}/{c.case_id}` ({c.difficulty}) — " + "; ".join(bits))
    if detail:
        lines += ["## Attention", *detail, ""]

    lines += [
        "## Limitations",
        "- **Dataset size & coverage:** a few hand-authored cases per agent across a "
        "narrow band of build tasks; absolute scores are indicative, not population "
        "estimates. The CI reflects only the sampled cases.",
        "- **Single judge model:** the rubric is graded by one model "
        f"(`{report.judge_model}`) run as a self-consistency ensemble. *Judge agr* is "
        "intra-model agreement, not cross-model or human-validated agreement.",
        "- **Pricing is approximate and temporal:** $ figures use a static list-price "
        "table (`config.MODEL_PRICING`) and will drift as pricing changes.",
        "- **Single vendor / model:** one agent model under test; no cross-architecture "
        "or cross-provider comparison.",
        "",
    ]
    return "\n".join(lines)


def write_run(report: RunReport, results_dir: Path | None = None) -> tuple[Path, Path]:
    """Write the detail JSON + latest.md. Returns (json_path, md_path)."""

    root = results_dir or RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / f"run-{report.timestamp}.json"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path = root / "latest.md"
    md_path.write_text(render_markdown(report, load_baseline(root)), encoding="utf-8")
    return json_path, md_path


def promote_baseline(report: RunReport, results_dir: Path | None = None) -> Path:
    root = results_dir or RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / "baseline.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path

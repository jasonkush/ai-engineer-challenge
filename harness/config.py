"""Runtime configuration.

One model everywhere (PLAN §5 — LLM selection is explicitly not graded), but the
backend is pluggable and per-role effort/model are data, so swapping a role's
model later is a config change, not an architecture change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Haiku 4.5 for every agent — cheapest/fastest option, and the benchmark
# (benchmarks/results/haiku-thinking-implementer-only.md vs
# sonnet-thinking-enabled.md) showed it's competitive on the structured
# phases (clarify/plan/prd/spec). It's materially weaker on `implement`
# (rubric 0.45 vs 1.00) — the auditor's re-run loop is the safety net for
# that gap. Overridable via env without touching code.
DEFAULT_MODEL = os.environ.get("HARNESS_MODEL", "claude-haiku-4-5")

# Effort per role (PLAN §5 build notes): high for the reasoning-heavy gates,
# lower for mechanical steps. Independent of model choice.
ROLE_EFFORT: dict[str, str] = {
    "orchestrator": "high",
    "planner": "high",
    "prd": "medium",
    "spec": "medium",
    # The implementer emits the largest artifact (full file bodies). Adaptive
    # thinking spends from the same token budget as the output, so high effort
    # both slows the call and risks truncating the JSON (stop_reason=max_tokens
    # -> fixture fallback). The spec is already detailed, so medium effort is
    # plenty and leaves far more of the budget for actual code.
    "implementer": "medium",
    "auditor": "high",
    "web_research": "low",
}

# Explicit thinking-token budgets, keyed by the same low/medium/high levels as
# ROLE_EFFORT. Used only as a fallback for models that reject the `effort`
# output_config knob (Haiku — see AnthropicBackend._thinking_kwargs); adaptive
# thinking + effort remains the default path for models that support it.
THINKING_BUDGET_TOKENS: dict[str, int] = {
    "low": 4096,
    "medium": 10000,
    "high": 24000,
}


# Approximate Anthropic list prices in USD per 1M tokens, (input, output). Used
# only to attribute benchmark cost — the paper's cost-accuracy axis. These are a
# config constant precisely because, as the paper notes under limitations, API
# pricing is temporal: verify against current pricing before quoting a $ figure.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
# Fallback when a model id isn't in the table (Sonnet-class mid pricing).
_DEFAULT_PRICE = (3.0, 15.0)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost of a call, from MODEL_PRICING (0 for zero tokens, e.g. offline)."""

    p_in, p_out = MODEL_PRICING.get(model, _DEFAULT_PRICE)
    return round(input_tokens / 1e6 * p_in + output_tokens / 1e6 * p_out, 6)


@dataclass
class RetryPolicy:
    """Retry-policy-as-data so the engine stays Temporal-shaped (PLAN §1)."""

    max_attempts: int = 3
    # Per-step override, e.g. {"implement": 4}.
    per_step: dict[str, int] = field(default_factory=dict)

    def attempts_for(self, step_id: str) -> int:
        return self.per_step.get(step_id, self.max_attempts)


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    workspace: Path = Path(os.environ.get("HARNESS_WORKSPACE", "workspace"))
    db_path: Path | None = None  # defaults to <workspace>/state.sqlite
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    # 3 identical-prompt judges at high temperature == self-consistency (PLAN §2).
    judge_count: int = 3
    judge_temperature: float = 0.8
    # Sandbox backend: "subprocess" (always available) or "docker" (if present).
    sandbox_backend: str = os.environ.get("HARNESS_SANDBOX", "subprocess")
    # Whether the web-research agent may use real network egress (via the proxy).
    allow_network: bool = os.environ.get("HARNESS_ALLOW_NETWORK", "0") == "1"
    # Point the Anthropic SDK at any Anthropic-Messages-compatible endpoint
    # (e.g. a LiteLLM gateway) so model/provider routing lives in the gateway.
    # When set, requests still use the Messages API — full thinking/effort/parse
    # fidelity on Anthropic targets; the gateway translates/drops for others.
    base_url: str | None = os.environ.get("ANTHROPIC_BASE_URL") or None
    # Optional auth key sent to the gateway, when you want it distinct from a
    # real ANTHROPIC_API_KEY. Falls back to the SDK's normal key resolution.
    llm_api_key: str | None = os.environ.get("HARNESS_LLM_API_KEY") or None
    # Small, cheap model for the user-facing progress/plan summarizer. Haiku is
    # plenty for one-liners and keeps the running narration nearly free. (Note:
    # Haiku rejects the `effort` param, so the summarizer calls with a temperature
    # set, which disables thinking and skips effort — see AnthropicBackend.parse.)
    summarizer_model: str = os.environ.get("HARNESS_SUMMARIZER_MODEL", "claude-haiku-4-5")
    # Benchmark (harness/bench): the LLM-as-judge that scores agent output against
    # each case's rubric. Haiku is plenty for grading and keeps re-running the
    # benchmark cheap; it runs at a low temperature (disables thinking, skips
    # effort — Haiku-safe) so scores are stable run-to-run. `bench_det_weight` is
    # the deterministic share of the composite score (rest is the rubric).
    bench_judge_model: str = os.environ.get("HARNESS_BENCH_JUDGE_MODEL", "claude-haiku-4-5")
    bench_judge_count: int = int(os.environ.get("HARNESS_BENCH_JUDGE_COUNT", "3"))
    bench_judge_temperature: float = float(os.environ.get("HARNESS_BENCH_JUDGE_TEMP", "0.0"))
    bench_det_weight: float = float(os.environ.get("HARNESS_BENCH_DET_WEIGHT", "0.5"))
    # How many times each case is generated+scored. >1 captures run-to-run agent
    # variance (the bootstrap CI then spans cases × trials); 1 keeps a live
    # baseline cheap. The CI over cases is meaningful even at trials=1.
    bench_trials: int = int(os.environ.get("HARNESS_BENCH_TRIALS", "1"))

    def resolved_db_path(self) -> Path:
        return self.db_path or (self.workspace / "state.sqlite")

    def effort_for(self, role: str) -> str:
        return ROLE_EFFORT.get(role, "medium")


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))

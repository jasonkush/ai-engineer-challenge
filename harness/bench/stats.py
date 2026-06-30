"""Small, dependency-free statistics for the benchmark.

The literature review this benchmark was revised against (arXiv:2603.22651,
"Benchmarking Multi-Agent LLM Architectures") asks for two things a single mean
hides: **latency percentiles** (p50/p95, not a sum) and **95% confidence
intervals via bootstrap resampling**. Both are implemented here over the stdlib
so the benchmark needs nothing extra.
"""

from __future__ import annotations

import random


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0,1]). 0.0 for an empty list."""

    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def bootstrap_ci(
    values: list[float],
    *,
    weights: list[float] | None = None,
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the (optionally weighted) mean.

    Resamples the cases with replacement `n` times (the paper's n=1000) and takes
    the central 1-alpha quantile band of the resampled means. With <2 samples
    there is no spread to estimate, so the point value is returned as a degenerate
    interval — which is exactly the honest signal that a 2-case agent has no CI.
    """

    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (round(float(values[0]), 4), round(float(values[0]), 4))
    rng = random.Random(seed)
    w = weights or [1.0] * len(values)
    k = len(values)
    means: list[float] = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        num = sum(values[i] * w[i] for i in idx)
        den = sum(w[i] for i in idx)
        means.append(num / den if den else 0.0)
    return (round(percentile(means, alpha / 2), 4), round(percentile(means, 1 - alpha / 2), 4))

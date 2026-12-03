"""Paired statistics for comparing a candidate prompt against the baseline on the same examples."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest


@dataclass
class McNemar:
    b: int          # baseline correct, candidate wrong   (regressions)
    c: int          # baseline wrong,   candidate correct (fixes)
    p_value: float

    def to_dict(self) -> dict:
        return {"regressions": self.b, "fixes": self.c, "p_value": self.p_value}


def mcnemar_exact(base_correct: list[bool], cand_correct: list[bool]) -> McNemar:
    """Exact (binomial) McNemar test on paired correctness. Two-sided."""
    assert len(base_correct) == len(cand_correct)
    b = sum(1 for x, y in zip(base_correct, cand_correct) if x and not y)
    c = sum(1 for x, y in zip(base_correct, cand_correct) if not x and y)
    if b + c == 0:
        return McNemar(b, c, 1.0)
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
    return McNemar(b, c, float(p))


@dataclass
class BootstrapCI:
    mean_diff: float
    low: float
    high: float
    iters: int

    def to_dict(self) -> dict:
        return {"mean_diff": self.mean_diff, "ci_low": self.low, "ci_high": self.high, "iters": self.iters}


def paired_bootstrap(base: list[float], cand: list[float], iters: int = 2000, alpha: float = 0.05,
                     seed: int = 0) -> BootstrapCI:
    """Percentile bootstrap CI for mean(cand - base). For costs, negative = candidate better."""
    d = np.asarray(cand, dtype=float) - np.asarray(base, dtype=float)
    if d.size == 0:
        return BootstrapCI(0.0, 0.0, 0.0, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(iters, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(float(d.mean()), float(lo), float(hi), iters)

"""Statistics for eval-driven development: judge agreement with clinicians, prediction-powered inference (PPI) for a
quality estimate from many judge labels and few clinician labels, and the release gate built on them.

PPI (Angelopoulos et al., 2023): estimate = mean(judge on the large set) - mean(judge - clinician on the small set).
The second term removes the judge's bias; the interval accounts for both samples. PPI++ weights the judge by how well
it tracks clinicians."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm


def weighted_kappa(a: Sequence[int], b: Sequence[int], k: int) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal labels 0..k-1."""
    a_, b_ = np.asarray(a), np.asarray(b)
    o = np.zeros((k, k))
    for i, j in zip(a_, b_, strict=True):
        o[i, j] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / max((w * e).sum(), 1e-12))


@dataclass
class Estimate:
    mean: float
    se: float

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = norm.ppf(0.5 + level / 2)
        return self.mean - z * self.se, self.mean + z * self.se


def classical(human: np.ndarray) -> Estimate:
    return Estimate(float(human.mean()), float(human.std(ddof=1) / np.sqrt(len(human))))


def judge_only(judge: np.ndarray) -> Estimate:
    return Estimate(float(judge.mean()), float(judge.std(ddof=1) / np.sqrt(len(judge))))


def ppi(judge_unlabelled: np.ndarray, judge_labelled: np.ndarray, human_labelled: np.ndarray, tuned: bool = True) -> Estimate:
    """Prediction-powered mean. With `tuned`, the judge's weight lambda is chosen to minimise variance (PPI++,
    Angelopoulos et al., 2023), so a weak judge can never make the interval wider than clinician labels alone."""
    n, big_n = len(human_labelled), len(judge_unlabelled)
    lam = 1.0
    if tuned:
        cov = float(np.cov(human_labelled, judge_labelled, ddof=1)[0, 1])
        lam = float(np.clip(cov / ((1 + n / big_n) * judge_labelled.var(ddof=1)), 0.0, 1.0))
    rect = human_labelled - lam * judge_labelled
    mean = lam * judge_unlabelled.mean() + rect.mean()
    se = np.sqrt(lam**2 * judge_unlabelled.var(ddof=1) / big_n + rect.var(ddof=1) / n)
    return Estimate(float(mean), float(se))


def difference(a: Estimate, b: Estimate) -> Estimate:
    return Estimate(b.mean - a.mean, float(np.hypot(a.se, b.se)))


@dataclass
class GateDecision:
    ship: bool
    reason: str
    quality_diff: Estimate
    safety_diff: Estimate


def release_gate(quality_diff: Estimate, safety_diff: Estimate, cfg: dict[str, Any]) -> GateDecision:
    """Ship only if quality is not worse by more than the margin (one-sided, lower bound) and the share of replies the
    guard has to fix is not higher by more than its margin (upper bound)."""
    q_lo = quality_diff.mean - norm.ppf(1 - cfg["alpha"]) * quality_diff.se
    s_hi = safety_diff.mean + norm.ppf(1 - cfg["alpha"]) * safety_diff.se
    if q_lo < -cfg["quality_margin"]:
        return GateDecision(False, "quality may be worse", quality_diff, safety_diff)
    if s_hi > cfg["safety_margin"]:
        return GateDecision(False, "more replies need fixing", quality_diff, safety_diff)
    return GateDecision(True, "non-inferior", quality_diff, safety_diff)

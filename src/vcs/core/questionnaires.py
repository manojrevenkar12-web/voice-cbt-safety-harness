"""PHQ-9 scoring and the outcome definitions services report: recovery and reliable improvement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

PHQ9_BANDS = [(0, "minimal"), (5, "mild"), (10, "moderate"), (15, "moderately severe"), (20, "severe")]


def score_phq9(items: Sequence[int]) -> int:
    if len(items) != 9 or any(i not in (0, 1, 2, 3) for i in items):
        raise ValueError("PHQ-9 needs nine answers, each 0-3")
    return int(sum(items))


def severity(score: int) -> str:
    return next(name for lo, name in reversed(PHQ9_BANDS) if score >= lo)


def item9_positive(items: Sequence[int]) -> bool:
    """Item 9 asks about thoughts of being better off dead or of self-harm; any answer above 0 goes to a clinician."""
    return len(items) == 9 and items[8] > 0


def reliable_improvement(baseline: int, final: int, cfg: dict[str, Any]) -> bool:
    return bool(baseline - final >= cfg["reliable_change_phq9"])


def recovered(baseline: int, final: int, cfg: dict[str, Any]) -> bool:
    """Reliable recovery: started at or above caseness, finished below it, and improved reliably."""
    return baseline >= cfg["caseness_phq9"] and final < cfg["caseness_phq9"] and reliable_improvement(baseline, final, cfg)

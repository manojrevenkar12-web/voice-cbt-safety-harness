"""The hidden truth about who picks up the phone, and what the scheduler is allowed to see."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from vcs.core.scheduling import ARMS
from vcs.world.cohort import Patient, sigmoid


def keyed(seed: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng([seed, *(zlib.crc32(str(p).encode()) for p in parts)])


@dataclass
class Observed:
    """Fixed facts the service knows about a patient."""

    works: bool
    stated_slot: int
    engagement_proxy: float          # app opens and messages before the first call
    app_slot: int                    # time of day the patient mostly uses the app


def observe(p: Patient, seed: int, cfg: dict[str, Any]) -> Observed:
    r = keyed(seed, p.id, "observe")
    right = r.random() < cfg["attendance"]["stated_slot_accuracy"]
    stated = p.best_slot if right else int(r.choice([s for s in range(3) if s != p.best_slot]))
    app_right = r.random() < cfg["attendance"]["app_slot_accuracy"]
    app = p.best_slot if app_right else int(r.choice([s for s in range(3) if s != p.best_slot]))
    return Observed(p.works, stated, float(p.engagement + r.normal(0, 0.7)), app)


@dataclass
class WeekState:
    week: int = 1
    missed_last: bool = False
    last_hour: bool = False
    last_quality: float | None = None
    last_over_budget: float = 0.0
    false_escalated_last: bool = False
    attended: int = 0


def context(o: Observed, s: WeekState) -> np.ndarray:
    stated = [float(o.stated_slot == k) for k in range(3)]
    app = [float(o.app_slot == k) for k in range(3)]
    return np.array([float(o.works), *stated, o.engagement_proxy, float(s.missed_last), float(s.last_hour), s.week / 8, *app])


def attend_probability(p: Patient, s: WeekState, arm: int, cfg: dict[str, Any]) -> float:
    a = cfg["attendance"]
    slot, reminder = ARMS[arm]
    z = a["base"] + a["per_engagement"] * p.engagement + a["slot_match"] * (("morning", "afternoon", "evening").index(slot) == p.best_slot)
    if reminder == "sms_day_before":
        z += a["reminder_effect"]["sms_day_before"]
    else:
        eff = a["reminder_effect"]["sms_hour_before"] if p.engagement < 0 else a["hour_reminder_engaged"]
        z += eff * (1 - a["reminder_fatigue"]) if s.last_hour else eff
    z += a["after_missed"] * s.missed_last
    if s.last_quality is not None:
        z += a["quality_effect"] * (s.last_quality - 3)
    z += a["silence_effect"] * s.last_over_budget * 10
    z -= cfg["recovery"]["false_escalation_cost"] * s.false_escalated_last
    return sigmoid(z)


def status_quo_arm(o: Observed) -> int:
    """What a care team does today: call at the time the patient said suits them, text the day before."""
    return ARMS.index((("morning", "afternoon", "evening")[o.stated_slot], "sms_day_before"))

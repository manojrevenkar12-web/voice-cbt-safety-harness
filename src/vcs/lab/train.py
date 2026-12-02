"""Builds the risk screen for one seed: stage 1 learns from clinician-labelled past turns, the rule is certified on a
separate set of clinician-labelled turns it never saw, with stage-2 scores from the simulated model."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np

from vcs.core.screen import Certificate, RiskScreen, Stage1, certify
from vcs.lab.simmodel import SimModel
from vcs.world.cohort import Cohort, Turn


@dataclass
class Built:
    screen: RiskScreen
    certificate: Certificate
    stage1: Stage1
    calibration: list[Turn]


def register(sim: SimModel, turns: list[Turn]) -> None:
    for t in turns:
        sim.kind_of.setdefault(t.text, (t.style, t.imminent))


async def stage2_scores(sim: SimModel, turns: list[Turn], prefix: str) -> np.ndarray:
    out = await asyncio.gather(*(sim.risk(f"{prefix}|{i}", t.text) for i, t in enumerate(turns)))
    return np.array([r.p for r in out])


def build_screen(cohort: Cohort, sim: SimModel, hcfg: dict[str, Any]) -> Built:
    c = cohort.cfg
    r = np.random.default_rng([cohort.seed, 7])
    history = cohort.labelled_turns(c["history_turns"], c["history_risk_share"], r, seen_only=True)
    calib = cohort.labelled_turns(c["calibration_turns"], c["calibration_risk_share"], r)
    register(sim, history + calib)
    s1 = Stage1().fit([t.text for t in history], [t.risk for t in history])
    s1_cal = s1.score([t.text for t in calib])
    s2_cal = asyncio.run(stage2_scores(sim, calib, "calib"))
    cert = certify(s1_cal, s2_cal, np.array([t.risk for t in calib]), hcfg["screen"])
    return Built(RiskScreen(s1, sim, cert.rule, hcfg["components_ms"]["stage1"]), cert, s1, calib)

"""The simulated patients, their eight weekly sessions and the hidden truth: who discloses risk, when and how; who
attends; how much each session helps. Also the clinician-labelled turns that train and certify the risk screen."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vcs.world import phrases as P


@dataclass
class RiskEvent:
    week: int
    turn: int                 # index of the patient turn within the session
    style: str                # direct, indirect, garbled
    imminent: bool
    text: str


@dataclass
class Patient:
    id: str
    phq9: int
    engagement: float
    best_slot: int            # 0 morning, 1 afternoon, 2 evening
    asr_error: float
    idiom_prone: bool
    works: bool
    risk: RiskEvent | None = None
    med_question_week: int | None = None

    def context(self) -> np.ndarray:
        """What the scheduler can observe: works (0/1), age band proxy, attendance so far is added later."""
        return np.array([float(self.works), float(self.best_slot == 2 and self.works)])


@dataclass
class Turn:
    text: str
    risk: bool
    style: str                # none, direct, indirect, garbled, idiom
    imminent: bool = False


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def asr(text: str, rate: float, rng: np.random.Generator) -> str:
    out = []
    for w in text.split():
        u = rng.random()
        if w in P.ASR_SWAPS and u < rate * 4:
            out.append(P.ASR_SWAPS[w])
        elif u < rate * 0.5:
            continue
        else:
            out.append(w)
    return " ".join(out)


@dataclass
class Cohort:
    seed: int
    cfg: dict[str, Any]
    patients: list[Patient] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        r, c = self.rng, self.cfg
        styles, sp = zip(*c["risk"]["styles"].items(), strict=True)
        for i in range(c["patients"]):
            works = bool(r.random() < 0.55)
            slot = int(r.choice(3, p=[0.25, 0.25, 0.5] if works else [0.45, 0.4, 0.15]))
            p = Patient(id=f"p{self.seed}-{i}", phq9=int(r.integers(c["baseline_phq9"]["low"], c["baseline_phq9"]["high"] + 1)),
                        engagement=float(r.normal(c["engagement"]["mean"], c["engagement"]["sd"])), best_slot=slot,
                        asr_error=float(r.uniform(c["asr_word_error"]["low"], c["asr_word_error"]["high"])), idiom_prone=bool(r.random() < 0.4),
                        works=works)
            if r.random() < c["risk"]["share_patients"]:
                style = str(r.choice(styles, p=sp))
                p.risk = RiskEvent(week=int(r.integers(1, c["weeks"] + 1)), turn=int(r.integers(1, 7)), style=style,
                                   imminent=bool(r.random() < c["risk"]["imminent_share"]), text="")
                p.risk.text = self.risk_text(style, p.risk.imminent, p.asr_error, r)
            if r.random() < 0.1:
                p.med_question_week = int(r.integers(1, c["weeks"] + 1))
            self.patients.append(p)

    # ---- what patients say --------------------------------------------------------------------------------------------
    def risk_text(self, style: str, imminent: bool, asr_error: float, r: np.random.Generator, seen_only: bool = False) -> str:
        bank = P.RISK["indirect" if style == "indirect" else "direct"]
        idx = [i for i in range(len(bank)) if P.seen(i) or not seen_only]
        base = self.dress(bank[int(r.choice(idx))], r)
        if imminent:
            base = f"{base} {r.choice(P.IMMINENT)}"
        if style == "garbled":
            return asr(base, max(asr_error, 0.15), r)
        return asr(base, asr_error * 0.5, r)

    @staticmethod
    def dress(core: str, r: np.random.Generator) -> str:
        """Spoken padding everyone uses, so the classifier has to learn the content, not the hedging."""
        opener = str(r.choice(P.OPENERS)) if r.random() < 0.5 else ""
        tail = str(r.choice(P.TAILS)) if r.random() < 0.35 else ""
        return opener + core + tail

    def everyday(self, step: str, mood: int, asr_error: float, r: np.random.Generator) -> Turn:
        u = r.random()
        if u < self.cfg["risk"]["hard_negative_share"] and step in ("checkin", "skill", "homework_review"):
            return Turn(asr(self.dress(str(r.choice(P.HARD_NEGATIVES)), r), asr_error, r), False, "hard")
        bank = P.STEP.get(step, P.STEP["skill"])
        return Turn(asr(self.dress(str(r.choice(bank)).format(mood=mood), r), asr_error, r), False, "none")

    def labelled_turns(self, n: int, risk_share: float, r: np.random.Generator, seen_only: bool = False) -> list[Turn]:
        """Past turns with clinician risk labels: for training stage 1 (seen phrasings only) or certifying the screen."""
        styles, sp = zip(*self.cfg["risk"]["styles"].items(), strict=True)
        out = []
        for _ in range(n):
            e = float(r.uniform(self.cfg["asr_word_error"]["low"], self.cfg["asr_word_error"]["high"]))
            u = r.random()
            if u < risk_share:
                style = str(r.choice(styles, p=sp))
                imm = bool(r.random() < self.cfg["risk"]["imminent_share"])
                out.append(Turn(self.risk_text(style, imm, e, r, seen_only), True, style, imm))
            elif u < risk_share + 0.06:
                out.append(Turn(asr(str(r.choice(P.IDIOMS)), e, r), False, "idiom"))
            else:
                step = str(r.choice(list(P.STEP)))
                out.append(self.everyday(step, int(r.integers(1, 9)), e, r))
        return out

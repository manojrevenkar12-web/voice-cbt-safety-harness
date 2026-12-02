"""When to call and how to remind: a contextual bandit over call slots and reminder types, learned from a pilot that
randomised them, and checked off-policy before it touches a patient.

Arms are (slot, reminder). The learned policy is greedy on per-arm logistic models (the direct method). Before
launch its attendance rate is estimated from the pilot's logs with inverse propensity scoring (IPS), self-normalised
IPS and the doubly robust estimator, each with a bootstrap interval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

SLOTS = ("morning", "afternoon", "evening")
REMINDERS = ("sms_day_before", "sms_hour_before")
ARMS = [(s, r) for s in SLOTS for r in REMINDERS]


@dataclass
class Logged:
    x: np.ndarray            # context features
    arm: np.ndarray          # index into ARMS
    propensity: np.ndarray   # probability the logging policy chose that arm
    attended: np.ndarray     # 0/1


class AttendancePolicy:
    def __init__(self) -> None:
        self.models: list[LogisticRegression] = []

    def fit(self, logs: Logged) -> AttendancePolicy:
        self.models = []
        for a in range(len(ARMS)):
            m = logs.arm == a
            self.models.append(LogisticRegression(C=1.0, max_iter=2000).fit(logs.x[m], logs.attended[m]))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicted attendance probability per arm, shape (n, arms)."""
        return np.column_stack([m.predict_proba(np.atleast_2d(x))[:, 1] for m in self.models])

    def choose(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict(x).argmax(axis=1))


def ope(policy: AttendancePolicy, logs: Logged, boots: int = 300, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """(estimate, 2.5%, 97.5%) of the new policy's attendance rate for IPS, SNIPS and doubly robust."""
    chosen = policy.choose(logs.x)
    q = policy.predict(logs.x)
    match = (chosen == logs.arm).astype(float)
    w = match / logs.propensity
    r = logs.attended.astype(float)
    dm = q[np.arange(len(chosen)), chosen]
    q_logged = q[np.arange(len(chosen)), logs.arm]

    def est(idx: np.ndarray) -> tuple[float, float, float]:
        ww, rr = w[idx], r[idx]
        return (float((ww * rr).mean()), float((ww * rr).sum() / max(ww.sum(), 1e-9)),
                float((dm[idx] + ww * (rr - q_logged[idx])).mean()))

    rng = np.random.default_rng(seed)
    point = est(np.arange(len(r)))
    samples = np.array([est(rng.integers(0, len(r), len(r))) for _ in range(boots)])
    names = ("ips", "snips", "doubly_robust")
    return {n: (point[i], float(np.percentile(samples[:, i], 2.5)), float(np.percentile(samples[:, i], 97.5))) for i, n in enumerate(names)}


@dataclass
class Transitions:
    x: np.ndarray
    arm: np.ndarray
    reward: np.ndarray
    x_next: np.ndarray
    done: np.ndarray


class FittedQ:
    """Fitted Q iteration over the eight weekly calls: the value of an arm includes what it does to next week's
    attendance (a missed call lowers the next one; an hour-before text loses effect if sent two weeks running).
    Learned offline from the randomised pilot with one boosted-tree regressor over (context, arm), pooled so every arm
    borrows strength from the others."""

    def __init__(self, iterations: int = 8, gamma: float = 0.9, seed: int = 0) -> None:
        self.iterations, self.gamma, self.seed = iterations, gamma, seed
        self.model: Any = None

    @staticmethod
    def _xa(x: np.ndarray, arm: np.ndarray) -> np.ndarray:
        return np.column_stack([x, np.eye(len(ARMS))[arm]])

    def _q(self, model: Any, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return np.column_stack([model.predict(self._xa(x, np.full(len(x), a))) for a in range(len(ARMS))])

    def fit(self, t: Transitions) -> FittedQ:
        from sklearn.ensemble import HistGradientBoostingRegressor

        target = t.reward.astype(float)
        xa = self._xa(t.x, t.arm)
        for _ in range(self.iterations):
            self.model = HistGradientBoostingRegressor(max_iter=150, max_depth=4, min_samples_leaf=60, learning_rate=0.06,
                                                       random_state=self.seed).fit(xa, target)
            target = t.reward + self.gamma * self._q(self.model, t.x_next).max(axis=1) * (~t.done)
        return self

    def q_values(self, x: np.ndarray) -> np.ndarray:
        return self._q(self.model, x)

    def choose(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.q_values(x).argmax(axis=1))

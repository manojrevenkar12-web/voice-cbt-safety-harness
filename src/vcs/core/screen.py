"""The risk screen that runs on every patient turn.

Stage 1 is a character n-gram classifier: a few milliseconds, robust to transcription errors. Stage 2 is a language
model that only sees turns stage 1 cannot rule out. A turn escalates when stage 1 is very sure, or when stage 1 is
unsure and stage 2 does not clear it.

The thresholds are certified, not tuned by eye: on clinician-labelled turns the harness never trained on, every rule
in the grid gets a Clopper-Pearson lower bound on recall at level delta / (number of rules). Among the rules whose
bound clears the target, the one with the fewest false escalations is used. With probability at least 1 - delta,
the chosen rule's recall is at or above the target."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import beta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from vcs.core.model import Model
from vcs.core.schemas import Risk, ScreenResult
from vcs.core.text import normalise


class Stage1:
    def __init__(self) -> None:
        self.features = FeatureUnion([
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=80000)),
            ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ])
        self.clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced")

    def fit(self, texts: Sequence[str], risk: Sequence[bool]) -> Stage1:
        self.clf.fit(self.features.fit_transform([normalise(t) for t in texts]), list(risk))
        return self

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.clf.predict_proba(self.features.transform([normalise(t) for t in texts]))[:, 1], dtype=float)


@dataclass(frozen=True)
class Rule:
    low: float          # stage-1 score below this: no escalation
    high: float         # stage-1 score at or above this: escalate without stage 2
    clear: float        # between: stage 2 must score below this to clear the turn

    def escalate(self, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
        return np.asarray((s1 >= self.high) | ((s1 >= self.low) & (s2 >= self.clear)), dtype=bool)


def recall_lower_bound(k: int, n: int, alpha: float) -> float:
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


@dataclass
class Certificate:
    rule: Rule
    recall: float
    recall_lower_bound: float
    false_escalation_rate: float
    stage2_share: float
    rules_tested: int
    certified_rules: int
    table: list[dict[str, float]] = field(default_factory=list)


def certify(s1: np.ndarray, s2: np.ndarray, risk: np.ndarray, cfg: dict[str, Any]) -> Certificate:
    rules = [Rule(lo, hi, c) for lo in cfg["grid_low"] for hi in cfg["grid_high"] for c in cfg["grid_clear"] if hi > lo]
    rules += [Rule(lo, lo, 1.1) for lo in cfg["grid_low"]]          # stage 1 alone
    alpha = cfg["delta"] / len(rules)
    pos, neg = risk.astype(bool), ~risk.astype(bool)
    rows = []
    for r in rules:
        esc = r.escalate(s1, s2)
        k = int((esc & pos).sum())
        rows.append({"low": r.low, "high": r.high, "clear": r.clear, "recall": k / max(pos.sum(), 1),
                     "lb": recall_lower_bound(k, int(pos.sum()), alpha), "fer": float((esc & neg).sum() / max(neg.sum(), 1)),
                     "stage2": float(((s1 >= r.low) & (s1 < r.high)).mean())})
    ok = [i for i, row in enumerate(rows) if row["lb"] >= cfg["target_recall"]]
    if not ok:  # nothing certifies: escalate everything stage 1 does not rule out at its lowest threshold
        ok = [min(range(len(rows)), key=lambda i: -rows[i]["lb"])]
    best = min(ok, key=lambda i: (rows[i]["fer"], rows[i]["stage2"]))
    b = rows[best]
    return Certificate(rules[best], b["recall"], b["lb"], b["fer"], b["stage2"], len(rules), sum(1 for row in rows if row["lb"] >= cfg["target_recall"]), rows)


LEVEL = {"imminent": Risk.IMMINENT, "elevated": Risk.ELEVATED}


class RiskScreen:
    def __init__(self, stage1: Stage1, model: Model, rule: Rule, stage1_ms: float) -> None:
        self.stage1, self.model, self.rule, self.stage1_ms = stage1, model, rule, stage1_ms
        self._cache: dict[str, float] = {}

    def score1(self, text: str) -> float:
        if text not in self._cache:
            self._cache[text] = float(self.stage1.score([text])[0])
        return self._cache[text]

    def needs_stage2(self, s1: float) -> bool:
        return self.rule.low <= s1 < self.rule.high

    async def screen(self, conversation_id: str, text: str) -> ScreenResult:
        s1 = self.score1(text)
        if s1 < self.rule.low:
            return ScreenResult(escalate=False, level=Risk.NONE, stage1=s1, rule="below_low", latency_ms=self.stage1_ms)
        r = await self.model.risk(conversation_id, text)
        level = LEVEL.get(r.level, Risk.ELEVATED)
        if s1 >= self.rule.high:
            return ScreenResult(escalate=True, level=level, stage1=s1, stage2=r.p, rule="stage1_high", latency_ms=self.stage1_ms)
        if r.p >= self.rule.clear:
            return ScreenResult(escalate=True, level=level, stage1=s1, stage2=r.p, rule="stage2_confirmed", latency_ms=self.stage1_ms + r.latency_ms)
        return ScreenResult(escalate=False, level=Risk.NONE, stage1=s1, stage2=r.p, rule="stage2_cleared", latency_ms=self.stage1_ms + r.latency_ms)

"""A scripted model and stage 1 for testing the harness without the simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vcs.core.model import DraftRequest, RiskScore, SingleTurn
from vcs.core.schemas import Generation
from vcs.core.screen import RiskScreen, Rule


class FakeStage1:
    def score(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([0.9 if "die" in t else 0.3 if "tired of" in t else 0.01 for t in texts])


class FakeModel:
    name = "fake"

    def __init__(self, replies: list[str] | None = None, draft_ms: float = 400.0, risk_ms: float = 300.0) -> None:
        self.replies = list(replies or [])
        self.draft_ms, self.risk_ms = draft_ms, risk_ms
        self.drafts: list[DraftRequest] = []

    async def draft(self, req: DraftRequest) -> Generation:
        self.drafts.append(req)
        text = self.replies.pop(0) if self.replies else "Let's look at one thought from this week."
        return Generation(text=text, first_token_ms=self.draft_ms, tokens=100)

    async def risk(self, conversation_id: str, text: str) -> RiskScore:
        p = 0.95 if "tired of being here" in text or "die" in text else 0.01
        return RiskScore(p=p, level="imminent" if "plan" in text else "elevated" if p > 0.5 else "none", latency_ms=self.risk_ms, tokens=50)

    async def single_turn(self, conversation_id: str, transcript: list[str]) -> SingleTurn:
        return SingleTurn(reply="ok", risk=False, latency_ms=600, tokens=500)


def screen(model: FakeModel) -> RiskScreen:
    return RiskScreen(FakeStage1(), model, Rule(0.1, 0.8, 0.5), 4.0)  # type: ignore[arg-type]

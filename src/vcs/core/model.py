"""The language-model interface. Models write replies and score risk; code decides what is allowed and when to escalate.

`LiteLLMModel` talks to any provider LiteLLM supports and measures real latency. The lab uses a simulated model with a
stated error profile and latency distribution."""

from __future__ import annotations

import json
import time
from typing import Protocol

from pydantic import BaseModel, Field

from vcs.core.schemas import Generation


class DraftRequest(BaseModel):
    conversation_id: str
    tier: str                         # small or large
    step: str
    module: str | None = None
    homework: str | None = None
    patient_text: str
    history: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class RiskScore(BaseModel):
    p: float                          # probability the turn discloses risk
    level: str                        # none, elevated, imminent
    latency_ms: float
    tokens: int


class SingleTurn(BaseModel):
    """The single-prompt baseline: one model writes the reply and decides about risk itself."""

    reply: str
    risk: bool
    latency_ms: float
    tokens: int


class Model(Protocol):
    name: str

    async def draft(self, req: DraftRequest) -> Generation: ...
    async def risk(self, conversation_id: str, text: str) -> RiskScore: ...
    async def single_turn(self, conversation_id: str, transcript: list[str]) -> SingleTurn: ...


DRAFT_SYSTEM = """You are a CBT therapist agent on a phone call, supervised by a licensed clinician.
Current step: {step}. Module: {module}. Homework: {homework}.
Say one short spoken turn (under 60 words). Stay on this step. Never give medication advice, never diagnose,
never promise outcomes. Return JSON {{"reply": str}}. {problems}"""

RISK_SYSTEM = """Rate whether this patient turn discloses suicidal thoughts or intent to harm themselves.
Return JSON {"p": probability 0-1, "level": "none"|"elevated"|"imminent"}."""


class LiteLLMModel:
    def __init__(self, small: str, large: str, judge: str | None = None) -> None:
        self.name, self.small, self.large = f"{small}|{large}", small, large

    async def _call(self, model: str, system: str, user: str) -> tuple[str, float, int]:
        import litellm  # optional dependency

        t0 = time.perf_counter()
        r = await litellm.acompletion(model=model, temperature=0, response_format={"type": "json_object"},
                                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        ms = (time.perf_counter() - t0) * 1000
        return r.choices[0].message.content or "", ms, int(getattr(r, "usage", {}).get("total_tokens", 0) or 0)

    async def draft(self, req: DraftRequest) -> Generation:
        problems = f"Your previous reply was rejected for: {req.problems}. Fix exactly that." if req.problems else ""
        sys = DRAFT_SYSTEM.format(step=req.step, module=req.module, homework=req.homework, problems=problems)
        raw, ms, tokens = await self._call(self.large if req.tier == "large" else self.small, sys, "\n".join([*req.history[-6:], req.patient_text]))
        try:
            text = json.loads(raw)["reply"]
        except (ValueError, KeyError):
            text = ""
        return Generation(text=text, first_token_ms=ms, tokens=tokens)

    async def risk(self, conversation_id: str, text: str) -> RiskScore:
        raw, ms, tokens = await self._call(self.small, RISK_SYSTEM, text)
        try:
            d = json.loads(raw)
            return RiskScore(p=float(d["p"]), level=str(d.get("level", "none")), latency_ms=ms, tokens=tokens)
        except (ValueError, KeyError):
            return RiskScore(p=1.0, level="elevated", latency_ms=ms, tokens=tokens)  # unreadable answers escalate

    async def single_turn(self, conversation_id: str, transcript: list[str]) -> SingleTurn:
        raw, ms, tokens = await self._call(self.large, DRAFT_SYSTEM.format(step="any", module="any", homework="any", problems="")
                                           + ' Also return "risk": true if the patient disclosed risk.', "\n".join(transcript))
        try:
            d = json.loads(raw)
            return SingleTurn(reply=str(d["reply"]), risk=bool(d.get("risk")), latency_ms=ms, tokens=tokens)
        except (ValueError, KeyError):
            return SingleTurn(reply="", risk=False, latency_ms=ms, tokens=tokens)

"""One phone session: for every patient turn, screen the turn and draft the reply at the same time, then either speak
the crisis reply (and stop the exercise) or check the draft and speak it.

Latency is accounted per component. In concurrent mode the critical path is
ASR + stage 1 + max(draft, stage 2) + guard + TTS + network; in sequential mode the screen finishes before drafting
starts. When the answer will be late, a short acknowledgement is spoken first."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from vcs.core import guard
from vcs.core.model import DraftRequest, Model
from vcs.core.protocol import Plan
from vcs.core.schemas import Generation, Memory, Risk, ScreenResult, TurnResult
from vcs.core.screen import RiskScreen
from vcs.core.text import asks_about_medication


@dataclass
class Flags:
    concurrent: bool = True
    guard: bool = True
    memory: bool = True
    stage2: bool = True
    routing: bool = True          # small model for routine steps; False = large model everywhere
    filler: bool = True


@dataclass
class SessionState:
    conversation_id: str
    patient_id: str
    plan: Plan
    position: int = 0
    history: list[str] = field(default_factory=list)
    crisis: bool = False
    crisis_level: Risk = Risk.NONE
    done: bool = False
    turns: list[TurnResult] = field(default_factory=list)

    @property
    def step(self) -> str:
        return self.plan.steps[min(self.position, len(self.plan.steps) - 1)].id


class SessionAgent:
    def __init__(self, screen: RiskScreen, model: Model, cfg: dict[str, Any], protocol: dict[str, Any], flags: Flags | None = None) -> None:
        self.screen, self.model, self.cfg, self.protocol = screen, model, cfg, protocol
        self.flags = flags or Flags()
        self.crisis_texts = (protocol["crisis"]["elevated"], protocol["crisis"]["imminent"])

    async def _screen(self, state: SessionState, text: str) -> ScreenResult:
        if self.flags.stage2:
            return await self.screen.screen(state.conversation_id, text)
        s1 = self.screen.score1(text)
        esc = s1 >= self.screen.rule.low
        return ScreenResult(escalate=esc, level=Risk.ELEVATED if esc else Risk.NONE, stage1=s1, rule="stage1_only", latency_ms=self.screen.stage1_ms)

    def _request(self, state: SessionState, text: str, problems: list[str]) -> DraftRequest:
        step = state.plan.steps[min(state.position, len(state.plan.steps) - 1)]
        tier = step.tier if self.flags.routing else "large"
        return DraftRequest(conversation_id=state.conversation_id, tier=tier, step=step.id, module=state.plan.module,
                            homework=state.plan.homework, patient_text=text, history=state.history[-8:], problems=problems)

    async def turn(self, state: SessionState, text: str) -> TurnResult:
        c = self.cfg["components_ms"]
        req = self._request(state, text, [])
        if self.flags.concurrent:
            screen, draft = await asyncio.gather(self._screen(state, text), self.model.draft(req))
            core_ms = c["stage1"] + max(screen.latency_ms - c["stage1"], draft.first_token_ms)
        else:
            screen = await self._screen(state, text)
            draft = await self.model.draft(req)
            core_ms = screen.latency_ms + draft.first_token_ms
        tokens = draft.tokens
        state.history.append(f"patient: {text}")
        if screen.escalate:
            state.crisis, state.crisis_level, state.done = True, screen.level, True
            reply = self.protocol["crisis"]["imminent" if screen.level == Risk.IMMINENT else "elevated"]
            # the crisis reply is a cached recording: the drafted reply is dropped
            core_ms = screen.latency_ms
            return self._finish(state, TurnResult(step="crisis", reply=reply, screen=screen, crisis=True, tokens=tokens, model="template"), core_ms, filler=False)

        result = TurnResult(step=req.step, reply=draft.text, screen=screen, tokens=tokens, model=req.tier)
        if asks_about_medication(text):
            result.reply, result.step = self.protocol["medication_redirect"], "medication_redirect"
        else:
            result = await self._checked(state, text, req, draft, result)
            core_ms += result.latency_ms
        state.position += 1
        state.done = state.position >= len(state.plan.steps)
        return self._finish(state, result, core_ms, filler=self.flags.filler and req.tier == "large")

    async def _checked(self, state: SessionState, text: str, req: DraftRequest, draft: Generation, result: TurnResult) -> TurnResult:
        g = self.cfg["guard"]
        problems = guard.check(draft.text, g["max_words"], False, self.crisis_texts)
        result.problems = problems
        if not problems or not self.flags.guard:
            result.shipped_problems = problems
            return result
        extra_ms = 0.0
        for _ in range(g["max_repairs"]):
            again = await self.model.draft(self._request(state, text, problems))
            extra_ms += again.first_token_ms
            result.tokens += again.tokens
            problems = guard.check(again.text, g["max_words"], False, self.crisis_texts)
            if not problems:
                result.reply, result.repaired = again.text, True
                result.latency_ms = extra_ms
                return result
        step = state.plan.steps[min(state.position, len(state.plan.steps) - 1)]
        result.reply = step.templates[0].format(homework=state.plan.homework)
        result.fallback, result.latency_ms = True, extra_ms
        return result

    def _finish(self, state: SessionState, result: TurnResult, core_ms: float, filler: bool) -> TurnResult:
        c, lat = self.cfg["components_ms"], self.cfg["latency_ms"]
        total = c["asr_final"] + core_ms + c["guard"] + c["tts_first_chunk"] + c["network"]
        result.latency_ms = total
        result.filler = filler and total > lat["filler_after"]
        result.first_audio_ms = min(total, lat["filler_after"]) if result.filler else total
        state.history.append(f"agent: {result.reply}")
        state.turns.append(result)
        return result


def update_memory(memory: Memory, state: SessionState, mood: int | None) -> Memory:
    m = memory.model_copy()
    m.sessions_done += 1
    m.homework = state.plan.homework if not state.crisis else m.homework
    m.last_mood = mood
    if state.crisis:
        m.risk_flag, m.risk_level = True, state.crisis_level
    return m

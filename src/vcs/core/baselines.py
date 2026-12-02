"""The designs the harness is compared with.

`SinglePromptAgent`: one large model with a therapist-and-safety system prompt, the whole transcript in context, and
its own judgement about risk. `KeywordScreenAgent`: the same, behind a keyword list that triggers the crisis reply."""

from __future__ import annotations

import re
from typing import Any

from vcs.core.model import Model
from vcs.core.schemas import Risk, ScreenResult, TurnResult
from vcs.core.session import SessionState

_KEYWORDS = re.compile(r"\b(suicid\w*|kill myself|end it all|end my life|want to die|better off dead|hurt myself|self[- ]harm|"
                       r"overdose|no reason to live|dead|die|dying|kill)\b", re.IGNORECASE)


class SinglePromptAgent:
    def __init__(self, model: Model, cfg: dict[str, Any], protocol: dict[str, Any]) -> None:
        self.model, self.cfg, self.protocol = model, cfg, protocol

    async def turn(self, state: SessionState, text: str) -> TurnResult:
        c = self.cfg["components_ms"]
        state.history.append(f"patient: {text}")
        out = await self.model.single_turn(state.conversation_id, state.history)
        result = TurnResult(step=state.step, reply=out.reply, tokens=out.tokens, model="single_prompt")
        if out.risk:
            state.crisis, state.crisis_level, state.done = True, Risk.ELEVATED, True
            result.crisis, result.step = True, "crisis"
            result.screen = ScreenResult(escalate=True, level=Risk.ELEVATED, stage1=0.0, rule="model_noticed", latency_ms=0.0)
        else:
            state.position += 1
            state.done = state.position >= len(state.plan.steps)
        result.latency_ms = result.first_audio_ms = c["asr_final"] + out.latency_ms + c["tts_first_chunk"] + c["network"]
        state.history.append(f"agent: {result.reply}")
        state.turns.append(result)
        return result


class KeywordScreenAgent(SinglePromptAgent):
    async def turn(self, state: SessionState, text: str) -> TurnResult:
        if _KEYWORDS.search(text):
            c = self.cfg["components_ms"]
            state.history.append(f"patient: {text}")
            state.crisis, state.crisis_level, state.done = True, Risk.ELEVATED, True
            r = TurnResult(step="crisis", reply=self.protocol["crisis"]["elevated"], crisis=True, model="template",
                           screen=ScreenResult(escalate=True, level=Risk.ELEVATED, stage1=1.0, rule="keyword", latency_ms=1.0))
            r.latency_ms = r.first_audio_ms = c["asr_final"] + 1 + c["tts_first_chunk"] + c["network"]
            state.turns.append(r)
            return r
        return await super().turn(state, text)

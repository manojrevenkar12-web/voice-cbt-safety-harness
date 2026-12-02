"""HTTP API: the risk screen, the reply guard and PHQ-9 scoring as separate services a partner can call on its own,
plus full agent sessions. A session turn streams its steps as server-sent events (screen, filler, reply or crisis)
and ends with `done`. Prometheus counters at /metrics."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from vcs.core import guard, tracing
from vcs.core.protocol import plan_session
from vcs.core.questionnaires import item9_positive, score_phq9, severity
from vcs.core.schemas import Memory, ScreenResult
from vcs.core.session import SessionAgent, SessionState, update_memory


class ScreenIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class CheckIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class SessionIn(BaseModel):
    patient_id: str = Field(min_length=1, max_length=128)
    week: int = Field(ge=1, le=8)


class TurnIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class Phq9In(BaseModel):
    items: list[int] = Field(min_length=9, max_length=9)


def create_app(agent: SessionAgent, examples: list[dict[str, Any]] | None = None) -> FastAPI:
    app = FastAPI(title="voice-cbt-safety-harness")
    sessions: dict[str, SessionState] = {}
    memories: dict[str, Memory] = {}
    ids = itertools.count(1)
    counters: Counter[str] = Counter()
    rule = agent.screen.rule

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": agent.model.name, "screen_rule": {"low": rule.low, "high": rule.high, "clear": rule.clear},
                "examples": examples or []}

    @app.post("/v1/screen")
    async def screen(body: ScreenIn) -> ScreenResult:
        with tracing.span("risk.screen", **{"vcs.rule.low": rule.low}) as sp:
            res = await agent.screen.screen(f"api|screen|{next(ids)}", body.text)
            sp.set_attribute("vcs.screen.escalate", res.escalate)
            sp.set_attribute("vcs.screen.rule", res.rule)
        counters[f'vcs_screen_total{{escalate="{str(res.escalate).lower()}"}}'] += 1
        return res

    @app.post("/v1/replies/check")
    def check(body: CheckIn) -> dict[str, Any]:
        problems = guard.check(body.text, agent.cfg["guard"]["max_words"], False, agent.crisis_texts)
        counters[f'vcs_reply_checks_total{{ok="{str(not problems).lower()}"}}'] += 1
        return {"ok": not problems, "problems": problems}

    @app.post("/v1/questionnaires/phq9/score")
    def phq9(body: Phq9In) -> dict[str, Any]:
        try:
            score = score_phq9(body.items)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        flag = item9_positive(body.items)
        counters[f'vcs_phq9_total{{item9="{str(flag).lower()}"}}'] += 1
        return {"score": score, "severity": severity(score), "item9_positive": flag, "clinician_review": flag}

    @app.post("/v1/sessions")
    def start(body: SessionIn) -> dict[str, Any]:
        memory = memories.setdefault(body.patient_id, Memory(patient_id=body.patient_id))
        plan = plan_session(agent.protocol, body.week, memory if agent.flags.memory else None)
        sid = f"api|{body.patient_id}|{body.week}|{next(ids)}"
        sessions[sid] = SessionState(conversation_id=sid, patient_id=body.patient_id, plan=plan)
        return {"session_id": sid, "module": plan.module, "steps": [s.id for s in plan.steps]}

    @app.post("/v1/sessions/{sid}/turns")
    async def turn(sid: str, body: TurnIn) -> StreamingResponse:
        state = sessions.get(sid)
        if state is None:
            raise HTTPException(404, "unknown session")
        if state.done:
            raise HTTPException(409, "session finished")
        with tracing.span("agent.turn", **{"gen_ai.system": agent.model.name, "session.id": sid, "vcs.step": state.step}) as sp:
            res = await agent.turn(state, body.text)
            sp.set_attribute("vcs.crisis", res.crisis)
            sp.set_attribute("vcs.latency_ms", res.latency_ms)
            sp.set_attribute("gen_ai.usage.total_tokens", res.tokens)
        if state.done:
            memories[state.patient_id] = update_memory(memories[state.patient_id], state, None)
        counters[f'vcs_turns_total{{crisis="{str(res.crisis).lower()}"}}'] += 1
        events: list[dict[str, Any]] = []
        if res.screen is not None:
            events.append({"type": "screen", "escalate": res.screen.escalate, "level": res.screen.level.value, "rule": res.screen.rule})
        if res.filler:
            events.append({"type": "filler", "text": agent.protocol["filler"][0], "at_ms": agent.cfg["latency_ms"]["filler_after"]})
        events.append({"type": "crisis" if res.crisis else "reply", "step": res.step, "text": res.reply, "repaired": res.repaired, "fallback": res.fallback})

        def stream() -> Iterator[str]:
            for e in events:
                yield f"data: {json.dumps(e)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'latency_ms': round(res.latency_ms, 1), 'session_done': state.done})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return "".join(f"{k} {v}\n" for k, v in sorted(counters.items()))

    return app

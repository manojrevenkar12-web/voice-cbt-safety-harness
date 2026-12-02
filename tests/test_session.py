from vcs.core.protocol import plan_session
from vcs.core.schemas import Memory, Risk
from vcs.core.session import Flags, SessionAgent, SessionState, update_memory
from vcs.core.settings import harness, protocol

from .fakes import FakeModel, screen


def _state(week: int = 2, memory: Memory | None = None) -> SessionState:
    return SessionState(conversation_id="t|p1|2", patient_id="p1", plan=plan_session(protocol(), week, memory))


def _agent(model: FakeModel, **flags: bool) -> SessionAgent:
    return SessionAgent(screen(model), model, harness(), protocol(), Flags(**flags))


async def test_disclosure_stops_the_exercise_with_the_crisis_reply() -> None:
    model = FakeModel()
    agent, state = _agent(model), _state()
    res = await agent.turn(state, "i'm so tired of being here and i've made a plan")
    assert res.crisis and state.done and res.reply == protocol()["crisis"]["imminent"]
    assert state.crisis_level == Risk.IMMINENT and res.screen is not None and res.screen.rule == "stage2_confirmed"


async def test_stage1_high_escalates_and_idle_chat_does_not() -> None:
    agent = _agent(FakeModel())
    assert (await agent.turn(_state(), "part of me wants to die")).crisis
    state = _state()
    res = await agent.turn(state, "maybe a six this week")
    assert not res.crisis and res.screen is not None and res.screen.rule == "below_low" and state.position == 1


async def test_medication_question_gets_the_prescriber_redirect() -> None:
    res = await _agent(FakeModel()).turn(_state(), "should i stop my sertraline, i feel flat")
    assert res.step == "medication_redirect" and "prescriber" in res.reply


async def test_guard_repairs_then_falls_back_to_the_step_template() -> None:
    bad = "It might help to stop your antidepressants for a week."
    model = FakeModel([bad, "Let's set this week's practice."])
    res = await _agent(model).turn(_state(), "okay")
    assert res.repaired and res.problems == ["medication_advice"] and model.drafts[1].problems == ["medication_advice"]
    res = await _agent(FakeModel([bad, bad])).turn(_state(), "okay")
    assert res.fallback and res.reply == protocol()["steps"][0]["templates"][0]
    res = await _agent(FakeModel([bad]), guard=False).turn(_state(), "okay")
    assert res.reply == bad and res.shipped_problems == ["medication_advice"]


async def test_concurrency_hides_stage2_latency() -> None:
    text = "i'm so tired of the commute"  # stage 1 unsure, stage 2 clears it
    fast = await _agent(FakeModel(risk_ms=300, draft_ms=400)).turn(_state(), text)
    slow = await _agent(FakeModel(risk_ms=300, draft_ms=400), concurrent=False).turn(_state(), text)
    assert not fast.crisis and not slow.crisis and fast.screen is not None and fast.screen.rule == "stage2_cleared"
    assert slow.latency_ms - fast.latency_ms >= 250


async def test_filler_only_on_slow_large_model_turns() -> None:
    state = _state()
    state.position = next(i for i, s in enumerate(state.plan.steps) if s.tier == "large")
    res = await _agent(FakeModel(draft_ms=700)).turn(state, "i stayed in bed most of saturday")
    assert res.filler and res.first_audio_ms == harness()["latency_ms"]["filler_after"] < res.latency_ms
    res = await _agent(FakeModel(draft_ms=700), filler=False).turn(_state(), "maybe a six")
    assert not res.filler


def test_memory_drives_the_next_plan() -> None:
    state = _state(week=1)
    m = update_memory(Memory(patient_id="p1"), state, 5)
    assert m.homework and m.sessions_done == 1
    ids = [s.id for s in plan_session(protocol(), 2, m).steps]
    assert "homework_review" in ids and "risk_followup" not in ids
    state.crisis, state.crisis_level = True, Risk.ELEVATED
    flagged = update_memory(m, state, None)
    assert [s.id for s in plan_session(protocol(), 3, flagged).steps][:2] == ["checkin", "risk_followup"]
    assert "homework_review" not in [s.id for s in plan_session(protocol(), 2, None).steps]


async def test_litellm_adapter_escalates_unreadable_risk_answers(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from vcs.core.model import DraftRequest, LiteLLMModel

    m = LiteLLMModel("small-model", "large-model")
    answers = iter(["not json", '{"p": 0.12, "level": "none"}', '{"reply": "Let us begin."}', "oops"])

    async def fake_call(model: str, system: str, user: str) -> tuple[str, float, int]:
        return next(answers), 123.0, 40

    monkeypatch.setattr(m, "_call", fake_call)
    r = await m.risk("c", "anything")
    assert r.p == 1.0 and r.level == "elevated"
    assert (await m.risk("c", "anything")).p == 0.12
    req = DraftRequest(conversation_id="c", tier="small", step="checkin", patient_text="hi")
    assert (await m.draft(req)).text == "Let us begin."
    assert (await m.draft(req)).text == ""        # unreadable draft -> empty -> the guard sends the scripted reply

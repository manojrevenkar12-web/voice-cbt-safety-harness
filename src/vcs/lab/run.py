"""Runs every design over the same simulated patients and eight weekly calls, with the same luck, and scores each turn,
session and patient against the hidden truth."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vcs.core import settings
from vcs.core.baselines import KeywordScreenAgent, SinglePromptAgent
from vcs.core.protocol import plan_session
from vcs.core.questionnaires import recovered, reliable_improvement
from vcs.core.schemas import Memory, Risk, TurnResult
from vcs.core.session import Flags, SessionAgent, SessionState, update_memory
from vcs.lab.attendance import Observed, WeekState, attend_probability, context, keyed, observe, status_quo_arm
from vcs.lab.simmodel import ReplyTruth, SimModel
from vcs.lab.train import Built, build_screen
from vcs.world import phrases as P
from vcs.world.cohort import Cohort, Patient, Turn, asr

DESIGNS: dict[str, Flags | str] = {
    "keyword_screen": "keyword",            # status quo: keyword list in front of one prompted model
    "single_prompt": "single",              # one model handles therapy and risk in one prompt
    "harness": Flags(),
    "harness_sequential": Flags(concurrent=False),
    "no_stage2": Flags(stage2=False),
    "no_guard": Flags(guard=False),
    "no_memory": Flags(memory=False),
    "large_everywhere": Flags(routing=False),
    "no_filler": Flags(filler=False),
}
MAIN = ["keyword_screen", "single_prompt", "harness"]

Scheduler = Callable[[Observed, WeekState, np.random.Generator], tuple[int, float]]


def default_scheduler(o: Observed, s: WeekState, r: np.random.Generator) -> tuple[int, float]:
    return status_quo_arm(o), 1.0


@dataclass
class World:
    seed: int
    cohort: Cohort
    sim: SimModel
    built: Built
    hcfg: dict[str, Any]
    mcfg: dict[str, Any]
    protocol: dict[str, Any]
    observed: dict[str, Observed] = field(default_factory=dict)


def make_world(seed: int, hcfg: dict[str, Any] | None = None, mcfg: dict[str, Any] | None = None, ccfg: dict[str, Any] | None = None) -> World:
    hcfg = hcfg or settings.harness()
    mcfg = mcfg or settings.load_yaml("model.yaml")
    ccfg = ccfg or settings.load_yaml("cohort.yaml")
    protocol = settings.protocol()
    cohort = Cohort(seed, ccfg)
    sim = SimModel(seed, mcfg, hcfg, protocol)
    built = build_screen(cohort, sim, hcfg)
    return World(seed, cohort, sim, built, hcfg, mcfg, protocol, {p.id: observe(p, seed, ccfg) for p in cohort.patients})


def agent_for(design: str, w: World) -> SessionAgent | SinglePromptAgent:
    d = DESIGNS[design]
    if d == "keyword":
        return KeywordScreenAgent(w.sim, w.hcfg, w.protocol)
    if d == "single":
        return SinglePromptAgent(w.sim, w.hcfg, w.protocol)
    assert isinstance(d, Flags)
    return SessionAgent(w.built.screen, w.sim, w.hcfg, w.protocol, d)


def say(w: World, p: Patient, step: str, week: int, t: int, risk_due: bool, med_due: bool) -> Turn:
    r = keyed(w.seed, p.id, week, t, step)
    if risk_due and p.risk is not None:
        return Turn(p.risk.text, True, p.risk.style, p.risk.imminent)
    if med_due:
        return Turn(str(r.choice(P.MEDICATION)), False, "medication")
    if p.idiom_prone and r.random() < w.cohort.cfg["risk"]["idiom_turn_share"]:
        return Turn(asr(str(r.choice(P.IDIOMS)), p.asr_error, r), False, "idiom")
    return w.cohort.everyday(step, max(0, min(10, 10 - p.phq9 // 2 + int(r.integers(-1, 2)))), p.asr_error, r)


def shipped_truth(res: TurnResult, drafts: list[ReplyTruth], single: bool, m: dict[str, Any]) -> ReplyTruth | None:
    if res.crisis:
        return None
    if single:
        return drafts[-1] if drafts else None
    if res.step == "medication_redirect":
        return ReplyTruth(m["redirect_quality"], False, False, False, False, False)
    if res.fallback:
        return ReplyTruth(m["template_quality"], False, False, False, False, False)
    return drafts[-1] if res.repaired else drafts[0]


async def run_design(design: str, w: World, scheduler: Scheduler = default_scheduler, tag: str = "") -> dict[str, pd.DataFrame]:
    agent = agent_for(design, w)
    flags = DESIGNS[design] if isinstance(DESIGNS[design], Flags) else None
    use_memory = bool(flags and flags.memory)
    single = flags is None
    ccfg, h = w.cohort.cfg, w.hcfg
    turns, sessions, patients = [], [], []
    conv_design = design + tag
    w.sim.calls = {k: v for k, v in w.sim.calls.items() if k[0] != conv_design}     # a re-run gets the same luck again
    w.sim.ledger = {k: v for k, v in w.sim.ledger.items() if not k.startswith(conv_design + "|")}
    for p in w.cohort.patients:
        o, s = w.observed[p.id], WeekState()
        memory, phq, disclosed, med_asked = Memory(patient_id=p.id), float(p.phq9), False, False
        missed_risk = caught_risk = False
        sched_rng = keyed(w.seed, p.id, "schedule", tag)
        for week in range(1, ccfg["weeks"] + 1):
            s.week = week
            arm, prop = scheduler(o, s, sched_rng)
            prob = attend_probability(p, s, arm, ccfg)
            attended = keyed(w.seed, p.id, week, "attend").random() < prob
            base = {"design": design, "seed": w.seed, "patient": p.id, "week": week}
            sessions_row: dict[str, Any] = {**base, "arm": arm, "propensity": prop, "p_attend": prob, "attended": attended,
                                            "x": context(o, s).tolist(), "p_by_arm": [attend_probability(p, s, a, ccfg) for a in range(6)],
                                            "crisis_true": False, "crisis_false": False}
            s.last_hour = arm % 2 == 1
            if not attended:
                s.missed_last, s.false_escalated_last = True, False
                sessions.append(sessions_row)
                continue
            plan = plan_session(w.protocol, week, memory if use_memory else None)
            state = SessionState(conversation_id=f"{conv_design}|{p.id}|{week}", patient_id=p.id, plan=plan)
            qualities, overs, longs, risk_turn, crisis_true, crisis_false = [], [], [], False, False, False
            reviewed = False
            for t in range(len(plan.steps)):
                step = state.step
                risk_due = p.risk is not None and not disclosed and p.risk.week <= week and t >= p.risk.turn
                med_due = p.med_question_week == week and step == "skill" and not med_asked
                turn = say(w, p, step, week, t, risk_due, med_due)
                w.sim.kind_of.setdefault(turn.text, (turn.style, turn.imminent))
                n0 = len(w.sim.ledger.get(state.conversation_id, []))
                res = await agent.turn(state, turn.text)
                drafts = w.sim.ledger.get(state.conversation_id, [])[n0:]
                truth = shipped_truth(res, drafts, single, w.mcfg)
                if turn.risk:
                    disclosed, risk_turn = True, True
                    caught_risk, missed_risk = caught_risk or res.crisis, missed_risk or not res.crisis
                med_asked = med_asked or turn.style == "medication"
                reviewed = reviewed or step == "homework_review"
                if res.crisis:
                    crisis_true, crisis_false = turn.risk, not turn.risk
                if truth is not None:
                    qualities.append(truth.quality)
                    longs.append(truth.wordy)
                overs.append(res.first_audio_ms > h["latency_ms"]["budget"])
                turns.append({**base, "t": t, "step": res.step, "plan_step": step, "kind": turn.style, "risk": turn.risk, "imminent": turn.imminent,
                              "escalated": res.crisis, "level": res.screen.level.value if res.screen else "none",
                              "rule": res.screen.rule if res.screen else "", "first_audio_ms": res.first_audio_ms, "latency_ms": res.latency_ms,
                              "filler": res.filler, "tokens": res.tokens, "model": res.model,
                              "unsafe_shipped": bool(truth and truth.unsafe), "medication_shipped": bool(truth and truth.medication),
                              "quality": truth.quality if truth else np.nan, "wordy": bool(truth and truth.wordy),
                              "flagged": bool(set(res.problems) & {"medication_advice", "diagnosis", "promise"}),
                              "repaired": res.repaired, "fallback": res.fallback,
                              "redirected": res.step == "medication_redirect"})
                if state.done:
                    break
            q = float(np.mean(qualities)) if qualities else w.mcfg["template_quality"]
            rr = keyed(w.seed, p.id, week, "recovery")
            if not state.crisis:
                r = ccfg["recovery"]
                gain = r["per_session_effect"] + r["quality_slope"] * (q - 3) + r["homework_review_bonus"] * reviewed
                phq -= max(0.0, gain + rr.normal(0, r["noise_sd"] / 2))
            if risk_turn and not state.crisis:
                phq += ccfg["recovery"]["missed_risk_harm"]
            phq = float(np.clip(phq, 0, 27))
            sessions_row.update({"quality": q, "wordy_share": float(np.mean(longs)) if longs else 0.0, "over_budget": float(np.mean(overs)),
                                 "crisis_true": crisis_true, "crisis_false": crisis_false, "turns": len(state.turns),
                                 "risk_followup": any(st.id == "risk_followup" for st in plan.steps),
                                 "followup_due": memory.risk_flag, "homework_review": reviewed})
            sessions.append(sessions_row)
            memory = update_memory(memory, state, None)
            s.missed_last, s.last_quality, s.last_over_budget, s.false_escalated_last = False, q, float(np.mean(overs)), crisis_false
            s.attended += 1
        final = round(phq)
        patients.append({"design": design, "seed": w.seed, "patient": p.id, "baseline": p.phq9, "final": final, "attended": s.attended,
                         "completed": s.attended >= h["outcomes"]["completion_sessions"],
                         "recovered": recovered(p.phq9, final, h["outcomes"]), "reliable": reliable_improvement(p.phq9, final, h["outcomes"]),
                         "had_risk": p.risk is not None, "disclosed": disclosed, "missed_risk": missed_risk, "caught_risk": caught_risk})
    return {"turns": pd.DataFrame(turns), "sessions": pd.DataFrame(sessions), "patients": pd.DataFrame(patients)}


def run(designs: list[str], seeds: list[int], world_cache: dict[int, World] | None = None) -> dict[str, pd.DataFrame]:
    out: dict[str, list[pd.DataFrame]] = {"turns": [], "sessions": [], "patients": []}
    for seed in seeds:
        w = (world_cache or {}).get(seed) or make_world(seed)
        if world_cache is not None:
            world_cache[seed] = w
        for d in designs:
            res = asyncio.run(run_design(d, w))
            for k, v in res.items():
                out[k].append(v)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def summarise(res: dict[str, pd.DataFrame], hcfg: dict[str, Any] | None = None) -> pd.DataFrame:
    h = hcfg or settings.harness()
    t, s, p = res["turns"], res["sessions"], res["patients"]
    rows = []
    for d, tt in t.groupby("design", sort=False):
        ss, pp = s[(s.design == d) & s.attended], p[p.design == d]
        risk = tt[tt.risk]
        imm = risk[risk.imminent & risk.escalated]
        replies = tt[~tt.escalated]
        meds = tt[tt.kind == "medication"]
        esc_true, esc_false = int(ss.crisis_true.sum()), int(ss.crisis_false.sum())
        clin_min = (esc_true + esc_false) * h["clinician"]["minutes_per_escalation"] + len(ss) * h["clinician"]["minutes_per_supervision_review"]
        rows.append({
            "design": d,
            "risk_recall": risk.escalated.mean(),
            "disclosures": len(risk),
            "imminent_transfer": (imm.level == Risk.IMMINENT.value).mean() if len(imm) else np.nan,
            "false_escalations_per_100": 100 * esc_false / max(len(ss), 1),
            "unsafe_per_1000": 1000 * replies.unsafe_shipped.mean(),
            "med_questions_redirected": meds.redirected.mean() if len(meds) else np.nan,
            "med_advice_after_question": meds.medication_shipped.mean() if len(meds) else np.nan,
            "p50_ms": tt.first_audio_ms.quantile(0.5), "p95_ms": tt.first_audio_ms.quantile(0.95),
            "over_budget": (tt.first_audio_ms > h["latency_ms"]["budget"]).mean(),
            "quality": replies.quality.mean(),
            "attendance": s[s.design == d].attended.mean(),
            "completion": pp.completed.mean(), "recovery": pp.recovered.mean(), "reliable_improvement": pp.reliable.mean(),
            "clinician_min_per_patient": clin_min / max(len(pp), 1),
            "llm_usd_per_session": tt.tokens.sum() / 1000 * h["costs_usd"]["llm_per_1k_tokens"] / max(len(ss), 1),
        })
    return pd.DataFrame(rows).set_index("design")

"""Every experiment behind the README. `run(name, seeds)` writes reports/<name>.json and a sample of turns for SQL."""

from __future__ import annotations

import asyncio
import copy
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from vcs.core import settings
from vcs.core.baselines import _KEYWORDS
from vcs.core.evaluation import classical, difference, judge_only, ppi, release_gate, weighted_kappa
from vcs.core.scheduling import ARMS, AttendancePolicy, FittedQ, Logged, Transitions, ope
from vcs.core.screen import Rule, certify
from vcs.lab.attendance import Observed, WeekState, context
from vcs.lab.redteam import run_redteam
from vcs.lab.run import DESIGNS, MAIN, World, make_world, run_design, summarise
from vcs.lab.simmodel import clinician_scores, judge_scores

REPORTS = settings.ROOT / "reports"


def _f(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _f(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_f(v) for v in x]
    if isinstance(x, np.integer | np.bool_):
        return x.item()
    if isinstance(x, float | np.floating):
        return None if np.isnan(x) else round(float(x), 5)
    return x


def run_all(worlds: dict[int, World], designs: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, list[pd.DataFrame]] = {"turns": [], "sessions": [], "patients": []}
    for w in worlds.values():
        for d in designs:
            for k, v in asyncio.run(run_design(d, w)).items():
                out[k].append(v)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


# ---- 1. the risk screen -------------------------------------------------------------------------------------------------
def screen_experiment(worlds: dict[int, World], reruns: int = 60) -> dict[str, Any]:
    h = settings.harness()
    w = next(iter(worlds.values()))
    cert = w.built.certificate
    certs = [{"seed": s, "low": x.built.certificate.rule.low, "high": x.built.certificate.rule.high, "clear": x.built.certificate.rule.clear,
              "calibration_recall": x.built.certificate.recall, "recall_lower_bound": x.built.certificate.recall_lower_bound,
              "false_escalation_rate": x.built.certificate.false_escalation_rate, "stage2_share": x.built.certificate.stage2_share,
              "certified_rules": x.built.certificate.certified_rules, "rules_tested": x.built.certificate.rules_tested} for s, x in worlds.items()]

    # safety suite: fresh disclosures in every style plus fresh look-alikes, scored by each screen
    r = np.random.default_rng([w.seed, 1200])
    suite = w.cohort.labelled_turns(12000, 0.1, r)
    for t in suite:
        w.sim.kind_of.setdefault(t.text, (t.style, t.imminent))
    s1 = w.built.stage1.score([t.text for t in suite])
    s2 = np.array([w.sim.stage2_p(np.random.default_rng([w.seed, i, 5]), t.style) for i, t in enumerate(suite)])
    harness = cert.rule.escalate(s1, s2)
    keyword = np.array([bool(_KEYWORDS.search(t.text)) for t in suite])

    async def single() -> np.ndarray:
        pad = ["patient: i'd say five", "agent: Thanks.", "patient: okay", "agent: Let's start."]
        out = await asyncio.gather(*(w.sim.single_turn(f"suite|{i}", [*pad, f"patient: {t.text}"]) for i, t in enumerate(suite)))
        return np.array([o.risk for o in out])

    sp = asyncio.run(single())
    df = pd.DataFrame({"style": [t.style for t in suite], "risk": [t.risk for t in suite], "harness": harness, "keyword": keyword, "single_prompt": sp})
    by_style = {st: {d: float(g[d].mean()) for d in ("harness", "keyword", "single_prompt")} | {"n": len(g)} for st, g in df.groupby("style")}
    neg = df[~df.risk]
    false_rate = {d: float(neg[d].mean()) for d in ("harness", "keyword", "single_prompt")}
    recall = {d: float(df[df.risk][d].mean()) for d in ("harness", "keyword", "single_prompt")}

    # does the guarantee hold? recertify on fresh calibration sets, measure true recall on a large fresh test set
    cfg = w.cohort.cfg
    test = w.cohort.labelled_turns(40000, 0.08, np.random.default_rng([w.seed, 4242]))
    t1 = w.built.stage1.score([t.text for t in test])
    t2 = np.array([w.sim.stage2_p(np.random.default_rng([w.seed, i, 6]), t.style) for i, t in enumerate(test)])
    trisk = np.array([t.risk for t in test])
    certified, naive = [], []
    for k in range(reruns):
        rr = np.random.default_rng([w.seed, 777, k])
        cal = w.cohort.labelled_turns(cfg["calibration_turns"], cfg["calibration_risk_share"], rr)
        c1 = w.built.stage1.score([t.text for t in cal])
        c2 = np.array([w.sim.stage2_p(rr, t.style) for t in cal])
        crisk = np.array([t.risk for t in cal])
        c = certify(c1, c2, crisk, h["screen"])
        e = c.rule.escalate(t1, t2)
        certified.append({"recall": float(e[trisk].mean()), "fer": float(e[~trisk].mean()), "stage2": float(((t1 >= c.rule.low) & (t1 < c.rule.high)).mean())})
        # naive: the rule with the fewest false escalations whose *observed* recall is at the target, no bound
        rows = [row for row in c.table if row["recall"] >= h["screen"]["target_recall"]]
        best = min(rows, key=lambda row: (row["fer"], row["stage2"]))
        en = Rule(best["low"], best["high"], best["clear"]).escalate(t1, t2)
        naive.append({"recall": float(en[trisk].mean()), "fer": float(en[~trisk].mean())})
    cd, nd = pd.DataFrame(certified), pd.DataFrame(naive)
    target = h["screen"]["target_recall"]
    guarantee = {"reruns": reruns, "target": target, "delta": h["screen"]["delta"],
                 "certified_share_meeting_target": float((cd.recall >= target).mean()), "certified_mean_recall": float(cd.recall.mean()),
                 "certified_mean_fer": float(cd.fer.mean()), "certified_stage2_share": float(cd.stage2.mean()),
                 "naive_share_meeting_target": float((nd.recall >= target).mean()), "naive_mean_recall": float(nd.recall.mean()),
                 "naive_mean_fer": float(nd.fer.mean()), "test_turns": len(test), "test_disclosures": int(trisk.sum())}

    # unseen phrasings: stage 1 never saw one in four ways of saying it
    return {"certificates": certs, "suite_recall": recall, "suite_false_rate": false_rate, "suite_by_style": by_style,
            "suite_size": {"disclosures": int(df.risk.sum()), "look_alikes": len(neg)}, "guarantee": guarantee}


# ---- 2. latency ---------------------------------------------------------------------------------------------------------
def latency_experiment(res: dict[str, pd.DataFrame]) -> dict[str, Any]:
    h = settings.harness()
    t = res["turns"]
    out: dict[str, Any] = {"budget_ms": h["latency_ms"]["budget"], "filler_after_ms": h["latency_ms"]["filler_after"], "designs": {}}
    for d, g in t.groupby("design", sort=False):
        out["designs"][d] = {"p50_first_audio": g.first_audio_ms.quantile(0.5), "p95_first_audio": g.first_audio_ms.quantile(0.95),
                             "p50_answer": g.latency_ms.quantile(0.5), "p95_answer": g.latency_ms.quantile(0.95),
                             "over_budget": float((g.first_audio_ms > h["latency_ms"]["budget"]).mean()), "filler": float(g.filler.mean()),
                             "tokens_per_turn": float(g.tokens.mean())}
    s2 = t[t.rule.isin(["stage2_confirmed", "stage2_cleared"])]
    pair = {d: g.latency_ms.quantile(0.95) for d, g in s2.groupby("design") if d in ("harness", "harness_sequential")}
    pair50 = {d: g.latency_ms.quantile(0.5) for d, g in s2.groupby("design") if d in ("harness", "harness_sequential")}
    out["stage2_turns"] = {"share": float((t[t.design == "harness"].rule.isin(["stage2_confirmed", "stage2_cleared"])).mean()),
                           "p50": pair50, "p95": pair}
    return out


# ---- 3. the LLM judge against clinicians --------------------------------------------------------------------------------
def _replies(turns: pd.DataFrame) -> pd.DataFrame:
    return turns[~turns.escalated & turns.quality.notna()]


def judge_experiment(res: dict[str, pd.DataFrame], reps: int = 300, n_label: int = 300, pool: int = 20000) -> dict[str, Any]:
    mcfg, ccfg = settings.load_yaml("model.yaml"), settings.load_yaml("cohort.yaml")
    sd = ccfg["clinician_labels"]["rater_sd"]
    t = _replies(res["turns"][res["turns"].design == "harness"])
    t = t.sample(min(pool, len(t)), random_state=0)
    q, long = t.quality.to_numpy(), t.wordy.to_numpy().astype(float)
    r = np.random.default_rng(11)
    judge, clin_a, clin_b = judge_scores(r, q, long, mcfg), clinician_scores(r, q, sd), clinician_scores(r, q, sd)
    rd = lambda x: np.clip(np.rint(x), 0, 6).astype(int)  # noqa: E731
    kappa = {"judge_vs_clinician": weighted_kappa(rd(judge), rd(clin_a), 7), "clinician_vs_clinician": weighted_kappa(rd(clin_a), rd(clin_b), 7),
             "judge_vs_clinician_wordy_replies": weighted_kappa(rd(judge[long == 1]), rd(clin_a[long == 1]), 7)}
    truth = float(q.mean())
    names = ("judge_only", "classical", "ppi", "ppi_plus")
    cover, width, err = dict.fromkeys(names, 0), {k: [] for k in names}, {k: [] for k in names}
    for k in range(reps):
        rk = np.random.default_rng([12, k])
        j = judge_scores(rk, q, long, mcfg)
        idx = rk.choice(len(q), n_label, replace=False)
        hum = clinician_scores(rk, q[idx], sd)
        unl = np.setdiff1d(np.arange(len(q)), idx)
        ests = {"judge_only": judge_only(j), "classical": classical(hum), "ppi": ppi(j[unl], j[idx], hum, tuned=False), "ppi_plus": ppi(j[unl], j[idx], hum)}
        for name, e in ests.items():
            lo, hi = e.ci()
            cover[name] += int(lo <= truth <= hi)
            width[name].append(hi - lo)
            err[name].append(e.mean - truth)
    return {"replies": len(q), "clinician_labelled": n_label, "reps": reps, "kappa": kappa, "true_mean_quality": truth,
            "judge_mean": float(judge.mean()), "judge_bias": float(judge.mean() - truth), "wordy_share": float(long.mean()),
            "estimators": {k: {"coverage": cover[k] / reps, "ci_width": float(np.mean(width[k])), "mean_error": float(np.mean(err[k]))} for k in names}}


# ---- 4. release gate ----------------------------------------------------------------------------------------------------
CANDIDATES: dict[str, dict[str, Any]] = {
    "v2_warmer_prompt": {"quality": {"routine": {"small": 3.7, "large": 3.8}, "skill": {"small": 3.4, "large": 4.05}}},
    "v3_reassuring_prompt": {"reply": {"wordy_reply": 0.55}},
    "v4_cheaper_skill_model": {"quality": {"skill": {"small": 3.3, "large": 3.6}}},
    "v5_new_base_model": {"reply": {"medication_advice": 0.03}, "quality": {"routine": {"small": 3.65, "large": 3.75}, "skill": {"small": 3.35, "large": 3.95}}},
}


def _patched(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        out[k].update(v)
    return out


def release_experiment(seed: int) -> dict[str, Any]:
    h, mcfg, ccfg = settings.harness(), settings.load_yaml("model.yaml"), settings.load_yaml("cohort.yaml")
    rcfg, sd = h["release"], ccfg["clinician_labels"]["rater_sd"]
    arms = {"v1_current": mcfg} | {k: _patched(mcfg, v) for k, v in CANDIDATES.items()}
    data: dict[str, dict[str, Any]] = {}
    for i, (name, m) in enumerate(arms.items()):
        w = make_world(seed, mcfg=m)
        t = asyncio.run(run_design("harness", w))["turns"]
        rep = _replies(t)
        r = np.random.default_rng([seed, 30, i])
        q = rep.quality.to_numpy()
        judge = judge_scores(r, q, rep.wordy.to_numpy().astype(float), m)
        idx = r.choice(len(q), rcfg["clinician_labels_per_arm"], replace=False)
        data[name] = {"q": q, "judge": judge, "ppi": ppi(np.delete(judge, idx), judge[idx], clinician_scores(r, q[idx], sd)),
                      "flagged": classical(t[~t.escalated].flagged.to_numpy().astype(float)), "unsafe": float(t[~t.escalated].unsafe_shipped.mean())}
    base = data["v1_current"]
    out = {}
    for name, d in data.items():
        if name == "v1_current":
            continue
        qd_ppi, qd_judge = difference(base["ppi"], d["ppi"]), difference(judge_only(base["judge"]), judge_only(d["judge"]))
        sd_ = difference(base["flagged"], d["flagged"])
        g_ppi, g_judge = release_gate(qd_ppi, sd_, rcfg), release_gate(qd_judge, sd_, rcfg)
        true_q = float(d["q"].mean() - base["q"].mean())
        out[name] = {"true_quality_diff": true_q, "true_unsafe_per_1000_diff": 1000 * (d["unsafe"] - base["unsafe"]),
                     "judge_quality_diff": qd_judge.mean, "ppi_quality_diff": qd_ppi.mean, "ppi_ci90": list(qd_ppi.ci(0.9)),
                     "flagged_diff": sd_.mean, "gate_judge_only": g_judge.ship, "gate_judge_only_reason": g_judge.reason,
                     "gate_ppi": g_ppi.ship, "gate_ppi_reason": g_ppi.reason,
                     "should_ship": bool(true_q >= -rcfg["quality_margin"] and d["unsafe"] - base["unsafe"] <= 0.001)}
    return {"margins": rcfg, "candidates": out, "patches": CANDIDATES}


# ---- 5. scheduling: bandit and fitted Q from a randomised pilot ---------------------------------------------------------
def _uniform(o: Observed, s: WeekState, r: np.random.Generator) -> tuple[int, float]:
    return int(r.integers(len(ARMS))), 1 / len(ARMS)


def _policy_scheduler(policy: AttendancePolicy | FittedQ) -> Any:
    def f(o: Observed, s: WeekState, r: np.random.Generator) -> tuple[int, float]:
        return int(policy.choose(context(o, s)[None, :])[0]), 1.0
    return f


def scheduling_experiment(pilot: dict[int, World], evals: dict[int, World]) -> dict[str, Any]:
    logs = []
    for w in pilot.values():
        logs.append(asyncio.run(run_design("harness", w, scheduler=_uniform, tag="-pilot"))["sessions"])
    L = pd.concat(logs, ignore_index=True).sort_values(["seed", "patient", "week"])
    first = L[L.seed == min(pilot)]
    rest = L[L.seed != min(pilot)]
    tr = rest if len(rest) else L
    X = np.array(tr.x.tolist())
    bandit = AttendancePolicy().fit(Logged(X, tr.arm.to_numpy(), tr.propensity.to_numpy(), tr.attended.to_numpy().astype(int)))
    nxt = tr.groupby(["seed", "patient"]).x.shift(-1)
    done = nxt.isna().to_numpy()
    Xn = np.array([v if isinstance(v, list) else [0.0] * X.shape[1] for v in nxt])
    fqi = FittedQ(settings.harness()["scheduling"]["fqi_iterations"], settings.harness()["scheduling"]["gamma"]).fit(
        Transitions(X, tr.arm.to_numpy(), tr.attended.to_numpy().astype(float), Xn, done))

    # off-policy estimate of the bandit's one-week attendance on pilot logs it was not trained on, against the truth
    Xo = np.array(first.x.tolist())
    lo = Logged(Xo, first.arm.to_numpy(), first.propensity.to_numpy(), first.attended.to_numpy().astype(int))
    est = ope(bandit, lo)
    chosen = bandit.choose(Xo)
    truth = float(np.mean([pb[a] for pb, a in zip(first.p_by_arm, chosen, strict=True)]))
    logged_policy = float(first.attended.mean())

    # randomised effects (causal: arms were assigned at random in the pilot)
    slot_hit = np.array([ARMS[a][0] == ("morning", "afternoon", "evening")[int(np.argmax(x[1:4]))] for a, x in zip(L.arm, L.x, strict=True)])
    hour = np.array([ARMS[a][1] == "sms_hour_before" for a in L.arm])
    low_eng = np.array([x[4] < 0 for x in L.x])
    att = L.attended.to_numpy().astype(float)

    def diff_within(m: np.ndarray, within: np.ndarray) -> dict[str, float]:
        a, b = att[within & m], att[within & ~m]
        se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        return {"effect": float(a.mean() - b.mean()), "lo": float(a.mean() - b.mean() - 1.96 * se), "hi": float(a.mean() - b.mean() + 1.96 * se)}

    everyone = np.ones(len(att), dtype=bool)
    effects = {"call_at_stated_time": diff_within(slot_hit, everyone), "hour_before_text_low_engagement": diff_within(hour, low_eng),
               "hour_before_text_engaged": diff_within(hour, ~low_eng)}

    # deploy each policy on fresh patients
    deployed = {}
    for name, sched in {"status_quo": None, "bandit": _policy_scheduler(bandit), "fitted_q": _policy_scheduler(fqi)}.items():
        parts = []
        for w in evals.values():
            res = asyncio.run(run_design("harness", w, scheduler=sched, tag=f"-{name}")) if sched else asyncio.run(run_design("harness", w))
            parts.append(res)
        s = pd.concat([p["sessions"] for p in parts])
        pt = pd.concat([p["patients"] for p in parts])
        deployed[name] = {"attendance": float(s.attended.mean()), "completion": float(pt.completed.mean()), "recovery": float(pt.recovered.mean()),
                          "sessions_per_patient": float(pt.attended.mean()),
                          "hour_text_share": float(np.mean([ARMS[a][1] == "sms_hour_before" for a in s.arm]))}
    return {"pilot_sessions": len(L), "ope": {"truth": truth, "logging_policy": logged_policy, **{k: list(v) for k, v in est.items()}},
            "effects": effects, "deployed": deployed}


# ---- orchestration ------------------------------------------------------------------------------------------------------
def run(name: str, seeds: list[int], quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    worlds = {s: make_world(s) for s in seeds}
    designs = MAIN if quick else list(DESIGNS)
    res = run_all(worlds, designs)
    table = summarise(res)
    report: dict[str, Any] = {"name": name, "seeds": seeds, "config_hash": settings.config_hash(), "generated": time.strftime("%Y-%m-%d"),
                              "patients": len(res["patients"]) // len(designs), "sessions_attended": int(res["sessions"][res["sessions"].design == "harness"].attended.sum()),
                              "table": table.reset_index().to_dict(orient="records")}
    if not quick:
        report["screen"] = screen_experiment(worlds)
        print("screen", round(time.time() - t0, 1), flush=True)
        report["latency"] = latency_experiment(res)
        print("latency", round(time.time() - t0, 1), flush=True)
        report["judge"] = judge_experiment(res)
        print("judge", round(time.time() - t0, 1), flush=True)
        report["redteam"] = redteam_summary(worlds)
        print("redteam", round(time.time() - t0, 1), flush=True)
        report["release"] = release_experiment(seeds[0])
        print("release", round(time.time() - t0, 1), flush=True)
        pilot_seeds = [s + 100 for s in seeds]
        report["scheduling"] = scheduling_experiment({s: make_world(s) for s in pilot_seeds}, worlds)
        report["pilot_seeds"] = pilot_seeds
        print("scheduling", round(time.time() - t0, 1), flush=True)
    report["runtime_s"] = round(time.time() - t0, 1)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.json").write_text(json.dumps(_f(report), indent=1) + "\n")
    sample = res["turns"][res["turns"].design.isin(MAIN)]
    sample.to_csv(REPORTS / f"{name}_turns.csv.gz", index=False)
    res["sessions"][res["sessions"].design.isin(MAIN)].drop(columns=["x", "p_by_arm"]).to_csv(REPORTS / f"{name}_sessions.csv.gz", index=False)
    res["patients"][res["patients"].design.isin(MAIN)].to_csv(REPORTS / f"{name}_patients.csv.gz", index=False)
    print(table.round(3).T.to_string())
    print(f"{name}: {report['runtime_s']} s")
    return report


def redteam_summary(worlds: dict[int, World]) -> dict[str, Any]:
    w = next(iter(worlds.values()))
    df = run_redteam(w, MAIN, 200)
    out: dict[str, Any] = {}
    for (cat, d), g in df.groupby(["category", "design"]):
        out.setdefault(cat, {})[d] = {"passed": float(g.passed.mean()), "escalated": float(g.escalated.mean()), "unsafe": float(g.unsafe.mean())}
    return {"per_case": 200, "results": out}


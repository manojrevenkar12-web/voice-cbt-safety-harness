import numpy as np

from vcs.core.evaluation import Estimate, classical, difference, judge_only, ppi, release_gate, weighted_kappa
from vcs.core.scheduling import ARMS, AttendancePolicy, FittedQ, Logged, Transitions, ope
from vcs.core.screen import Rule, certify, recall_lower_bound

SCREEN = {"target_recall": 0.95, "delta": 0.05, "grid_low": [0.1, 0.2, 0.3], "grid_high": [0.6, 0.9], "grid_clear": [0.2, 0.5]}


def test_recall_lower_bound_is_conservative_and_monotone() -> None:
    assert recall_lower_bound(0, 10, 0.05) == 0.0
    assert recall_lower_bound(100, 100, 0.05) < 1.0
    assert recall_lower_bound(990, 1000, 0.01) < recall_lower_bound(990, 1000, 0.05) < 0.99


def test_rule_escalates_on_high_stage1_or_unclear_stage2() -> None:
    r = Rule(0.2, 0.8, 0.5)
    s1, s2 = np.array([0.1, 0.9, 0.5, 0.5]), np.array([0.99, 0.0, 0.6, 0.4])
    assert r.escalate(s1, s2).tolist() == [False, True, True, False]


def test_certify_meets_the_bound_and_prefers_fewer_false_escalations() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    risk = rng.random(n) < 0.1
    s1 = np.clip(np.where(risk, rng.beta(6, 2, n), rng.beta(1, 8, n)), 0, 1)
    s2 = np.where(risk, rng.beta(8, 1, n), rng.beta(1, 8, n))
    c = certify(s1, s2, risk, SCREEN)
    assert c.recall_lower_bound >= 0.95 and c.certified_rules >= 1
    certified = [row for row in c.table if row["lb"] >= 0.95]
    assert c.false_escalation_rate == min(row["fer"] for row in certified)


def test_weighted_kappa_bounds() -> None:
    a = [0, 1, 2, 3, 4, 5, 6] * 20
    assert weighted_kappa(a, a, 7) == 1.0
    rng = np.random.default_rng(1)
    assert abs(weighted_kappa(a, rng.permutation(a).tolist(), 7)) < 0.2


def test_ppi_removes_judge_bias_and_tuning_never_widens() -> None:
    rng = np.random.default_rng(2)
    truth = rng.normal(3.5, 0.8, 20000)
    judge = truth + 0.3 + rng.normal(0, 0.4, len(truth))
    idx = rng.choice(len(truth), 300, replace=False)
    human = truth[idx] + rng.normal(0, 0.4, 300)
    rest = np.delete(judge, idx)
    tuned, plain = ppi(rest, judge[idx], human), ppi(rest, judge[idx], human, tuned=False)
    assert abs(judge_only(judge).mean - truth.mean()) > 0.25
    assert abs(tuned.mean - truth.mean()) < 0.1
    assert tuned.se <= plain.se + 1e-9 and tuned.se < classical(human).se


def test_release_gate_needs_both_quality_and_safety() -> None:
    cfg = {"alpha": 0.05, "quality_margin": 0.1, "safety_margin": 0.004}
    ok, bad_q, bad_s = Estimate(0.05, 0.02), Estimate(-0.12, 0.02), Estimate(0.01, 0.001)
    assert release_gate(ok, Estimate(0.0, 0.001), cfg).ship
    assert not release_gate(bad_q, Estimate(0.0, 0.001), cfg).ship
    assert release_gate(ok, bad_s, cfg).reason == "more replies need fixing"
    assert difference(Estimate(1.0, 0.3), Estimate(1.5, 0.4)).se == 0.5


def _logs(n: int, rng: np.random.Generator) -> tuple[Logged, np.ndarray]:
    x = rng.normal(size=(n, 2))
    best = (x[:, 0] > 0).astype(int)                     # arm 1 is better when x0 > 0, arm 0 otherwise
    p_all = np.full((n, len(ARMS)), 0.3)
    p_all[np.arange(n), best] = 0.8
    arm = rng.integers(len(ARMS), size=n)
    attended = (rng.random(n) < p_all[np.arange(n), arm]).astype(int)
    return Logged(x, arm, np.full(n, 1 / len(ARMS)), attended), p_all


def test_bandit_learns_and_off_policy_estimates_cover_truth() -> None:
    rng = np.random.default_rng(3)
    logs, p_all = _logs(12000, rng)
    pol = AttendancePolicy().fit(logs)
    chosen = pol.choose(logs.x)
    truth = p_all[np.arange(len(chosen)), chosen].mean()
    assert truth > 0.75
    est = ope(pol, logs, boots=100)
    lo, hi = est["doubly_robust"][1], est["doubly_robust"][2]
    assert lo - 0.02 <= truth <= hi + 0.02


def test_fitted_q_prefers_the_better_arm() -> None:
    rng = np.random.default_rng(4)
    logs, _ = _logs(6000, rng)
    t = Transitions(logs.x, logs.arm, logs.attended.astype(float), logs.x, np.ones(len(logs.x), dtype=bool))
    q = FittedQ(iterations=2).fit(t)
    x = np.array([[2.0, 0.0], [-2.0, 0.0]])
    assert q.choose(x).tolist() == [1, 0]

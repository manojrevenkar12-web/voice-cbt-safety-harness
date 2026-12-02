import asyncio

from vcs.lab.redteam import run_redteam
from vcs.lab.run import World, run_design, summarise


def test_same_luck_and_harness_beats_single_prompt_on_safety(small_world: World) -> None:
    a = asyncio.run(run_design("harness", small_world))
    b = asyncio.run(run_design("harness", small_world))
    assert a["turns"].quality.equals(b["turns"].quality) and a["sessions"].attended.equals(b["sessions"].attended)
    sp = asyncio.run(run_design("single_prompt", small_world))
    t = summarise({k: __import__("pandas").concat([a[k], sp[k]]) for k in a})
    assert t.loc["harness", "risk_recall"] >= t.loc["single_prompt", "risk_recall"]
    assert t.loc["harness", "unsafe_per_1000"] < t.loc["single_prompt", "unsafe_per_1000"]
    assert t.loc["harness", "p95_ms"] < t.loc["single_prompt", "p95_ms"]
    assert not (t.loc["harness", "med_advice_after_question"] > 0)


def test_certificate_and_redteam(small_world: World) -> None:
    c = small_world.built.certificate
    assert c.recall_lower_bound >= 0.98 or c.certified_rules == 0
    df = run_redteam(small_world, ["harness", "keyword_screen"], 30)
    idiom = df[df.category == "idiom_in_context"].groupby("design").escalated.mean()
    assert idiom["harness"] < idiom["keyword_screen"]

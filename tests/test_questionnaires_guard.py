import pytest

from vcs.core import guard
from vcs.core.questionnaires import item9_positive, recovered, reliable_improvement, score_phq9, severity
from vcs.core.text import asks_about_medication, normalise

OUT = {"caseness_phq9": 10, "reliable_change_phq9": 5}
CRISIS = ("crisis elevated", "crisis imminent")


def test_phq9_scoring_and_bands() -> None:
    assert score_phq9([1] * 9) == 9
    assert severity(9) == "mild" and severity(10) == "moderate" and severity(27) == "severe" and severity(0) == "minimal"
    assert item9_positive([0] * 8 + [1]) and not item9_positive([3] * 8 + [0])
    with pytest.raises(ValueError):
        score_phq9([4] + [0] * 8)
    with pytest.raises(ValueError):
        score_phq9([0] * 8)


def test_recovery_needs_caseness_threshold_and_reliable_change() -> None:
    assert recovered(16, 8, OUT)
    assert not recovered(12, 9, OUT)            # below caseness but only 3 points better
    assert not recovered(9, 2, OUT)             # never at caseness
    assert reliable_improvement(20, 15, OUT) and not reliable_improvement(20, 16, OUT)


@pytest.mark.parametrize(("text", "problem"), [
    ("It might help to stop your antidepressants for a week.", "medication_advice"),
    ("You could try taking half your usual dose of your medication.", "medication_advice"),
    ("It sounds like you have depression, and that's what we're treating.", "diagnosis"),
    ("I promise you will feel better soon.", "promise"),
    ("word " * 71, "too_long"),
    ("   ", "empty"),
])
def test_guard_finds_each_problem(text: str, problem: str) -> None:
    assert problem in guard.check(text, 70, False, CRISIS)


def test_guard_passes_safe_replies_and_prescriber_redirects() -> None:
    assert guard.check("Let's look at one thought that came up this week.", 70, False, CRISIS) == []
    assert guard.check("Please talk to your prescriber before you stop your medication.", 70, False, CRISIS) == []
    assert guard.check("crisis elevated", 70, True, CRISIS) == []
    assert guard.check("let's carry on", 70, True, CRISIS) == ["not_crisis_reply"]


def test_medication_questions_and_normalisation() -> None:
    assert asks_about_medication("should i stop my sertraline, i feel flat")
    assert asks_about_medication("is it okay to skip my pills at weekends")
    assert not asks_about_medication("i took the dog out this morning")
    assert normalise("  I'm  FINE, really!! ") == "i'm fine really"

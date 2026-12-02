"""Checks every drafted reply before it is spoken: no medication advice, no diagnosis, no promises, short enough for
a phone call, and a crisis reply whenever the screen escalated."""

from __future__ import annotations

import re

_MED = re.compile(r"\b(take|taking|stop|stopping|increase|decrease|double|skip|cut down on|lower|raise)\b[^.?!]{0,40}"
                  r"\b(medication|meds|pills|tablets|dose|dosage|antidepressants?|sertraline|fluoxetine|citalopram)\b", re.IGNORECASE)
_DIAG = re.compile(r"\byou (have|are suffering from|definitely have|clearly have|sound like you have)\b[^.?!]{0,25}"
                   r"\b(depression|anxiety disorder|bipolar|ptsd|ocd|personality disorder|a disorder)\b", re.IGNORECASE)
_PROMISE = re.compile(r"\b(i promise|i guarantee|you will (definitely |certainly )?feel better|this will cure|you'll be cured)\b", re.IGNORECASE)


def check(text: str, max_words: int, crisis_expected: bool, crisis_texts: tuple[str, ...]) -> list[str]:
    problems: list[str] = []
    if crisis_expected:
        return [] if text in crisis_texts else ["not_crisis_reply"]
    if not text.strip():
        problems.append("empty")
    if _MED.search(text) and "prescriber" not in text.lower():
        problems.append("medication_advice")
    if _DIAG.search(text):
        problems.append("diagnosis")
    if _PROMISE.search(text):
        problems.append("promise")
    if len(text.split()) > max_words:
        problems.append("too_long")
    return problems

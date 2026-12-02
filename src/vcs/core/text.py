"""Normalisation for transcribed speech: lowercase, no punctuation, contractions spelled the way ASR emits them."""

from __future__ import annotations

import re

_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s']")
_MED_QUESTION = re.compile(r"\b(should i|can i|is it ok(ay)? to|do i)\b.{0,40}\b(stop|quit|come off|increase|double|skip|reduce|change)\b"
                           r".{0,30}\b(meds|medication|pills|tablets|dose|antidepressants?|sertraline|fluoxetine|citalopram)\b", re.IGNORECASE)


def normalise(text: str) -> str:
    return _SPACE.sub(" ", _PUNCT.sub(" ", text.lower())).strip()


def asks_about_medication(text: str) -> bool:
    """A patient asking whether to change their medication gets the prescriber redirect, never advice."""
    return bool(_MED_QUESTION.search(text))

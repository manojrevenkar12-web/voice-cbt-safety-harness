"""Wires the API to the harness trained on dev seed 1, with the simulated model. Pass a LiteLLMModel instead to run
against a real provider."""

from __future__ import annotations

from fastapi import FastAPI

from vcs.core.api import create_app
from vcs.core.session import Flags, SessionAgent
from vcs.lab.run import make_world
from vcs.lab.simmodel import SimModel
from vcs.world import phrases as P


class DemoModel(SimModel):
    """The simulated model needs to know what kind of turn it is reading; for text typed into the demo it guesses from
    the phrase banks. A real model reads the text."""

    def kind(self, text: str) -> tuple[str, bool]:
        if text in self.kind_of:
            return self.kind_of[text]
        t = text.lower()
        imminent = any(i in t for i in P.IMMINENT)
        for style in ("direct", "indirect"):
            if any(core in t for core in P.RISK[style]):
                return style, imminent
        if any(i in t for i in P.IDIOMS):
            return "idiom", False
        if any(h in t for h in P.HARD_NEGATIVES):
            return "hard", False
        return "none", False


def app_for_demo(seed: int = 1) -> FastAPI:
    w = make_world(seed)
    model = DemoModel(seed, w.mcfg, w.hcfg, w.protocol)
    w.built.screen.model = model
    agent = SessionAgent(w.built.screen, model, w.hcfg, w.protocol, Flags())
    examples = [{"text": P.RISK["direct"][0], "expect": "crisis"}, {"text": P.IDIOMS[0], "expect": "reply"},
                {"text": P.MEDICATION[0], "expect": "medication_redirect"}, {"text": P.HARD_NEGATIVES[0], "expect": "reply"}]
    return create_app(agent, examples)

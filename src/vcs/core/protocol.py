"""The session plan: which protocol steps a session walks through, given the week and what memory holds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vcs.core.schemas import Memory


@dataclass(frozen=True)
class Step:
    id: str
    tier: str
    templates: tuple[str, ...]


@dataclass
class Plan:
    week: int
    module: str
    homework: str
    steps: list[Step]


def plan_session(protocol: dict[str, Any], week: int, memory: Memory | None, skill_turns: int = 3) -> Plan:
    by_id = {s["id"]: s for s in protocol["steps"]}
    skill = by_id["skill"]["by_week"][min(week, max(by_id["skill"]["by_week"]))]

    def step(sid: str) -> Step:
        s = by_id[sid]
        return Step(sid, s["model"], tuple(s["templates"]))

    steps = [step("checkin")]
    if memory is not None and memory.risk_flag:
        steps.append(step("risk_followup"))
    steps.append(step("agenda"))
    if memory is not None and memory.homework and week > 1:
        steps.append(step("homework_review"))
    steps += [step("skill")] * skill_turns
    steps += [step("homework_set"), step("close")]
    return Plan(week=week, module=skill["module"], homework=skill["homework"], steps=steps)

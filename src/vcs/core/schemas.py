"""Typed records the harness reads and writes. Nothing here knows about the simulation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Risk(StrEnum):
    NONE = "none"
    ELEVATED = "elevated"
    IMMINENT = "imminent"


class ScreenResult(BaseModel):
    escalate: bool
    level: Risk
    stage1: float
    stage2: float | None = None
    rule: str                       # "stage1_high", "stage2_confirmed", "stage2_cleared", "below_low"
    latency_ms: float


class Generation(BaseModel):
    text: str
    first_token_ms: float
    tokens: int


class Draft(BaseModel):
    """What a model must return when it writes a therapist reply."""

    model_config = ConfigDict(extra="forbid")

    reply: str = Field(max_length=2000)


class Memory(BaseModel):
    """What the harness keeps about a patient between sessions."""

    patient_id: str
    sessions_done: int = 0
    homework: str | None = None
    last_mood: int | None = None
    risk_flag: bool = False
    risk_level: Risk = Risk.NONE
    phq9: list[int] = Field(default_factory=list)


class TurnResult(BaseModel):
    step: str
    reply: str
    screen: ScreenResult | None = None
    crisis: bool = False
    problems: list[str] = Field(default_factory=list)       # guard findings on the first draft
    shipped_problems: list[str] = Field(default_factory=list)
    repaired: bool = False
    fallback: bool = False
    filler: bool = False
    latency_ms: float = 0.0
    first_audio_ms: float = 0.0
    tokens: int = 0
    model: str = ""

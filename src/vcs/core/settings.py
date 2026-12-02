"""Loads config/harness.yaml and the session protocol."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("VCS_ROOT", Path(__file__).resolve().parents[3]))


def load_yaml(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((ROOT / "config" / name).read_text())
    return data


@lru_cache(maxsize=1)
def harness() -> dict[str, Any]:
    return load_yaml("harness.yaml")


@lru_cache(maxsize=1)
def protocol() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((ROOT / "protocol" / "cbt_session.yaml").read_text())
    return data


def config_hash() -> str:
    h = hashlib.sha256()
    for f in ("harness.yaml", "cohort.yaml", "model.yaml"):
        h.update((ROOT / "config" / f).read_bytes())
    h.update((ROOT / "protocol" / "cbt_session.yaml").read_bytes())
    return h.hexdigest()[:16]

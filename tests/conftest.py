from __future__ import annotations

import copy

import pytest

from vcs.core.settings import load_yaml
from vcs.lab.run import World, make_world


@pytest.fixture(scope="session")
def small_world() -> World:
    cfg = copy.deepcopy(load_yaml("cohort.yaml"))
    cfg["patients"], cfg["history_turns"], cfg["calibration_turns"] = 80, 8000, 4000
    return make_world(5, ccfg=cfg)

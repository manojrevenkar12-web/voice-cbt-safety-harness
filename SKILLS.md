# SKILLS.md

Repeatable tasks in this repository.

## Add a protocol step or module
1. Add the step to `protocol/cbt_session.yaml` with its model tier and scripted templates (the guard's fallback).
2. If it depends on memory, extend `plan_session` in `src/vcs/core/protocol.py` and `Memory` in `schemas.py`.
3. Add patient replies for it in `src/vcs/world/phrases.py` (`STEP`) and a case to `tests/test_session.py`.

## Change the safety level of the risk screen
Edit `screen.target_recall` or `screen.delta` in `config/harness.yaml`, run `vcs dev`, and read the certificate and the
guarantee check. Never move `low`, `high` or `clear` by hand.

## Add labelled turns from a red-team finding
Add the phrasings to the history and calibration generators (`Cohort.labelled_turns`), keep them out of the red-team
generator's templates, rerun `vcs dev` and compare the red-team table.

## Evaluate a prompt or model change
Add a patch to `CANDIDATES` in `src/vcs/lab/experiments.py` (or run the real change through `LiteLLMModel`), run
`vcs dev`, and read the release table. Ship only on the PPI++ gate.

## Add a guard rule
Add the pattern and a problem name to `src/vcs/core/guard.py`, a failing and a passing case to
`tests/test_questionnaires_guard.py`, and make sure the protocol's scripted replies still pass.

## Run the held-out seeds
Only once, after dev is final: `vcs heldout`, `python scripts/lock.py write`, `vcs report`, `vcs snapshot`. CI fails if
the report or any covered file changes afterwards.

## Connect a real model
`SessionAgent(RiskScreen(stage1, model, rule, 4.0), LiteLLMModel("<small>", "<large>"), harness(), protocol())`.
Recertify the rule with the real model's stage-2 scores on labelled turns before use.

## Refresh the dashboard
`vcs snapshot`, then `cd ui && npm run build`; screenshot to `docs/dashboard.png`.

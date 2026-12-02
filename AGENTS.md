# AGENTS.md

voice-cbt-safety-harness is an agent harness for a clinician-supervised CBT therapist over the phone. Code decides
what is clinically allowed and when to escalate; the language models read and write. A simulated cohort with hidden
truth scores every design on the same patients with the same luck.

## Layout

| Path | What it is | May import |
|---|---|---|
| `src/vcs/core/` | The harness (the product) | `vcs.core` |
| `src/vcs/world/` | Simulated patients and phrasings, with truth | `vcs.core` |
| `src/vcs/lab/` | Simulated models and judge, training, runner, experiments, red team, report, snapshot, demo server | everything |
| `config/harness.yaml` | What the harness knows or assumes: screen target, budgets, release margins | |
| `config/cohort.yaml`, `config/model.yaml` | The simulation's truth and error rates. Read only by `world/` and `lab/` | |
| `protocol/cbt_session.yaml` | Session steps, crisis replies, medication redirect | |
| `sdk/ts/`, `ui/` | TypeScript client; dashboard over `ui/public/snapshot.json` | |
| `reports/` | Generated. Never edit by hand | |

## Invariants

1. `vcs.core` never imports `vcs.world` or `vcs.lab` (`tests/test_boundary.py`).
2. Every patient turn is screened before any reply is spoken. A screen escalation always wins over a drafted reply,
   and the crisis reply is the recorded text from the protocol, never generated.
3. The risk rule comes from `certify` on clinician-labelled turns the screen did not train on. Never hand-tune
   `low`, `high` or `clear`; change `target_recall` or `delta` and recertify.
4. An unreadable stage-2 answer escalates. An unreadable draft becomes empty, fails the guard and falls back to the
   step's scripted reply.
5. Medication questions get the prescriber redirect in code. No reply with medication advice, a diagnostic label or a
   promise is spoken when the guard is on.
6. The judge never gates a release alone: quality differences use PPI++ with clinician labels, and the gate also
   checks the guard's unsafe-flag rate.
7. Every design runs on the same patients with the same luck; an ablation is the harness with one part off.
8. Held-out runs once (`vcs heldout`); `reports/heldout.lock` freezes the report and the code that made it; CI checks it.
9. README numbers come from `vcs report`. Never type a result into the README.
10. Disclosure phrasings follow the plain wording of screening questions and never contain method detail.

## Commands

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests scripts && mypy
vcs dev            # about 8 minutes
vcs snapshot
cd ui && npm ci && npm test && npm run build
cd sdk/ts && npm ci && npm test
```

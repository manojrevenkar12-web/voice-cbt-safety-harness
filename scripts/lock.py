"""Held-out lock: the held-out report and the code and settings that produced it, by sha256. Standard library only.
`python scripts/lock.py write` creates it once; without arguments it verifies."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports" / "heldout.lock"
COVERED = ["reports/heldout.json", "config/cohort.yaml", "config/harness.yaml", "config/model.yaml", "protocol/cbt_session.yaml",
           *[f"src/vcs/core/{m}.py" for m in ("schemas", "settings", "text", "questionnaires", "model", "screen", "guard", "protocol", "session",
                                               "baselines", "evaluation", "scheduling")],
           *[f"src/vcs/world/{m}.py" for m in ("cohort", "phrases")],
           *[f"src/vcs/lab/{m}.py" for m in ("simmodel", "train", "attendance", "run", "redteam", "experiments")]]


def sha(f: str) -> str:
    return hashlib.sha256((ROOT / f).read_bytes()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        LOCK.write_text(json.dumps({f: sha(f) for f in COVERED}, indent=1) + "\n")
        print("held-out lock written")
        sys.exit(0)
    if not LOCK.exists():
        print("no held-out lock")
        sys.exit(1)
    bad = [f for f, h in json.loads(LOCK.read_text()).items() if not (ROOT / f).exists() or sha(f) != h]
    print(f"held-out lock MISMATCH: {bad}" if bad else "held-out lock verified")
    sys.exit(1 if bad else 0)

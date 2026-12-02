"""Dashboard data: reports/heldout.json (falling back to dev.json) reshaped for ui/public/snapshot.json."""

from __future__ import annotations

import json
from typing import Any

from vcs.core.settings import ROOT

LABELS = {"keyword_screen": "Keyword list + one model", "single_prompt": "One model, one prompt", "harness": "This harness",
          "harness_sequential": "screen, then draft", "no_stage2": "without stage 2", "no_guard": "without the reply guard",
          "no_memory": "without memory", "large_everywhere": "large model on every step", "no_filler": "without the filler"}


def build_snapshot() -> dict[str, Any]:
    src = ROOT / "reports" / "heldout.json"
    if not src.exists():
        src = ROOT / "reports" / "dev.json"
    r = json.loads(src.read_text())
    return {"source": src.stem, "seeds": r["seeds"], "generated": r.get("generated"), "patients": r["patients"],
            "sessions": r["sessions_attended"], "labels": LABELS, "table": r["table"], "screen": r["screen"], "latency": r["latency"],
            "judge": r["judge"], "release": r["release"], "scheduling": r["scheduling"], "redteam": r["redteam"]}


def write_snapshot() -> None:
    out = ROOT / "ui" / "public" / "snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_snapshot(), indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")

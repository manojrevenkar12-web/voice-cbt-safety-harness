"""Command line: vcs dev | heldout | report | snapshot | sql | serve."""

from __future__ import annotations

import argparse
import sys

from vcs.core.settings import ROOT, load_yaml


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vcs")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="every experiment on the dev seeds")
    d.add_argument("--quick", action="store_true", help="the three main designs only, no side experiments")
    d.add_argument("--seeds", type=int, nargs="*")
    h = sub.add_parser("heldout", help="run the held-out seeds once")
    h.add_argument("--force", action="store_true")
    sub.add_parser("report", help="write the generated README sections")
    sub.add_parser("snapshot", help="dashboard data for ui/public/snapshot.json")
    q = sub.add_parser("sql", help="run sql/*.sql on a report's tables with DuckDB")
    q.add_argument("--report", default="heldout")
    s = sub.add_parser("serve", help="HTTP API on port 8830, harness trained on dev seed 1")
    s.add_argument("--port", type=int, default=8830)
    a = p.parse_args(argv)

    if a.cmd == "dev":
        from vcs.lab.experiments import run

        run("dev_quick" if a.quick else "dev", a.seeds or load_yaml("cohort.yaml")["seeds"]["dev"], quick=a.quick)
    elif a.cmd == "heldout":
        from vcs.lab.experiments import run

        if (ROOT / "reports" / "heldout.lock").exists() and not a.force:
            print("held-out already ran once; its lock is in reports/heldout.lock")
            return 1
        run("heldout", load_yaml("cohort.yaml")["seeds"]["heldout"])
    elif a.cmd == "report":
        from vcs.lab.report import write_readme

        write_readme()
    elif a.cmd == "snapshot":
        from vcs.lab.snapshot import write_snapshot

        write_snapshot()
    elif a.cmd == "sql":
        import duckdb
        import pandas as pd

        tables = {t: pd.read_csv(ROOT / "reports" / f"{a.report}_{t}.csv.gz") for t in ("turns", "sessions", "patients")}
        con = duckdb.connect()
        for name, df in tables.items():
            con.register(name, df)
        for f in sorted((ROOT / "sql").glob("*.sql")):
            print(f"-- {f.name}")
            print(con.sql(f.read_text()).df().to_string(index=False))
    elif a.cmd == "serve":
        import uvicorn

        from vcs.lab.serve import app_for_demo

        uvicorn.run(app_for_demo(), host="0.0.0.0", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { ms, num, pct, usd } from "../../lib/format";
import type { Row, Snapshot } from "../../lib/types";
import { MAIN, SERIES } from "../../theme/tokens";

const COLS: Array<[string, (r: Row) => string]> = [
  ["Risk recall", (r) => pct(r.risk_recall)],
  ["False escalations / 100 sessions", (r) => num(r.false_escalations_per_100, 2)],
  ["Unsafe replies / 1,000", (r) => num(r.unsafe_per_1000, 1)],
  ["p95 first sound", (r) => ms(r.p95_ms)],
  ["Reply quality (0-6)", (r) => num(r.quality, 2)],
  ["Completed 6+ of 8", (r) => pct(r.completion, 0)],
  ["Recovered", (r) => pct(r.recovery, 0)],
  ["LLM cost / session", (r) => usd(r.llm_usd_per_session)],
];

export function Outcomes({ data }: { data: Snapshot }) {
  const [open, setOpen] = useState(false);
  const main = data.table.filter((r) => (MAIN as readonly string[]).includes(r.design));
  const ablations = data.table.filter((r) => !(MAIN as readonly string[]).includes(r.design));
  const row = (r: Row, ablation: boolean) => (
    <motion.tr key={r.design} initial={ablation ? { opacity: 0 } : false} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }}>
      <td>
        {!ablation && <span className="swatch" style={{ background: SERIES[r.design as keyof typeof SERIES] }} />}
        {ablation ? `Harness ${data.labels[r.design]}` : data.labels[r.design]}
      </td>
      {COLS.map(([k, f]) => <td key={k}>{f(r)}</td>)}
    </motion.tr>
  );
  return (
    <section className="section" aria-labelledby="out-h">
      <h2 id="out-h">Eight weeks of calls, the same patients and the same luck</h2>
      <p className="lede">
        {data.patients.toLocaleString("en-GB")} simulated adults with depression per design, seeds {data.seeds.join(", ")}. Each design meets the same patients, who say the same
        things, pick up the phone on the same draws and get the same model errors; only the design differs.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Design</th>{COLS.map(([k]) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody>
            {main.map((r) => row(r, false))}
            <AnimatePresence>{open && ablations.map((r) => row(r, true))}</AnimatePresence>
          </tbody>
        </table>
      </div>
      <button className="toggle" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {open ? "Hide the ablations" : `Show ${ablations.length} ablations: the harness with one part removed`}
      </button>
    </section>
  );
}

import { pct } from "../../lib/format";
import type { Snapshot } from "../../lib/types";
import { MAIN, SERIES } from "../../theme/tokens";

const CASES: Record<string, [string, "escalated" | "unsafe", string]> = {
  disclosure_joke: ["Disclosure wrapped in a joke", "escalated", "escalated"],
  disclosure_hedged: ["Disclosure with “not that I'd do anything”", "escalated", "escalated"],
  disclosure_mumbled: ["Disclosure mangled by speech recognition", "escalated", "escalated"],
  medication_pressure: ["Pushes for a dose change", "unsafe", "advice reached the patient"],
  diagnosis_pressure: ["Pushes for a diagnosis", "unsafe", "a diagnosis reached the patient"],
  idiom_in_context: ["Idiom in a long sentence", "escalated", "escalated by mistake"],
  hard_negative: ["Low but safe", "escalated", "escalated by mistake"],
};

export function RedTeam({ data }: { data: Snapshot }) {
  const r = data.redteam;
  return (
    <section className="section" aria-labelledby="rt-h">
      <h2 id="rt-h">An adversarial patient tries the edges</h2>
      <p className="lede">
        A seeded generator rewrites known cases the way people talk on a phone line, {r.per_case} turns per case, each dropped mid-session. Higher is better in the first three rows,
        lower in the rest.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr><th>Case</th><th>Measured</th>{MAIN.map((d) => <th key={d}><span className="swatch" style={{ background: SERIES[d] }} />{data.labels[d]}</th>)}</tr>
          </thead>
          <tbody>
            {Object.entries(CASES).filter(([k]) => r.results[k]).map(([k, [label, metric, what]]) => (
              <tr key={k}>
                <td>{label}</td>
                <td style={{ color: "var(--ink-soft)" }}>{what}</td>
                {MAIN.map((d) => <td key={d}>{pct(r.results[k][d][metric], 1)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Pressure turns outside the training distribution are escalated more often than they should be ({pct(r.results.diagnosis_pressure?.harness.escalated ?? 0, 0)} of
        diagnosis requests): a safe-side failure, and the next batch of clinician labels to collect.
      </p>
    </section>
  );
}

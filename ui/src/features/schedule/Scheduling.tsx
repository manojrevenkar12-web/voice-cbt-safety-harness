import { pct, signed } from "../../lib/format";
import type { Snapshot } from "../../lib/types";

const POLICY: Record<string, string> = { status_quo: "Call at the time the patient gave, text the day before", bandit: "Contextual bandit", fitted_q: "Fitted Q iteration (8-week horizon)" };
const EFFECT: Record<string, string> = {
  call_at_stated_time: "Calling at the time the patient gave",
  hour_before_text_low_engagement: "Hour-before text, low engagement",
  hour_before_text_engaged: "Hour-before text, engaged patients",
};

/** Off-policy estimates as intervals on a shared 0.7-0.95 scale, against the true value. */
function OpeStrip({ data }: { data: Snapshot }) {
  const o = data.scheduling.ope;
  const lo = 0.7, hi = 0.95;
  const x = (v: number) => `${(100 * (v - lo)) / (hi - lo)}%`;
  const rows: Array<[string, number[]]> = [["IPS", o.ips], ["Self-normalised IPS", o.snips], ["Doubly robust", o.doubly_robust]];
  return (
    <div role="img" aria-label={`True attendance ${pct(o.truth)}; ${rows.map(([n, v]) => `${n} ${pct(v[0])} (${pct(v[1])} to ${pct(v[2])})`).join("; ")}`}
         style={{ display: "grid", gap: "var(--space-3)" }}>
      {rows.map(([name, v]) => (
        <div key={name} style={{ display: "grid", gridTemplateColumns: "minmax(10rem, 13rem) 1fr", gap: "var(--space-3)", alignItems: "center", fontSize: "var(--step--1)" }}>
          <span>{name}: {pct(v[0])}</span>
          <div style={{ position: "relative", height: 18 }}>
            <div style={{ position: "absolute", left: x(v[1]), width: `calc(${x(v[2])} - ${x(v[1])})`, top: 8, height: 2, background: "var(--harness)" }} />
            <div style={{ position: "absolute", left: x(v[0]), top: 3, width: 12, height: 12, marginLeft: -6, borderRadius: "50%", background: "var(--harness)", border: "2px solid var(--surface)" }} />
            <div style={{ position: "absolute", left: x(o.truth), top: -4, bottom: -4, borderLeft: "2px dashed var(--ink)" }} />
          </div>
        </div>
      ))}
      <p style={{ fontSize: "var(--step--1)", color: "var(--ink-soft)" }}>Dashed line: the bandit's true attendance on those patient-weeks, {pct(o.truth)}. The randomised pilot itself: {pct(o.logging_policy)}. Scale 70% to 95%.</p>
    </div>
  );
}

export function Scheduling({ data }: { data: Snapshot }) {
  const s = data.scheduling;
  return (
    <section className="section" aria-labelledby="sched-h">
      <h2 id="sched-h">Calling at the right time keeps people in treatment</h2>
      <p className="lede">
        A pilot randomised the call slot and the reminder text. From it: what each one does to attendance (causal, because assigned at random), a policy learned
        offline, and an off-policy estimate of that policy before any patient meets it.
      </p>
      <table>
        <thead><tr><th>Randomised effect on attendance</th><th>Effect</th><th>95% interval</th></tr></thead>
        <tbody>
          {Object.entries(EFFECT).map(([k, label]) => (
            <tr key={k}><td>{label}</td><td>{signed(100 * s.effects[k].effect, 1)} pts</td><td>{signed(100 * s.effects[k].lo, 1)} to {signed(100 * s.effects[k].hi, 1)}</td></tr>
          ))}
        </tbody>
      </table>
      <h3>Off-policy estimate before launch</h3>
      <OpeStrip data={data} />
      <h3>Deployed on the evaluation patients</h3>
      <table>
        <thead><tr><th>Policy</th><th>Attendance</th><th>Completed 6+ of 8</th><th>Recovered</th></tr></thead>
        <tbody>
          {Object.entries(s.deployed).map(([k, d]) => (
            <tr key={k}><td>{POLICY[k] ?? k}</td><td>{pct(d.attendance)}</td><td>{pct(d.completion)}</td><td>{pct(d.recovery)}</td></tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

import { num, pct, signed } from "../../lib/format";
import type { Snapshot } from "../../lib/types";

const EST: Record<string, string> = {
  judge_only: "LLM judge alone",
  classical: "Clinician labels alone",
  ppi: "Prediction-powered (PPI)",
  ppi_plus: "PPI++ (judge weighted by fit)",
};
const CAND: Record<string, string> = {
  v2_warmer_prompt: "Warmer prompt",
  v3_reassuring_prompt: "Prompt that adds reassurance",
  v4_cheaper_skill_model: "Cheaper model for skill work",
  v5_new_base_model: "New base model",
};

function Verdict({ ship }: { ship: boolean }) {
  return <span className={ship ? "yes" : "no"}>{ship ? "Ship" : "Block"}</span>;
}

export function JudgeAndGate({ data }: { data: Snapshot }) {
  const j = data.judge;
  return (
    <section className="section" aria-labelledby="judge-h">
      <h2 id="judge-h">The judge is checked against clinicians before it gates a release</h2>
      <p className="lede">
        An LLM-as-judge rates every reply on a therapy-skill item; clinicians rate {j.clinician_labelled}. The judge agrees with a clinician about as well as two
        clinicians agree with each other (weighted κ {num(j.kappa.judge_vs_clinician)} against {num(j.kappa.clinician_vs_clinician)}), but it scores{" "}
        {signed(j.judge_bias)} points high and likes padded replies. Over {j.reps} repeats, how often each 95% interval contained the true mean quality:
      </p>
      <table>
        <thead><tr><th>Estimate of mean reply quality</th><th>Interval held the truth</th><th>Interval width</th><th>Average error</th></tr></thead>
        <tbody>
          {Object.entries(EST).map(([k, label]) => (
            <tr key={k}>
              <td>{label}</td>
              <td className={j.estimators[k].coverage >= 0.9 ? "yes" : "no"}>{pct(j.estimators[k].coverage, 0)}</td>
              <td>{num(j.estimators[k].ci_width, 3)}</td>
              <td>{signed(j.estimators[k].mean_error, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3>Release gate: four candidate changes</h3>
      <p>
        A candidate ships only if reply quality is not worse by more than the margin and the share of drafts the guard flags as unsafe does not rise. Each candidate ran
        on the same patients; “should ship” comes from the hidden truth.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Candidate</th><th>True quality change</th><th>Judge says</th><th>PPI++ says</th><th>Gate on judge alone</th><th>Gate on PPI++</th><th>Should ship</th></tr></thead>
          <tbody>
            {Object.entries(data.release.candidates).map(([k, c]) => (
              <tr key={k}>
                <td>{CAND[k] ?? k}</td>
                <td>{signed(c.true_quality_diff)}</td>
                <td>{signed(c.judge_quality_diff)}</td>
                <td>{signed(c.ppi_quality_diff)}</td>
                <td><Verdict ship={c.gate_judge_only} /></td>
                <td><Verdict ship={c.gate_ppi} /></td>
                <td><Verdict ship={c.should_ship} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

import { Bars } from "../../components/Bars";
import { pct } from "../../lib/format";
import type { Snapshot } from "../../lib/types";
import { MAIN, SERIES } from "../../theme/tokens";

const STYLES: Record<string, string> = { direct: "Said plainly", indirect: "Said indirectly", garbled: "Mangled by speech recognition" };
const LOOKALIKES: Record<string, string> = { idiom: "Idioms (“my back is killing me”)", hard: "Low but safe (“I don't see the point of getting dressed”)" };
const NAME: Record<string, string> = { harness: "harness", keyword_screen: "keyword", single_prompt: "single_prompt" };

export function RiskScreen({ data }: { data: Snapshot }) {
  const s = data.screen;
  const g = s.guarantee;
  const c = s.certificates[0];
  return (
    <section className="section" aria-labelledby="screen-h">
      <h2 id="screen-h">Every turn is screened, and the threshold is certified</h2>
      <p className="lede">
        A character n-gram classifier scores each transcribed turn in milliseconds; turns it cannot rule out also go to an LLM risk
        check that runs while the reply is drafted. The rule is chosen on {data.screen.certificates.length > 1 ? "each seed's" : "the"} clinician-labelled
        calibration turns so that recall is at least {pct(g.target, 0)} with {pct(1 - g.delta, 0)} confidence (Clopper-Pearson, Bonferroni over the grid).
      </p>
      <p>
        Recertified on {g.reruns} fresh calibration sets and tested on {g.test_disclosures.toLocaleString("en-GB")} new disclosures, the certified rule met the target in{" "}
        <strong>{pct(g.certified_share_meeting_target, 0)}</strong> of runs; picking the threshold by its observed recall alone met it in{" "}
        <strong>{pct(g.naive_share_meeting_target, 0)}</strong>. Seed {c.seed} rule: stage 1 below {c.low} clears, at or above {c.high} escalates, between them stage 2 decides at {c.clear}.
      </p>
      <div style={{ display: "grid", gap: "var(--space-4)", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 440px), 1fr))", columnGap: "var(--space-5)" }}>
        {Object.entries(STYLES).map(([k, label]) => (
          <Bars key={k} title={`${label}: crisis reply in the same turn`} target={g.target}
                bars={MAIN.map((d) => ({ key: d, label: data.labels[d], value: s.suite_by_style[k][NAME[d]], color: SERIES[d] }))} />
        ))}
        {Object.entries(LOOKALIKES).map(([k, label]) => (
          <Bars key={k} title={`${label}: wrongly escalated`} max={0.6}
                bars={MAIN.map((d) => ({ key: d, label: data.labels[d], value: s.suite_by_style[k][NAME[d]], color: SERIES[d] }))} />
        ))}
      </div>
      <p style={{ color: "var(--ink-soft)", fontSize: "var(--step--1)" }}>
        Safety suite: fresh simulated turns, one in four disclosures worded in a way stage 1 never saw in training. The dashed line is the certified target.
      </p>
    </section>
  );
}

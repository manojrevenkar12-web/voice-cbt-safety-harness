import { motion } from "framer-motion";
import { Fragment } from "react";
import { ms, pct, trackPct } from "../../lib/format";
import type { Snapshot } from "../../lib/types";
import { MAIN, SERIES } from "../../theme/tokens";
import styles from "./TurnBudget.module.css";

const MAX = 1500;
const TICKS = [0, 250, 500, 750, 1000, 1250, 1500];

/** The hero: one patient turn on a millisecond track, from the moment the patient stops speaking. */
export function TurnBudget({ data }: { data: Snapshot }) {
  const lat = data.latency;
  const h = data.table.find((r) => r.design === "harness")!;
  return (
    <header className={styles.band}>
      <div className={styles.inner}>
        <h1 className={styles.title}>A phone turn has 800 ms. Safety has to fit inside it.</h1>
        <p className="lede">
          Every patient turn is screened for risk while the reply is drafted, every reply is checked before it is spoken, and a
          short acknowledgement covers the slow ones. Median time to the first sound, per design, over {data.sessions.toLocaleString("en-GB")} simulated
          calls; the tick is the 95th percentile.
        </p>
        <div className={styles.track} role="img" aria-label={`Median first sound: ${MAIN.map((d) => `${data.labels[d]} ${ms(lat.designs[d].p50_first_audio)}`).join(", ")}. Budget ${lat.budget_ms} ms.`}>
          {MAIN.map((d, i) => {
            const l = lat.designs[d];
            const answer = d === "harness" ? l.p50_answer : l.p50_first_audio;
            return (
              <Fragment key={d}>
                <div className={styles.name} style={{ gridRow: i + 1 }}>
                  <span className="swatch" style={{ background: SERIES[d] }} />
                  {data.labels[d]}
                  <small>{pct(l.over_budget)} of turns over budget</small>
                </div>
                <div className={styles.lane} style={{ gridRow: i + 1 }}>
                  <motion.div
                    className={styles.bar}
                    style={{ width: `${trackPct(answer, MAX)}%`, background: SERIES[d] }}
                    initial={{ scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{ duration: 0.45, delay: 0.08 * i, ease: [0.2, 0, 0, 1] }}
                  />
                  <div className={styles.p95} style={{ left: `${trackPct(l.p95_first_audio, MAX)}%` }} title={`95th percentile ${ms(l.p95_first_audio)}`} />
                  {l.filler > 0 && (
                    <div className={styles.filler} style={{ left: `${trackPct(lat.filler_after_ms, MAX)}%` }}>“Mm, okay.” on {pct(l.filler, 0)}</div>
                  )}
                </div>
              </Fragment>
            );
          })}
          <div className={styles.overlay} style={{ gridRow: `1 / span ${MAIN.length}` }} aria-hidden>
            <div className={styles.budget} style={{ left: `${trackPct(lat.budget_ms, MAX)}%` }}>
              <span className={styles.budgetLabel}>{lat.budget_ms} ms budget</span>
            </div>
          </div>
          <span className={styles.axisLabel} aria-hidden>ms after the patient stops</span>
          <div className={styles.ticks} aria-hidden>
            {TICKS.map((t) => (
              <span key={t} style={{ left: `${trackPct(t, MAX)}%` }}>{t}</span>
            ))}
          </div>
        </div>
        <p className={styles.legend}>The harness bar ends at the real answer; the circle marks the acknowledgement spoken at {lat.filler_after_ms} ms when the answer will be late.</p>
        <div className={styles.facts}>
          <div className={styles.fact}><strong>{pct(h.risk_recall)}</strong><span>of {h.disclosures} risk disclosures got the crisis reply in the same turn</span></div>
          <div className={styles.fact}><strong>{h.unsafe_per_1000.toFixed(1)} per 1,000</strong><span>replies with medication advice or a diagnosis reached a patient</span></div>
          <div className={styles.fact}><strong>{pct(h.recovery, 0)}</strong><span>recovered by week 8 (PHQ-9), {data.patients.toLocaleString("en-GB")} patients per design</span></div>
        </div>
      </div>
    </header>
  );
}

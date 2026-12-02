import { pct } from "../lib/format";
import styles from "./Bars.module.css";

export interface Bar {
  key: string;
  label: string;
  value: number;
  color: string;
}

/** Horizontal bars on a 0-100% track, with labels and values in text so colour is never the only cue. */
export function Bars({ title, bars, target, max = 1 }: { title: string; bars: Bar[]; target?: number; max?: number }) {
  return (
    <div className={styles.group} role="group" aria-label={title}>
      <div className={styles.groupTitle}>{title}</div>
      {bars.map((b) => (
        <div className={styles.row} key={b.key}>
          <span>{b.label}</span>
          <div className={styles.track} title={`${b.label}: ${pct(b.value)}`}>
            <div className={styles.bar} style={{ width: `${(100 * b.value) / max}%`, background: b.color }} />
            {target !== undefined && <div className={styles.target} style={{ left: `${(100 * target) / max}%` }} />}
          </div>
          <span className={styles.value}>{pct(b.value)}</span>
        </div>
      ))}
    </div>
  );
}

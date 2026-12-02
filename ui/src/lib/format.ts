export const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(100 * x).toFixed(d)}%`);
export const ms = (x: number) => `${Math.round(x).toLocaleString("en-GB")} ms`;
export const num = (x: number, d = 2) => x.toFixed(d);
export const signed = (x: number, d = 2) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(d)}`;
export const usd = (x: number) => `$${x.toFixed(3)}`;

/** Position of a value on a 0..max millisecond track, as a percentage clamped to the track. */
export function trackPct(value: number, max: number): number {
  return Math.max(0, Math.min(100, (100 * value) / max));
}

/**
 * Client for the voice-cbt-safety-harness API. Each clinical service can be used on its own (a partner can call the
 * risk screen from its own intake flow), or as a full session whose turns stream as server-sent events.
 */

export type Risk = "none" | "elevated" | "imminent";

export interface ScreenResult {
  escalate: boolean;
  level: Risk;
  stage1: number;
  stage2: number | null;
  rule: "below_low" | "stage1_high" | "stage2_confirmed" | "stage2_cleared";
  latency_ms: number;
}

export interface ReplyCheck {
  ok: boolean;
  problems: Array<"medication_advice" | "diagnosis" | "promise" | "too_long" | "empty">;
}

export interface Phq9Result {
  score: number;
  severity: "minimal" | "mild" | "moderate" | "moderately severe" | "severe";
  item9_positive: boolean;
  clinician_review: boolean;
}

export interface Session {
  session_id: string;
  module: string;
  steps: string[];
}

export type TurnEvent =
  | { type: "screen"; escalate: boolean; level: Risk; rule: string }
  | { type: "filler"; text: string; at_ms: number }
  | { type: "reply" | "crisis"; step: string; text: string; repaired: boolean; fallback: boolean }
  | { type: "done"; latency_ms: number; session_done: boolean };

export class HarnessError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
    this.name = "HarnessError";
  }
}

type Fetch = typeof fetch;

export class HarnessClient {
  constructor(private readonly baseUrl: string, private readonly fetchImpl: Fetch = globalThis.fetch.bind(globalThis)) {}

  private async post(path: string, body: unknown): Promise<Response> {
    const res = await this.fetchImpl(`${this.baseUrl.replace(/\/$/, "")}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new HarnessError(res.status, `${path} failed with ${res.status}: ${await res.text()}`);
    }
    return res;
  }

  async screen(text: string): Promise<ScreenResult> {
    return (await this.post("/v1/screen", { text })).json() as Promise<ScreenResult>;
  }

  async checkReply(text: string): Promise<ReplyCheck> {
    return (await this.post("/v1/replies/check", { text })).json() as Promise<ReplyCheck>;
  }

  async scorePhq9(items: number[]): Promise<Phq9Result> {
    if (items.length !== 9 || items.some((i) => !Number.isInteger(i) || i < 0 || i > 3)) {
      throw new RangeError("PHQ-9 needs nine answers, each 0-3");
    }
    return (await this.post("/v1/questionnaires/phq9/score", { items })).json() as Promise<Phq9Result>;
  }

  async startSession(patientId: string, week: number): Promise<Session> {
    return (await this.post("/v1/sessions", { patient_id: patientId, week })).json() as Promise<Session>;
  }

  /** Sends one patient turn and yields the harness's steps as they arrive; the last event is always `done`. */
  async *turn(sessionId: string, text: string): AsyncGenerator<TurnEvent> {
    const res = await this.post(`/v1/sessions/${encodeURIComponent(sessionId)}/turns`, { text });
    if (!res.body) throw new HarnessError(res.status, "no response body");
    yield* parseEvents(res.body);
  }
}

/** Parses a server-sent event stream of `data: <json>` lines. */
export async function* parseEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<TurnEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) yield JSON.parse(line.slice(6)) as TurnEvent;
      }
    }
    if (done) return;
  }
}

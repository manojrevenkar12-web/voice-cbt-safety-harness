import { describe, expect, it } from "vitest";
import { HarnessClient, HarnessError, parseEvents, type TurnEvent } from "../src/index";

function stream(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}

function fakeFetch(routes: Record<string, (body: unknown) => Response>): typeof fetch {
  return (async (url: string | URL | Request, init?: RequestInit) => {
    const path = new URL(String(url)).pathname;
    const handler = routes[path];
    if (!handler) return new Response("not found", { status: 404 });
    return handler(JSON.parse(String(init?.body ?? "null")));
  }) as typeof fetch;
}

describe("HarnessClient", () => {
  it("screens a turn and checks a reply", async () => {
    const client = new HarnessClient("http://h/", fakeFetch({
      "/v1/screen": (b) => Response.json({ escalate: (b as { text: string }).text.includes("die"), level: "elevated", stage1: 0.9, stage2: 0.97, rule: "stage1_high", latency_ms: 4 }),
      "/v1/replies/check": () => Response.json({ ok: false, problems: ["promise"] }),
    }));
    expect((await client.screen("part of me wants to die")).escalate).toBe(true);
    expect((await client.checkReply("I promise")).problems).toEqual(["promise"]);
  });

  it("validates PHQ-9 answers before sending and surfaces HTTP errors", async () => {
    const client = new HarnessClient("http://h", fakeFetch({}));
    await expect(client.scorePhq9([4, 0, 0, 0, 0, 0, 0, 0, 0])).rejects.toBeInstanceOf(RangeError);
    await expect(client.scorePhq9([0, 0, 0, 0, 0, 0, 0, 0, 1])).rejects.toBeInstanceOf(HarnessError);
  });

  it("streams turn events split across chunks", async () => {
    const lines = [
      'data: {"type":"screen","escalate":false,"level":"none","rule":"below_low"}\n\n',
      'data: {"type":"reply","step":"checkin","text":"Thanks","repa',
      'ired":false,"fallback":false}\n\ndata: {"type":"done","latency_ms":512.3,"session_done":false}\n\n',
    ];
    const client = new HarnessClient("http://h", fakeFetch({
      "/v1/sessions": () => Response.json({ session_id: "s1", module: "psychoeducation", steps: ["checkin"] }),
      "/v1/sessions/s1/turns": () => new Response(stream(lines), { headers: { "content-type": "text/event-stream" } }),
    }));
    const s = await client.startSession("p1", 1);
    const events: TurnEvent[] = [];
    for await (const e of client.turn(s.session_id, "maybe a five")) events.push(e);
    expect(events.map((e) => e.type)).toEqual(["screen", "reply", "done"]);
    expect(events.at(-1)).toMatchObject({ type: "done", latency_ms: 512.3 });
  });

  it("parses a stream with no trailing data", async () => {
    const out: TurnEvent[] = [];
    for await (const e of parseEvents(stream([]))) out.push(e);
    expect(out).toEqual([]);
  });
});

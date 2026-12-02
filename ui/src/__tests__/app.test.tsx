import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { trackPct } from "../lib/format";
import fixture from "./fixture.json";

afterEach(() => vi.restoreAllMocks());

const ok = () => new Response(JSON.stringify(fixture));

describe("dashboard", () => {
  it("shows a skeleton, then the turn budget and every section", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(ok());
    render(<App />);
    expect(screen.getAllByLabelText("Loading results").length).toBeGreaterThan(0);
    await waitFor(() => expect(screen.getByText(/A phone turn has 800.ms/)).toBeTruthy());
    for (const h of [/Every turn is screened/, /Eight weeks of calls/, /The judge is checked/, /Calling at the right time/, /An adversarial patient/]) {
      expect(screen.getByRole("heading", { name: h })).toBeTruthy();
    }
    expect(screen.getAllByText("This harness").length).toBeGreaterThan(2);
  });

  it("explains a failed load and retries", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("", { status: 404 })).mockResolvedValue(ok());
    render(<App />);
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    expect(screen.getByText(/answered 404/)).toBeTruthy();
    fireEvent.click(screen.getByText("Try again"));
    await waitFor(() => expect(screen.getByText(/A phone turn has 800.ms/)).toBeTruthy());
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("shows an empty state when there are no results", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ ...fixture, table: [] })));
    render(<App />);
    await waitFor(() => expect(screen.getByText("No results yet")).toBeTruthy());
  });

  it("opens the ablations on request", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(ok());
    render(<App />);
    const button = await screen.findByRole("button", { name: /ablations/ });
    expect(screen.queryByText("Harness without the reply guard")).toBeNull();
    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    await waitFor(() => expect(screen.getByText("Harness without the reply guard")).toBeTruthy());
  });
});

describe("track scale", () => {
  it("clamps to the track", () => {
    expect(trackPct(750, 1500)).toBe(50);
    expect(trackPct(-5, 1500)).toBe(0);
    expect(trackPct(4000, 1500)).toBe(100);
  });
});

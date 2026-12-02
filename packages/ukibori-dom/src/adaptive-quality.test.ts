import { describe, expect, it } from "vitest";
import {
  AdaptiveQualityController,
  BUDGET_FRACTION,
  DEFAULT_REFRESH_MS,
  DEFAULT_SETTLE_MS,
  DOWN_WINDOW,
  REVERT_MS,
  UP_HOLD_MS,
  UP_WINDOW,
  estimateRefreshPeriod,
  renderQualityForTier,
  resolveAdaptiveQuality,
  snapRefreshPeriod,
} from "./adaptive-quality";

/** A controller on a fake clock with helpers to feed interactive frames. */
function harness(setting?: Parameters<typeof resolveAdaptiveQuality>[0], refreshMs = 1000 / 120) {
  let now = 0;
  const controller = new AdaptiveQualityController(() => now, setting);
  controller.refreshProbe(new Array(20).fill(refreshMs));
  /**
   * One interactive frame every refresh: rendered at the controller's tier,
   * its queue work done `gpuMs` after the later of its submit and the
   * previous completion (a GPU that takes `gpuMs` per frame).
   */
  let lastDone = -Infinity;
  const frame = (gpuMs: number, interval = refreshMs) => {
    now += interval;
    const tier = controller.tierForFrame(true);
    controller.frameInterval(interval);
    controller.frameRendered(tier, true);
    const submit = now;
    const done = Math.max(submit, lastDone) + gpuMs;
    lastDone = done;
    controller.frameCompleted(tier, true, submit, done);
    return tier;
  };
  return {
    controller,
    frame,
    frames: (n: number, gpuMs: number, interval?: number) => {
      const tiers: string[] = [];
      for (let i = 0; i < n; i++) tiers.push(frame(gpuMs, interval));
      return tiers;
    },
    advance: (ms: number) => {
      now += ms;
    },
    get now() {
      return now;
    },
  };
}

describe("adaptive quality — setting", () => {
  it("normalizes the public setting", () => {
    expect(resolveAdaptiveQuality(undefined)).toEqual({ mode: "auto", tier: "full", settleMs: DEFAULT_SETTLE_MS });
    expect(resolveAdaptiveQuality(true)).toEqual({ mode: "auto", tier: "full", settleMs: DEFAULT_SETTLE_MS });
    expect(resolveAdaptiveQuality(false).mode).toBe("off");
    expect(resolveAdaptiveQuality({ tier: "low" })).toEqual({ mode: "fixed", tier: "low", settleMs: DEFAULT_SETTLE_MS });
    expect(resolveAdaptiveQuality({ settleMs: 300 })).toEqual({ mode: "auto", tier: "full", settleMs: 300 });
    // invalid values fall back to the defaults
    expect(resolveAdaptiveQuality({ tier: "ultra" as never, settleMs: -1 })).toEqual({
      mode: "auto",
      tier: "full",
      settleMs: DEFAULT_SETTLE_MS,
    });
  });

  it("picks the refresh rate explaining the most deltas (jitter never selects a faster display)", () => {
    // 120 Hz vsync with jitter: many deltas near 7.6 / 9.1 ms
    const jittery = [7.6, 9.1, 7.6, 9.0, 8.3, 7.7, 9.0, 8.4, 7.6, 9.1, 8.3, 16.7];
    expect(estimateRefreshPeriod(jittery)).toBeCloseTo(1000 / 120);
    expect(estimateRefreshPeriod([16.7, 16.6, 33.4, 16.7])).toBeCloseTo(1000 / 60);
    expect(estimateRefreshPeriod([6.9, 7.0, 6.95, 6.9])).toBeCloseTo(1000 / 144);
    expect(estimateRefreshPeriod([200])).toBeNull();
  });

  it("caps the shadow decimation at 2 CSS px per decimated texel", () => {
    expect(renderQualityForTier("full", 2)).toEqual({ shadowScale: 1, bloomStride: 1 });
    expect(renderQualityForTier("low", 2)).toEqual({ shadowScale: 4, bloomStride: 4 });
    expect(renderQualityForTier("low", 1)).toEqual({ shadowScale: 2, bloomStride: 4 });
    expect(renderQualityForTier("low", 1.5)).toEqual({ shadowScale: 2, bloomStride: 4 });
    expect(renderQualityForTier("medium", 1)).toEqual({ shadowScale: 2, bloomStride: 2 });
    expect(renderQualityForTier("medium", 0.75)).toEqual({ shadowScale: 1, bloomStride: 2 });
  });

  it("snaps measured periods to common refresh rates", () => {
    expect(snapRefreshPeriod(8.4)).toBeCloseTo(1000 / 120);
    expect(snapRefreshPeriod(16.9)).toBeCloseTo(1000 / 60);
    expect(snapRefreshPeriod(6.9)).toBeCloseTo(1000 / 144);
    expect(snapRefreshPeriod(33)).toBeCloseTo(1000 / 30);
  });

  it("estimates the refresh period from a probe, and lowers it from shorter frame intervals only", () => {
    const controller = new AdaptiveQualityController(() => 0);
    expect(controller.refreshMs).toBeCloseTo(DEFAULT_REFRESH_MS);
    controller.refreshProbe([16.7, 16.6, 16.7, 16.8, 16.6, 40, 16.7, 16.6]);
    expect(controller.refreshMs).toBeCloseTo(1000 / 60);
    expect(controller.state().refreshSource).toBe("probe");
    // long intervals (a slow GPU / input device) never raise it
    for (let i = 0; i < 30; i++) controller.frameInterval(33.3);
    expect(controller.refreshMs).toBeCloseTo(1000 / 60);
    // consistently shorter intervals (moved to a 120 Hz display) lower it
    for (let i = 0; i < 30; i++) controller.frameInterval(8.3 + (i % 3) * 0.2);
    expect(controller.refreshMs).toBeCloseTo(1000 / 120);
    expect(controller.state().refreshSource).toBe("frames");
    expect(controller.budgetMs).toBeCloseTo((1000 / 120) * BUDGET_FRACTION);
  });
});

describe("adaptive quality — per-frame tier", () => {
  it("static frames are always full; interactive frames use the current tier", () => {
    const h = harness();
    expect(h.controller.tierForFrame(false)).toBe("full");
    expect(h.controller.tierForFrame(true)).toBe("full");
    h.frames(DOWN_WINDOW, 30);
    expect(h.controller.tierForFrame(true)).toBe("medium");
    expect(h.controller.tierForFrame(false)).toBe("full");
    expect(h.controller.needsSettle("medium", true)).toBe(true);
    expect(h.controller.needsSettle("full", true)).toBe(false);
    expect(h.controller.needsSettle("medium", false)).toBe(false);
  });

  it("a fixed tier applies to every frame and never asks for a settle redraw", () => {
    const h = harness({ tier: "low" });
    expect(h.controller.tierForFrame(false)).toBe("low");
    expect(h.controller.tierForFrame(true)).toBe("low");
    expect(h.controller.needsSettle("low", true)).toBe(false);
    h.frames(40, 30);
    expect(h.controller.state().changes).toBe(0);
    expect(h.controller.state().mode).toBe("fixed");
  });

  it("disabled: always full, no measurement decisions", () => {
    const h = harness(false);
    h.frames(40, 30);
    expect(h.controller.tierForFrame(true)).toBe("full");
    expect(h.controller.state().changes).toBe(0);
    expect(h.controller.state().mode).toBe("off");
  });
});

describe("adaptive quality — hysteresis", () => {
  it("stays full on a GPU within budget, even with occasional spikes", () => {
    const h = harness();
    // 3 ms per frame at 120 Hz with one 12 ms spike every 10 frames
    for (let i = 0; i < 200; i++) h.frame(i % 10 === 0 ? 12 : 3);
    expect(h.controller.tierForFrame(true)).toBe("full");
    expect(h.controller.state().changes).toBe(0);
  });

  it("over-budget estimates alone (delivery latency, no late frames) do not step down", () => {
    const h = harness();
    // 8 ms per frame at 120 Hz: over the 7.5 ms budget but never late
    // (done - submit stays below 1.25 refresh periods) and no missed intervals
    h.frames(100, 8);
    expect(h.controller.tierForFrame(true)).toBe("full");
  });

  it("steps down one tier per full window of slow frames, then stays at the lightest", () => {
    const h = harness();
    const tiers = h.frames(DOWN_WINDOW * 4, 20);
    expect(tiers.slice(0, DOWN_WINDOW)).toEqual(new Array(DOWN_WINDOW).fill("full"));
    expect(tiers.slice(DOWN_WINDOW, DOWN_WINDOW * 2)).toEqual(new Array(DOWN_WINDOW).fill("medium"));
    expect(tiers.slice(DOWN_WINDOW * 2)).toEqual(new Array(DOWN_WINDOW * 2).fill("low"));
    const state = h.controller.state();
    expect(state.changes).toBe(2);
    expect(state.lastChange).toMatchObject({ from: "medium", to: "low" });
    expect(state.lastChange!.reason).toMatch(/over the .* budget/);
    expect(state.tierCostMs.full).toBeGreaterThan(state.budgetMs);
  });

  it("a frame rendered before a change does not count for the new tier", () => {
    const h = harness();
    h.frames(DOWN_WINDOW, 20);
    expect(h.controller.interactiveTier).toBe("medium");
    // a late completion of a full-tier frame arrives after the change
    h.controller.frameCompleted("full", true, h.now, h.now + 40);
    expect(h.controller.state().recentGpuMs).toEqual([]);
  });

  it("steps back up only after the hold time and when the heavier tier is predicted to fit", () => {
    const h = harness();
    h.frames(DOWN_WINDOW, 20); // -> medium (full measured at ~20 ms)
    expect(h.controller.interactiveTier).toBe("medium");
    // fast frames, but the full tier's own measurement is fresh and too slow
    h.frames(UP_WINDOW, 1);
    expect(h.controller.interactiveTier).toBe("medium");
    // the measurement expires; the prediction (2 x 1 ms) fits now
    h.advance(10_000);
    h.frames(UP_WINDOW, 1);
    expect(h.controller.interactiveTier).toBe("full");
    expect(h.controller.state().lastChange).toMatchObject({ from: "medium", to: "full" });
  });

  it("an up-step reverted quickly doubles the hold time (no ping-pong)", () => {
    const h = harness();
    // an isolated settle frame after the backlog drained: a fresh 2 ms full cost
    const fitsFull = () => {
      h.advance(200);
      h.controller.frameCompleted("full", false, h.now, h.now + 2);
    };
    h.frames(DOWN_WINDOW, 20); // -> medium
    fitsFull();
    h.advance(UP_HOLD_MS);
    h.frames(UP_WINDOW, 1); // -> full
    expect(h.controller.interactiveTier).toBe("full");
    h.frames(DOWN_WINDOW, 20); // reverted within REVERT_MS -> medium; the hold doubles
    expect(h.controller.interactiveTier).toBe("medium");
    expect(h.now - h.controller.state().lastChange!.atMs).toBeLessThan(REVERT_MS);
    fitsFull();
    // fast frames spanning 1.5 x the base hold: still inside the doubled hold
    h.frames(UP_WINDOW, 1, (UP_HOLD_MS * 1.5) / UP_WINDOW);
    expect(h.controller.interactiveTier).toBe("medium");
    fitsFull();
    // past 2 x the base hold the step up happens
    h.advance(UP_HOLD_MS);
    h.frames(UP_WINDOW, 1);
    expect(h.controller.interactiveTier).toBe("full");
  });

  it("settle (static) full-quality frames refresh the full tier's cost", () => {
    const h = harness();
    h.frames(DOWN_WINDOW, 20); // -> medium
    h.advance(200); // the slow frames' backlog drains
    h.controller.frameCompleted("full", false, h.now, h.now + 2);
    expect(h.controller.state().tierCostMs.full).toBe(2);
    // the fresh full measurement (2 ms) fits: step up without waiting for the TTL
    h.advance(UP_HOLD_MS);
    h.frames(UP_WINDOW, 1);
    expect(h.controller.interactiveTier).toBe("full");
  });

  it("re-configuring the mode resets to full", () => {
    const h = harness();
    h.frames(DOWN_WINDOW, 20);
    expect(h.controller.interactiveTier).toBe("medium");
    expect(h.controller.configure({ tier: "low" })).toBe(true);
    expect(h.controller.interactiveTier).toBe("low");
    expect(h.controller.configure({ tier: "low" })).toBe(false);
    expect(h.controller.configure(true)).toBe(true);
    expect(h.controller.interactiveTier).toBe("full");
  });
});

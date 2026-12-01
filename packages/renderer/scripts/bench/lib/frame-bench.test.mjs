// Unit tests for the frame benchmark's pure summarization (bench:frame).
import { describe, expect, it } from "vitest";
import {
  busyPerWindow,
  formatMarkdown,
  mainThreadFromTrace,
  mergeIntervals,
  quantiles,
  spreadText,
  summarizePhase,
  throttleWarnings,
} from "./frame-bench.mjs";

const phases = (totalMs, skipped = false) => ({
  floorMs: 0, measureMs: 0.1, regionMs: 0, sceneBuildMs: 0.2, backendMs: totalMs - 0.3, overlayMs: 0, totalMs, skipped,
});
const gpu = (bytes) => ({
  renderWidth: 100, renderHeight: 50,
  hostPhases: { encodeMs: 0.1, fingerprintMs: 0.2, classifyMs: 0.05, planningMs: 0, stagesMs: 0.5, finalizeMs: 0.01, totalMs: 0.9 },
  passDurations: { upload: 0.1, height: 0, normal: 0, shadow: 0.3, reconstruction: 0, lighting: 0.1, presentation: 0 },
  bytesUploaded: bytes, submissions: 4, dispatchCount: 4, newAllocations: 0,
  executed: ["upload", "shadow"], reasons: ["light-direction"], planMode: "full",
});

function rawPhase() {
  return {
    mode: "interactive",
    markTime: 1000,
    rafTimes: [1000, 1010, 1020, 1030],
    records: [
      { end: 1005, phases: phases(1), gpu: gpu(10), timingIndex: 0 },
      { end: 1015, phases: phases(3), gpu: gpu(30), timingIndex: 1 },
      { end: 1025, phases: phases(0.1, true), gpu: null },
    ],
    timings: [
      { status: "ok", totalGpuMs: 2, passGpuMs: { shadow: 1.5, lighting: 0.5 } },
      { status: "ok", totalGpuMs: 4, passGpuMs: { shadow: 3, lighting: 1 } },
    ],
    page: { visibilityState: "visible", backend: "webgpu", crossOriginIsolated: true },
  };
}

describe("frame bench statistics", () => {
  it("quantiles ignore non-finite values and report null when empty", () => {
    expect(quantiles([3, 1, 2, NaN, undefined])).toEqual({ n: 3, median: 2, p90: 3 });
    expect(quantiles([])).toEqual({ n: 0, median: null, p90: null });
  });

  it("merges overlapping intervals and splits busy time per window", () => {
    const merged = mergeIntervals([[5, 8], [0, 2], [1, 3], [9, 9]]);
    expect(merged).toEqual([[0, 3], [5, 8]]);
    expect(busyPerWindow(merged, [0, 4, 6, 10])).toEqual([3, 1, 2]);
  });

  it("finds the mark's renderer main thread and its toplevel tasks", () => {
    const events = [
      { ph: "M", name: "thread_name", pid: 7, tid: 1, args: { name: "CrRendererMain" } },
      { ph: "M", name: "thread_name", pid: 7, tid: 2, args: { name: "Compositor" } },
      { ph: "R", name: "mark", cat: "blink.user_timing", pid: 7, tid: 1, ts: 5000 },
      { ph: "X", name: "RunTask", cat: "toplevel", pid: 7, tid: 1, ts: 6000, dur: 2000 },
      { ph: "X", name: "RunTask", cat: "toplevel", pid: 7, tid: 1, ts: 7000, dur: 2000 },
      { ph: "X", name: "RunTask", cat: "toplevel", pid: 7, tid: 2, ts: 6000, dur: 9000 },
      { ph: "X", name: "RunTask", cat: "toplevel", pid: 8, tid: 1, ts: 6000, dur: 9000 },
    ];
    expect(mainThreadFromTrace(events, "mark")).toEqual({ markTraceMs: 5, merged: [[6, 9]] });
    expect(mainThreadFromTrace(events, "missing")).toBeNull();
  });

  it("summarizes GPU-rendered frames only and aligns main-thread busy time to rAF windows", () => {
    const summary = summarizePhase([{ raw: rawPhase(), mainThread: { markTraceMs: 50, merged: [[52, 54], [61, 62]] } }]);
    expect(summary.gpuFrames).toBe(2);
    expect(summary.skippedRenders).toBe(1);
    expect(summary.rafInterval.median).toBe(10);
    expect(summary.effectiveFps).toBeCloseTo((2 * 1000) / 30);
    expect(summary.cpu.renderTotal).toEqual({ n: 2, median: 2, p90: 3 });
    expect(summary.gpu.total).toEqual({ n: 2, median: 3, p90: 4 });
    expect(summary.gpu.stages.shadow.median).toBeCloseTo(2.25);
    expect(summary.gpu.stages.height.n).toBe(0);
    expect(summary.uploadBytes.median).toBe(20);
    expect(summary.mainThread.busyPerFrame).toEqual({ n: 3, median: 1, p90: 2 });
  });

  it("pools runs without mixing their timing indices", () => {
    const a = rawPhase();
    const b = rawPhase();
    b.timings = [
      { status: "ok", totalGpuMs: 10, passGpuMs: {} },
      { status: "ok", totalGpuMs: 20, passGpuMs: {} },
    ];
    const pooled = summarizePhase([{ raw: a, mainThread: null }, { raw: b, mainThread: null }]);
    expect(pooled.gpu.total.n).toBe(4);
    expect(pooled.gpu.total.p90).toBe(20);
    expect(pooled.rafInterval.n).toBe(6);
    expect(pooled.mainThread).toBeNull();
  });

  it("warns when rAF is throttled or the page is hidden", () => {
    const raw = rawPhase();
    raw.rafTimes = [0, 500, 1000];
    const summary = summarizePhase([{ raw, mainThread: null }]);
    const warnings = throttleWarnings(summary, { ...raw.page, visibilityState: "hidden" });
    expect(warnings.some((w) => w.includes("throttled"))).toBe(true);
    expect(warnings.some((w) => w.includes("hidden"))).toBe(true);
    expect(throttleWarnings(summarizePhase([{ raw: rawPhase(), mainThread: null }]), rawPhase().page)).toEqual([]);
  });

  it("reports the relative spread of run medians", () => {
    expect(spreadText([10, 11])).toBe("9.5%");
    expect(spreadText([10])).toBe("—");
  });

  it("formats a Markdown report with one row per condition", () => {
    const condition = { variant: "a", dpr: 1, interactive: summarizePhase([{ raw: rawPhase(), mainThread: null }]), gpuOnly: summarizePhase([{ raw: rawPhase(), mainThread: null }]), warnings: [] };
    const doc = {
      env: { timestamp: "t", commit: "abcdef0123", workingTreeDirty: false, adapter: "gpu", browser: "Chrome", mode: "headed" },
      params: { frames: 3, runs: 1 },
      pooled: [condition],
      runs: [{ run: 1, conditions: [condition] }],
    };
    const md = formatMarkdown(doc);
    expect(md).toContain("| A · DPR 1 | 100×50 |");
    expect(md).toContain("No throttling warnings");
  });
});

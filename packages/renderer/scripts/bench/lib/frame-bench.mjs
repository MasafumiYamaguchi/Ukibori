// Pure summarization / formatting for `npm run bench:frame`
// (scripts/bench-frame.mjs). No I/O here, so it is unit-tested under vitest.

import { median, percentile } from "./stats.mjs";

export const FRAME_BENCH_SCHEMA = "ukibori-frame-bench/1";
// GPU timestamp stages (phase 2-2: lighting..presentation are one "composite"
// stage; "lighting" appears only with the debug lighting compute pass).
export const GPU_STAGES = ["height", "normal", "shadow", "reconstruction", "lighting", "composite"];
// Scheduler stages whose host command-encoding time is in frame.passDurations.
export const HOST_STAGES = ["height", "normal", "shadow", "reconstruction", "lighting", "presentation"];
/** rAF interval median above this is reported as throttled (60 Hz = 16.7 ms). */
export const THROTTLE_LIMIT_MS = 17;

/** { n, median, p90 } of the finite values (null statistics when empty). */
export function quantiles(values) {
  const sorted = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (sorted.length === 0) return { n: 0, median: null, p90: null };
  return { n: sorted.length, median: median(sorted), p90: percentile(sorted, 0.9) };
}

/** Sort and merge overlapping [start, end] intervals. */
export function mergeIntervals(intervals) {
  const sorted = intervals.filter(([s, e]) => e > s).sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const [s, e] of sorted) {
    const last = merged[merged.length - 1];
    if (last !== undefined && s <= last[1]) {
      last[1] = Math.max(last[1], e);
    } else {
      merged.push([s, e]);
    }
  }
  return merged;
}

/**
 * Busy time inside each consecutive [bounds[i], bounds[i+1]) window, from
 * merged (sorted, disjoint) busy intervals. Returns bounds.length - 1 values.
 */
export function busyPerWindow(merged, bounds) {
  const out = [];
  let j = 0;
  for (let i = 0; i + 1 < bounds.length; i++) {
    const lo = bounds[i];
    const hi = bounds[i + 1];
    while (j < merged.length && merged[j][1] <= lo) j++;
    let busy = 0;
    for (let k = j; k < merged.length && merged[k][0] < hi; k++) {
      busy += Math.max(0, Math.min(hi, merged[k][1]) - Math.max(lo, merged[k][0]));
    }
    out.push(busy);
  }
  return out;
}

/**
 * Renderer main-thread task intervals (ms, trace clock) from Chrome trace
 * events recorded with the `toplevel` category, plus the trace timestamp of
 * the `performance.mark(markName)` used to align the page clock.
 *
 * The page's renderer main thread is the `CrRendererMain` thread of the
 * process that emitted the mark.
 */
export function mainThreadFromTrace(events, markName) {
  const mark = events.find((e) => e.name === markName && typeof e.ts === "number");
  if (mark === undefined) return null;
  const pid = mark.pid;
  const mainTids = new Set(
    events
      .filter((e) => e.ph === "M" && e.name === "thread_name" && e.pid === pid && e.args?.name === "CrRendererMain")
      .map((e) => e.tid),
  );
  const tid = mainTids.size > 0 ? [...mainTids][0] : mark.tid;
  const intervals = [];
  for (const e of events) {
    if (e.pid !== pid || e.tid !== tid || e.ph !== "X" || typeof e.dur !== "number") continue;
    if (!String(e.cat ?? "").split(",").includes("toplevel")) continue;
    intervals.push([e.ts / 1000, (e.ts + e.dur) / 1000]);
  }
  return { markTraceMs: mark.ts / 1000, merged: mergeIntervals(intervals) };
}

const sum = (values) => values.reduce((a, b) => a + b, 0);
const stagesHostMs = (gpu) => sum(HOST_STAGES.map((s) => gpu.passDurations?.[s] ?? 0));

/** Per-phase series for the CPU breakdown of one phase's GPU-rendered frames. */
function cpuBreakdown(gpuRecords) {
  const field = (pick) => quantiles(gpuRecords.map(pick));
  return {
    renderTotal: field((r) => r.phases.totalMs),
    floorMeasure: field((r) => r.phases.floorMs),
    domMeasure: field((r) => r.phases.measureMs),
    region: field((r) => r.phases.regionMs),
    sceneBuild: field((r) => r.phases.sceneBuildMs),
    pipelineTotal: field((r) => r.gpu.hostPhases?.totalMs ?? r.phases.backendMs),
    encode: field((r) => r.gpu.hostPhases?.encodeMs),
    fingerprint: field((r) => r.gpu.hostPhases?.fingerprintMs),
    classify: field((r) => r.gpu.hostPhases?.classifyMs),
    planning: field((r) => r.gpu.hostPhases?.planningMs),
    upload: field((r) => r.gpu.passDurations?.upload ?? 0),
    gpuCommands: field((r) => stagesHostMs(r.gpu)),
    finalize: field((r) => r.gpu.hostPhases?.finalizeMs),
    overlay: field((r) => r.phases.overlayMs),
  };
}

function gpuStageSeries(gpuRecords, timings) {
  const ok = gpuRecords.map((r) => timings[r.timingIndex]).filter((t) => t?.status === "ok");
  const stages = {};
  for (const stage of GPU_STAGES) {
    stages[stage] = quantiles(ok.map((t) => t.passGpuMs?.[stage]).filter((v) => v !== undefined));
  }
  const statuses = {};
  for (const r of gpuRecords) {
    const status = timings[r.timingIndex]?.status ?? "pending";
    statuses[status] = (statuses[status] ?? 0) + 1;
  }
  return { total: quantiles(ok.map((t) => t.totalGpuMs)), stages, statuses };
}

/**
 * Summarize one or more runs of the same phase (`runPhaseInPage` outputs),
 * pooling their per-frame series. Each item is `{ raw, mainThread }` where
 * `mainThread` is `mainThreadFromTrace()` output or null.
 */
export function summarizePhase(items) {
  const gpuRecords = [];
  const timings = [];
  const rafIntervals = [];
  const busy = [];
  let renders = 0;
  let skipped = 0;
  let windowMs = 0;
  let busyTotal = 0;
  let traced = 0;
  const tierCounts = {};
  const adaptiveStates = [];
  const settles = [];
  for (const { raw, mainThread } of items) {
    for (const r of raw.records) if (r.gpu !== null && r.tier) tierCounts[r.tier] = (tierCounts[r.tier] ?? 0) + 1;
    if (raw.adaptive) adaptiveStates.push(raw.adaptive);
    if (raw.settle) settles.push(raw.settle);
    const base = timings.length;
    timings.push(...raw.timings);
    renders += raw.records.length;
    skipped += raw.records.filter((r) => r.phases.skipped).length;
    const runGpu = raw.records
      .filter((r) => r.gpu !== null)
      .map((r) => ({ ...r, timingIndex: r.timingIndex + base }));
    gpuRecords.push(...runGpu);
    for (let i = 1; i < raw.rafTimes.length; i++) rafIntervals.push(raw.rafTimes[i] - raw.rafTimes[i - 1]);
    const runWindow =
      raw.mode === "interactive" && raw.rafTimes.length > 1
        ? raw.rafTimes[raw.rafTimes.length - 1] - raw.rafTimes[0]
        : runGpu.length > 0 && raw.markTime !== null
          ? runGpu[runGpu.length - 1].end - raw.markTime
          : 0;
    windowMs += runWindow;
    if (mainThread && raw.markTime !== null && raw.rafTimes.length > 1) {
      const offset = mainThread.markTraceMs - raw.markTime;
      const perFrame = busyPerWindow(mainThread.merged, raw.rafTimes.map((t) => t + offset));
      busy.push(...perFrame);
      busyTotal += sum(perFrame);
      traced += runWindow;
    }
  }
  const mode = items[0]?.raw.mode ?? "unknown";
  return {
    mode,
    renders,
    gpuFrames: gpuRecords.length,
    skippedRenders: skipped,
    windowMs,
    effectiveFps: windowMs > 0 ? (gpuRecords.length * 1000) / windowMs : null,
    rafInterval: quantiles(rafIntervals),
    renderSize: gpuRecords[0] ? { width: gpuRecords[0].gpu.renderWidth, height: gpuRecords[0].gpu.renderHeight } : null,
    cpu: cpuBreakdown(gpuRecords),
    gpu: gpuStageSeries(gpuRecords, timings),
    uploadBytes: quantiles(gpuRecords.map((r) => r.gpu.bytesUploaded)),
    submissions: quantiles(gpuRecords.map((r) => r.gpu.submissions)),
    dispatches: quantiles(gpuRecords.map((r) => r.gpu.dispatchCount)),
    executedStages: mostCommon(gpuRecords.map((r) => r.gpu.executed.join(","))),
    invalidationReasons: mostCommon(gpuRecords.map((r) => r.gpu.reasons.join(","))),
    sceneSource: mostCommon(gpuRecords.map((r) => r.gpu.sceneSource ?? "—")),
    sceneReused: mostCommon(gpuRecords.map((r) => String(r.gpu.sceneReused ?? "—"))),
    mainThread: busy.length > 0 ? { busyPerFrame: quantiles(busy), busyShare: traced > 0 ? busyTotal / traced : null } : null,
    // phase 3-2 adaptive quality: frames per tier, the controller state when
    // the motion stopped (per run) and the settle redraw after it
    tiers: tierCounts,
    adaptive: adaptiveStates,
    settle: settles,
  };
}

function mostCommon(values) {
  const counts = new Map();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  let best = null;
  for (const [v, c] of counts) if (best === null || c > best.count) best = { value: v, count: c };
  return best;
}

export function throttleWarnings(phase, page) {
  const warnings = [];
  const med = phase.rafInterval.median;
  if (med !== null && med > THROTTLE_LIMIT_MS) {
    warnings.push(`rAF interval median ${med.toFixed(2)} ms > ${THROTTLE_LIMIT_MS} ms: the page is being throttled`);
  }
  if (page.visibilityState !== "visible") warnings.push(`document.visibilityState = ${page.visibilityState}`);
  if (page.backend !== "webgpu") warnings.push(`backend = ${page.backend} (not WebGPU)`);
  if (page.crossOriginIsolated === false) warnings.push("page not cross-origin isolated: CPU timers are coarsened to 0.1 ms");
  if (phase.gpu.total.n === 0) warnings.push("no GPU timestamp results (timestamp-query unavailable?)");
  return warnings;
}

// ── Markdown ────────────────────────────────────────────────────────────

const f = (v, digits = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "—" : v.toFixed(digits));
const mp = (q, digits = 2) => `${f(q?.median, digits)} / ${f(q?.p90, digits)}`;
const label = (c) => `${c.variant.toUpperCase()} · DPR ${c.dpr}`;

export function formatMarkdown(doc) {
  const lines = [];
  const conditions = doc.pooled;
  lines.push(`frame bench — ${doc.env.timestamp} — commit ${doc.env.commit.slice(0, 7)}${doc.env.workingTreeDirty ? " (dirty)" : ""}`);
  lines.push(`${doc.env.adapter ?? "unknown adapter"} · ${doc.env.browser} · ${doc.env.mode} · ${doc.params.frames} frames × ${doc.params.runs} runs (pooled; median / p90)`);
  lines.push("");
  lines.push("### Overview");
  lines.push("");
  lines.push("| condition | render size | rAF interval ms | effective fps | render() CPU ms | main-thread busy ms/frame | GPU total ms (interactive) | GPU total ms (GPU only) | upload KB | submits |");
  lines.push("|---|---|---|---|---|---|---|---|---|---|");
  for (const c of conditions) {
    const i = c.interactive;
    const g = c.gpuOnly;
    const size = i.renderSize ? `${i.renderSize.width}×${i.renderSize.height}` : "—";
    lines.push(
      `| ${label(c)} | ${size} | ${mp(i.rafInterval)} | ${f(i.effectiveFps, 1)} | ${mp(i.cpu.renderTotal)} | ${mp(i.mainThread?.busyPerFrame)} | ${mp(i.gpu.total)} | ${mp(g.gpu.total)} | ${f((i.uploadBytes.median ?? NaN) / 1024, 1)} | ${f(i.submissions.median, 0)} |`,
    );
  }
  lines.push("");
  lines.push("### Frame composition (interactive)");
  lines.push("");
  lines.push("| condition | GPU frames / renders | executed stages (most common) | invalidation reasons | scene source / DOM scene reused (most common) | dispatches | upload KB median / p90 |");
  lines.push("|---|---|---|---|---|---|---|");
  for (const c of conditions) {
    const i = c.interactive;
    lines.push(
      `| ${label(c)} | ${i.gpuFrames} / ${i.renders} | ${i.executedStages?.value ?? "—"} | ${i.invalidationReasons?.value ?? "—"} | ${i.sceneSource?.value ?? "—"} (${i.sceneSource?.count ?? 0}/${i.gpuFrames}) / ${i.sceneReused?.value ?? "—"} | ${f(i.dispatches.median, 0)} | ${f((i.uploadBytes.median ?? NaN) / 1024, 1)} / ${f((i.uploadBytes.p90 ?? NaN) / 1024, 1)} |`,
    );
  }
  lines.push("");
  lines.push("### GPU time by stage (GPU only, ms, median / p90; — = stage not executed)");
  lines.push("");
  lines.push(`| condition | ${GPU_STAGES.join(" | ")} | total |`);
  lines.push(`|---|${GPU_STAGES.map(() => "---").join("|")}|---|`);
  for (const c of conditions) {
    const g = c.gpuOnly.gpu;
    lines.push(`| ${label(c)} | ${GPU_STAGES.map((s) => mp(g.stages[s])).join(" | ")} | ${mp(g.total)} |`);
  }
  lines.push("");
  lines.push("### GPU time by stage (interactive, ms, median)");
  lines.push("");
  lines.push(`| condition | ${GPU_STAGES.join(" | ")} | total |`);
  lines.push(`|---|${GPU_STAGES.map(() => "---").join("|")}|---|`);
  for (const c of conditions) {
    const g = c.interactive.gpu;
    lines.push(`| ${label(c)} | ${GPU_STAGES.map((s) => f(g.stages[s].median)).join(" | ")} | ${f(g.total.median)} |`);
  }
  lines.push("");
  lines.push("### Adaptive quality (interactive; phase 3-2)");
  lines.push("");
  lines.push("| condition | GPU frames by tier (full / medium / low) | mode | tier at stop | changes (last) | refresh ms (source) | budget ms | GPU estimate median ms | settle redraw after stop | tier after settle |");
  lines.push("|---|---|---|---|---|---|---|---|---|---|");
  for (const c of conditions) {
    const i = c.interactive;
    const t = i.tiers ?? {};
    const a = (i.adaptive ?? [])[i.adaptive?.length - 1];
    const st = i.settle ?? [];
    const last = a?.lastChange ? `${a.lastChange.from}→${a.lastChange.to}` : "—";
    lines.push(
      `| ${label(c)} | ${t.full ?? 0} / ${t.medium ?? 0} / ${t.low ?? 0} | ${a?.mode ?? "—"} | ${(i.adaptive ?? []).map((x) => x.tier).join(", ") || "—"} | ${(i.adaptive ?? []).map((x) => x.changes).join(", ") || "—"} (${last}) | ${f(a?.refreshMs)} (${a?.refreshSource ?? "—"}) | ${f(a?.budgetMs)} | ${(i.adaptive ?? []).map((x) => f(x.gpuMs)).join(", ") || "—"} | ${st.map((x) => x.redraws).join(", ") || "—"} | ${st.map((x) => x.tierAfter).join(", ") || "—"} |`,
    );
  }
  lines.push("");
  lines.push("### render() CPU breakdown (interactive, ms, median / p90)");
  lines.push("");
  const cols = [
    ["floor", "floorMeasure"],
    ["DOM measure", "domMeasure"],
    ["region", "region"],
    ["scene build", "sceneBuild"],
    ["encode", "encode"],
    ["fingerprint", "fingerprint"],
    ["diff", "classify"],
    ["planning", "planning"],
    ["upload", "upload"],
    ["GPU commands", "gpuCommands"],
    ["finalize", "finalize"],
    ["overlay", "overlay"],
    ["render() total", "renderTotal"],
  ];
  lines.push(`| condition | ${cols.map(([name]) => name).join(" | ")} |`);
  lines.push(`|---|${cols.map(() => "---").join("|")}|`);
  for (const c of conditions) {
    lines.push(`| ${label(c)} | ${cols.map(([, key]) => mp(c.interactive.cpu[key], 3)).join(" | ")} |`);
  }
  lines.push("");
  lines.push("### Run-to-run spread (medians per run)");
  lines.push("");
  lines.push("| condition | metric | " + doc.runs.map((_, i) => `run ${i + 1}`).join(" | ") + " | spread |");
  lines.push("|---|---|" + doc.runs.map(() => "---").join("|") + "|---|");
  const metrics = [
    ["GPU only total ms", (p) => p.gpuOnly.gpu.total.median],
    ["interactive GPU total ms", (p) => p.interactive.gpu.total.median],
    ["render() CPU ms", (p) => p.interactive.cpu.renderTotal.median],
    ["main-thread busy ms/frame", (p) => p.interactive.mainThread?.busyPerFrame.median ?? null],
    ["effective fps", (p) => p.interactive.effectiveFps],
  ];
  for (const c of conditions) {
    for (const [name, pick] of metrics) {
      const values = doc.runs.map((run) => {
        const match = run.conditions.find((rc) => rc.variant === c.variant && rc.dpr === c.dpr);
        return match ? pick(match) : null;
      });
      lines.push(`| ${label(c)} | ${name} | ${values.map((v) => f(v)).join(" | ")} | ${spreadText(values)} |`);
    }
  }
  const warnings = doc.runs.flatMap((run, i) => run.conditions.flatMap((c) => c.warnings.map((w) => `run ${i + 1} ${label(c)}: ${w}`)));
  lines.push("");
  lines.push(warnings.length === 0 ? "No throttling warnings (rAF interval median ≤ 17 ms in every condition)." : "Warnings:\n" + warnings.map((w) => `- ${w}`).join("\n"));
  return lines.join("\n");
}

/** (max - min) / mean of the finite values, as a percentage string. */
export function spreadText(values) {
  const finite = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (finite.length < 2) return "—";
  const mean = sum(finite) / finite.length;
  if (mean === 0) return "0%";
  return `${(((Math.max(...finite) - Math.min(...finite)) / mean) * 100).toFixed(1)}%`;
}

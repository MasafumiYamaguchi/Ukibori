// In-page drivers for `npm run bench:frame` (scripts/bench-frame.mjs).
//
// These functions are serialized with `Function.prototype.toString()` and
// evaluated inside the demo roughs page (`roughs.html?bench=1`) through the
// Chrome DevTools Protocol, so they must be self-contained: no imports, no
// closure over module scope. Each returns a plain JSON-serializable object.
//
// The light is moved the way a user moves it: a synthetic `pointermove` on
// `window` per step, handled by the page's own pointer handler -> React state
// -> <Ukibori> -> UkiboriDom.setLight / setLightPosition -> scheduleRender ->
// render(). Every UkiboriDom.render() call is observed by wrapping the layer
// instance's `render` (the scheduler calls `this.render()`), and its debug
// statistics are read right after the call, outside the timed region.

/** Wait until the bench hook exposes a WebGPU layer that has rendered. */
export async function waitReadyInPage({ timeoutMs }) {
  const deadline = performance.now() + timeoutMs;
  for (;;) {
    const hook = window.__ukiboriBench;
    const state = hook?.layer?.debugState();
    if (state !== undefined && state.renderSerial > 0 && state.gpuRenderSerial > 0) {
      await document.fonts.ready;
      return {
        ok: state.backend === "webgpu",
        backend: state.backend,
        reason: state.gpuFallbackReason,
        variant: hook.variant,
      };
    }
    if (state !== undefined && state.backend === "cpu" && state.gpuFallbackReason !== null) {
      return { ok: false, backend: "cpu", reason: state.gpuFallbackReason, variant: hook.variant };
    }
    if (performance.now() > deadline) {
      return { ok: false, backend: state?.backend ?? "none", reason: "timed out waiting for the first GPU frame" };
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

/**
 * mode "interactive": one pointermove per rAF; the layer renders through its
 * normal rAF scheduling (GPU work may pipeline).
 * mode "gpuOnly": the next pointermove is dispatched only after the previous
 * frame's GPU timestamp result has resolved (no pipelining).
 */
export async function runPhaseInPage({ mode, frames, warmup, markName, timeoutMs }) {
  const hook = window.__ukiboriBench;
  const layer = hook.layer;
  const wrap = document.querySelector(".stage-wrap");
  const rect = wrap.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  // One revolution per measured window, an ellipse inside the stage.
  const rx = rect.width * 0.36;
  const ry = rect.height * 0.36;
  const step = (Math.PI * 2) / Math.max(1, frames);
  let stepIndex = 0;
  const movePointer = () => {
    const angle = -2.2 + stepIndex * step;
    stepIndex += 1;
    window.dispatchEvent(
      new PointerEvent("pointermove", {
        clientX: cx + Math.cos(angle) * rx,
        clientY: cy + Math.sin(angle) * ry,
        bubbles: true,
        pointerType: "mouse",
      }),
    );
  };

  const records = [];
  const timings = [];
  let recording = false;
  let lastGpuSerial = layer.debugState().gpuRenderSerial;
  let gpuWaiter = null;
  const original = layer.render;
  layer.render = function benchRender() {
    original.call(this);
    const end = performance.now();
    const state = layer.debugState();
    const gpuRendered = state.gpuRenderSerial !== lastGpuSerial;
    lastGpuSerial = state.gpuRenderSerial;
    if (!recording) {
      if (gpuRendered && gpuWaiter !== null) gpuWaiter(state.gpuFrame.frame.gpuTiming);
      return;
    }
    const record = {
      end,
      phases: state.lastRenderPhases,
      gpu: null,
      // phase 3-2: the quality tier this frame was rendered at
      tier: state.adaptiveQuality?.lastFrameTier ?? null,
      tierInteractive: state.adaptiveQuality?.lastFrameInteractive ?? null,
    };
    if (gpuRendered && state.gpuFrame !== null) {
      const frame = state.gpuFrame.frame;
      record.gpu = {
        renderWidth: frame.renderWidth,
        renderHeight: frame.renderHeight,
        hostPhases: frame.hostPhases ?? null,
        passDurations: frame.frame.passDurations,
        bytesUploaded: frame.frame.bytesUploaded,
        submissions: frame.frame.submissions,
        dispatchCount: frame.frame.dispatchCount,
        newAllocations: frame.frame.newAllocations,
        executed: frame.invalidation.executed,
        reasons: frame.invalidation.reasons,
        planMode: frame.planning.mode,
        sceneSource: frame.sceneSource ?? null,
        sceneReused: state.lastRenderPhases.sceneReused ?? null,
      };
      const index = timings.length;
      timings.push(null);
      record.timingIndex = index;
      frame.gpuTiming.then((result) => {
        timings[index] = result;
      });
      if (gpuWaiter !== null) gpuWaiter(frame.gpuTiming);
    }
    records.push(record);
  };

  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  const withTimeout = (promise, ms) =>
    Promise.race([promise, new Promise((resolve) => setTimeout(() => resolve(null), ms))]);
  const rafTimes = [];
  let markTime = null;
  try {
    if (mode === "interactive") {
      for (let i = 0; i < warmup + frames; i++) {
        const t = await nextFrame();
        if (i === warmup) {
          recording = true;
          performance.mark(markName);
          markTime = performance.now();
        }
        if (i >= warmup) rafTimes.push(t);
        movePointer();
      }
      // One more frame boundary closes the last interval; let the trailing
      // scheduled render land.
      rafTimes.push(await nextFrame());
      await nextFrame();
      recording = false;
    } else {
      const waitGpu = () =>
        new Promise((resolve) => {
          gpuWaiter = (timing) => {
            gpuWaiter = null;
            resolve(timing);
          };
        });
      for (let i = 0; i < warmup + frames; i++) {
        if (i === warmup) {
          recording = true;
          markTime = performance.now();
        }
        const rendered = waitGpu();
        movePointer();
        const timing = await withTimeout(rendered, timeoutMs);
        if (timing === null) throw new Error(`gpuOnly: no GPU frame within ${timeoutMs} ms at step ${i}`);
        await withTimeout(timing, timeoutMs);
      }
      recording = false;
    }
    // Settle outstanding timestamp readbacks.
    const deadline = performance.now() + timeoutMs;
    while (timings.some((t) => t === null) && performance.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
  } finally {
    layer.render = original;
    gpuWaiter = null;
  }
  // Phase 3-2: the motion has stopped — wait past the settle delay and
  // record whether the full-quality redraw happened.
  const adaptiveAtStop = layer.debugState().adaptiveQuality ?? null;
  let settle = null;
  if (adaptiveAtStop !== null) {
    const serialAtStop = layer.debugState().gpuRenderSerial;
    await new Promise((resolve) => setTimeout(resolve, adaptiveAtStop.settleMs + 250));
    const after = layer.debugState();
    settle = {
      tierAtStop: adaptiveAtStop.lastFrameTier,
      pendingAtStop: adaptiveAtStop.settlePending,
      tierAfter: after.adaptiveQuality.lastFrameTier,
      interactiveAfter: after.adaptiveQuality.lastFrameInteractive,
      redraws: after.adaptiveQuality.settleRedraws - adaptiveAtStop.settleRedraws,
      gpuFramesAfterStop: after.gpuRenderSerial - serialAtStop,
    };
  }
  const state = layer.debugState();
  return {
    mode,
    markTime,
    rafTimes,
    records,
    timings,
    adaptive: adaptiveAtStop,
    settle,
    page: {
      visibilityState: document.visibilityState,
      hasFocus: document.hasFocus(),
      innerWidth,
      innerHeight,
      devicePixelRatio,
      crossOriginIsolated,
      renderSize: state.renderSize,
      renderDpr: state.dpr,
      nodeCount: state.nodeCount,
      backend: state.backend,
      gpuDiagnostics: state.gpuDiagnostics,
      stage: { width: rect.width, height: rect.height },
    },
  };
}

/** Adapter / browser description for the result header. */
export async function describeEnvironmentInPage() {
  let adapter = null;
  try {
    const a = await navigator.gpu?.requestAdapter();
    if (a) {
      const info = a.info ?? {};
      adapter = {
        vendor: info.vendor ?? "",
        architecture: info.architecture ?? "",
        device: info.device ?? "",
        description: info.description ?? "",
        timestampQuery: a.features.has("timestamp-query"),
      };
    }
  } catch {
    adapter = null;
  }
  return { userAgent: navigator.userAgent, adapter };
}

/**
 * Screenshot driver (`bench:frame --screenshots`): move the pointer (the
 * light) to the stage-relative position `(u, v)` — client position
 * `center + (u, v) * max(stageWidth, stageHeight) / 2`, so for the A rough
 * the light's xy is exactly `(u, v)` — then wait until a GPU frame rendered
 * after the move has finished on the GPU (its timestamp result resolved) and
 * two more animation frames have been presented. Returns the stage rectangle
 * in CSS px (the screenshot clip).
 */
export async function shotLightInPage({ u, v, timeoutMs }) {
  const layer = window.__ukiboriBench.layer;
  const wrap = document.querySelector(".stage-wrap");
  const rect = wrap.getBoundingClientRect();
  const half = Math.max(rect.width, rect.height) / 2;
  const before = layer.debugState().gpuRenderSerial;
  window.dispatchEvent(
    new PointerEvent("pointermove", {
      clientX: rect.left + rect.width / 2 + u * half,
      clientY: rect.top + rect.height / 2 + v * half,
      bubbles: true,
      pointerType: "mouse",
    }),
  );
  const deadline = performance.now() + timeoutMs;
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  for (;;) {
    await nextFrame();
    const state = layer.debugState();
    if (state.gpuRenderSerial !== before && state.gpuFrame !== null) {
      await state.gpuFrame.frame.gpuTiming;
      break;
    }
    if (performance.now() > deadline) throw new Error(`no GPU frame within ${timeoutMs} ms after the light move`);
  }
  // let a few frames settle (no further renders are scheduled once idle)
  for (let i = 0; i < 4; i++) await nextFrame();
  await new Promise((resolve) => setTimeout(resolve, 100));
  return { x: rect.left, y: rect.top, width: rect.width, height: rect.height };
}

/**
 * Stress driver (`bench:frame --stress`): with the light at the screenshot
 * preset `(u, v)`, submit `frames` renders back to back (the light direction
 * alternates by 1e-3 so every frame recomputes the shadow) without waiting
 * for the GPU between them, so the GPU stays saturated; then await every
 * frame's timestamp result and return the per-stage medians (ms).
 */
export async function stressInPage({ u, v, frames, timeoutMs }) {
  const layer = window.__ukiboriBench.layer;
  const wrap = document.querySelector(".stage-wrap");
  const rect = wrap.getBoundingClientRect();
  const half = Math.max(rect.width, rect.height) / 2;
  window.dispatchEvent(
    new PointerEvent("pointermove", {
      clientX: rect.left + rect.width / 2 + u * half,
      clientY: rect.top + rect.height / 2 + v * half,
      bubbles: true,
      pointerType: "mouse",
    }),
  );
  for (let i = 0; i < 6; i++) await new Promise((resolve) => requestAnimationFrame(resolve));
  const light = layer.light;
  const base = { ...light.direction };
  const timings = [];
  for (let i = 0; i < frames; i++) {
    const e = i % 2 === 0 ? 1e-3 : -1e-3;
    layer.setLight({ x: base.x + e, y: base.y, z: base.z }, light.intensity, light.angularRadius, light.color);
    layer.render();
    const state = layer.debugState();
    if (state.gpuFrame !== null) timings.push(state.gpuFrame.frame.gpuTiming);
  }
  const results = await Promise.race([
    Promise.all(timings),
    new Promise((resolve) => setTimeout(() => resolve(null), timeoutMs)),
  ]);
  if (results === null) throw new Error("stress: timed out");
  const stages = {};
  for (const r of results) {
    if (!r) continue;
    for (const [k, val] of Object.entries(r.passGpuMs ?? {})) {
      const ms = typeof val === "number" ? val : val?.ms ?? val?.gpuMs;
      if (typeof ms === "number") (stages[k] ??= []).push(ms);
    }
    if (typeof r.totalGpuMs === "number") (stages.total ??= []).push(r.totalGpuMs);
    (stages.status ??= []).push(r.status === "ok" ? 1 : 0);
  }
  const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  return { frames: results.length, sample: results[results.length - 1], medians: Object.fromEntries(Object.entries(stages).map(([k, a]) => [k, median(a)])) };
}

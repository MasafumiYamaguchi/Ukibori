// Real-Chrome integration harness for the UkiboriDom WebGPU path
// (UkiboriDom -> OverlayCanvas -> GpuScenePipeline -> REAL GPU canvas).
//
// Verifies, for DPR 1 / 1.5 / 2 and for in-layer DPR changes:
//   1. backend === "webgpu" and gpuFallbackReason === null (no silent fallback)
//   2. render extent == floor(region * dpr) 窶・NEVER DPRﾂｲ (dpr applied once)
//   3. the presented canvas backing store matches the render extent
//   4. no width/height attribute write happens after the last presentation
//      submit of a frame, and a retained re-render performs NO backing-store
//      write and NO new submission (the presented frame must survive)
//   5. the presented frames contain NON-TRANSPARENT surface pixels with a
//      transparent base plane, verified through TEST-ONLY staging copies of
//      the presented texture 窶・the exact Windows blank-frame regression.
//
// PIXEL READBACK NOTES (Windows/D3D specifics this harness is built around):
//   - The staging copy MUST be submitted in the SAME TASK as the present.
//     After an await, Chrome recycles the D3DSharedImage swapchain backing
//     ("Destroyed texture ... used in a submit") and late copies read zeros.
//   - drawImage from such canvases returns transparent content even when the
//     presented frame is opaque; it is informational only here.
//   - Production overlay frames are made stage-readable by wrapping the
//     layer-internal pipeline with debugReadback: true (pixels unchanged).
//
// The runner (scripts/test-webgpu-dom.mjs) parses only the first line of the
// #result block below.

import { UkiboriDom, buildScene } from "../src/index";
import { composeSdfHeightField, lightScene } from "ukibori-renderer";
import { GEAR_SHAPE, maskAlphaAt } from "./svg-gear-fixture.mjs";

const MARKER_PASS = "UKIBORI_DOM_GPU_PASS";
const MARKER_FAIL = "UKIBORI_DOM_GPU_FAIL";
const MARKER_SKIP = "UKIBORI_DOM_GPU_SKIP";

const BUTTON_RECT = { left: 100, top: 200, width: 160, height: 44 };
/** button rect inflated by the default 64 margin */
const REGION = { x: 36, y: 136, w: 288, h: 172 };

const BUTTON_OPTIONS = {
  id: "primary",
  shape: { kind: "roundedRect", radius: 10 },
  elevation: 4,
  thickness: 2,
  bevelWidth: 3,
  material: "silicone",
};

const failures = [];
const notes = [];
/** Every uncaptured error from every device created by this harness. */
const gpuErrors = [];
function note(text) {
  notes.push(text);
}
function check(condition, label) {
  if (!condition) {
    failures.push(label);
  }
}
function observeDevice(device, label) {
  device.onuncapturederror = (event) => {
    const message = String(event.error?.message ?? event.error);
    gpuErrors.push(`${label}: ${message}`);
  };
  return device;
}

/**
 * Minimal self-contained control (loaded by probe.html WITHOUT any
 * ukibori-dom code or bundling): one device, one canvas, the renderer ESM
 * file directly, one flatScene render, one staging readback. If this cannot
 * produce opaque pixels while the renderer parity harness can on the same
 * machine, the difference is purely page/runner-level.
 */
export async function runProbe() {
  const result = { marker: "PROBE_FAIL", detail: "" };
  try {
    const mod = await import("./renderer-index.js");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      result.detail = "no adapter";
      return result;
    }
    const device = observeDevice(await adapter.requestDevice(), "probe");
    const format = navigator.gpu.getPreferredCanvasFormat();
    const scene = mod.createScene({
      width: 100,
      height: 80,
      surfaces: [
        {
          id: "flat",
          position: { x: 10, y: 20 },
          size: { x: 60, y: 40 },
          elevation: 2,
          thickness: 3,
          shape: { kind: "roundedRect", radius: 8 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
    const canvas = document.createElement("canvas");
    canvas.width = 0;
    canvas.height = 0;
    document.body.appendChild(canvas);
    const context = canvas.getContext("webgpu");
    device.pushErrorScope("validation");
    const pipeline = new mod.GpuScenePipeline(device, context, format);
    try {
      const stats = pipeline.render({ scene, dpr: 1, debugReadback: true });
      // SAME-TASK copy submit: awaiting anything before the blit lets the
      // D3D swapchain recycle the presented texture (destroyed-texture
      // invalid copy -> silent zeros).
      const handle = submitPresentedCopy(device, context, stats.renderWidth, stats.renderHeight);
      const error = await device.popErrorScope();
      const rows = await stagingReadback(handle);
      result.detail =
        `extent=${stats.renderWidth}x${stats.renderHeight} maxAlpha=${stagingMaxAlpha(rows)} ` +
        `gpuError=${error ? error.message : "none"} ` +
        `deviceErrors=[${gpuErrors.join(" | ")}]`;
      result.marker = stagingMaxAlpha(rows) > 0 ? "PROBE_PASS" : "PROBE_TRANSPARENT";
    } finally {
      pipeline.dispose();
      canvas.remove();
    }
  } catch (error) {
    result.detail = String((error && error.stack) ?? error) + ` deviceErrors=[${gpuErrors.join(" | ")}]`;
  }
  return result;
}
function eq(actual, expected, label) {
  check(
    actual === expected,
    `${label}: expected ${expected}, got ${actual}`,
  );
}

/**
 * Deterministic scheduler: renders run only when flush() is called, so every
 * assertion has a fixed happens-before relation to the frames it inspects.
 */
const pending = [];
function schedule(cb) {
  pending.push(cb);
}
function flush() {
  const copy = [...pending];
  pending.length = 0;
  for (const cb of copy) {
    cb();
  }
}

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

/**
 * Replace instance width/height accessors with RECORDING ones that DELEGATE
 * to the real prototype accessors, logging into a shared timeline. Models
 * real browser semantics under test: ANY assignment, even same-value, resets
 * the canvas bitmap/context.
 */
function instrumentBackingStore(canvas, timeline) {
  const proto = Object.getPrototypeOf(canvas);
  const widthDesc = Object.getOwnPropertyDescriptor(proto, "width");
  const heightDesc = Object.getOwnPropertyDescriptor(proto, "height");
  if (!widthDesc || !heightDesc || !widthDesc.set || !heightDesc.set) {
    throw new Error("cannot instrument canvas size accessors");
  }
  Object.defineProperty(canvas, "width", {
    configurable: true,
    get: () => widthDesc.get.call(canvas),
    set: (value) => {
      timeline.push(`resize-width ${widthDesc.get.call(canvas)}->${value}`);
      widthDesc.set.call(canvas, value);
    },
  });
  Object.defineProperty(canvas, "height", {
    configurable: true,
    get: () => heightDesc.get.call(canvas),
    set: (value) => {
      timeline.push(`resize-height ${heightDesc.get.call(canvas)}->${value}`);
      heightDesc.set.call(canvas, value);
    },
  });
}

function wrapQueueSubmit(device, timeline) {
  const queue = device.queue;
  const raw = queue.submit.bind(queue);
  queue.submit = (commandBuffers) => {
    timeline.push("submit");
    return raw(commandBuffers);
  };
}

/**
 * Coarse-grid scan of the whole canvas: reports max alpha and the count of
 * opaque texels. INFORMATIONAL ONLY: drawImage from a D3DSharedImage-backed
 * WebGPU canvas whose backing store was resized returns transparent content
 * in headless Chrome even when the presented frame is opaque 窶・staging copies
 * (submitPresentedCopy) are the ground truth for all assertions.
 */
function scanCanvas(gpuCanvas) {
  const probe = document.createElement("canvas");
  probe.width = gpuCanvas.width;
  probe.height = gpuCanvas.height;
  const ctx = probe.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(gpuCanvas, 0, 0);
  const step = Math.max(4, Math.floor(Math.min(gpuCanvas.width, gpuCanvas.height) / 16));
  let maxAlpha = 0;
  let opaque = 0;
  let total = 0;
  for (let y = 0; y < gpuCanvas.height; y += step) {
    for (let x = 0; x < gpuCanvas.width; x += step) {
      const a = ctx.getImageData(x, y, 1, 1).data[3];
      total++;
      if (a > maxAlpha) {
        maxAlpha = a;
      }
      if (a === 255) {
        opaque++;
      }
    }
  }
  return { maxAlpha, opaque, total };
}

function surfaceCenterPoint(dpr) {
  // Button center in CSS (180, 222) -> region-relative device pixels.
  return [Math.floor((180 - REGION.x) * dpr), Math.floor((222 - REGION.y) * dpr)];
}
function basePlanePoint(dpr) {
  // A point inside the shadow margin (lit base plane -> transparent).
  return [Math.floor(10 * dpr), Math.floor(10 * dpr)];
}

function makeStage() {
  const stage = document.createElement("div");
  document.body.appendChild(stage);
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Press me";
  stage.appendChild(button);
  const rect = { ...BUTTON_RECT, x: BUTTON_RECT.left, y: BUTTON_RECT.top };
  button.getBoundingClientRect = () =>
    ({
      ...rect,
      right: rect.x + rect.width,
      bottom: rect.y + rect.height,
      toJSON: () => rect,
    });
  return { stage, button };
}

function makeGlyphStage() {
  const stage = document.createElement("div");
  stage.style.setProperty("--glyph-color", "rgb(255, 0, 0)");
  document.body.appendChild(stage);
  const glyph = document.createElement("span");
  glyph.textContent = "PLAY";
  glyph.style.color = "var(--glyph-color)";
  stage.appendChild(glyph);
  const rect = { ...BUTTON_RECT, x: BUTTON_RECT.left, y: BUTTON_RECT.top };
  glyph.getBoundingClientRect = () => ({
    ...rect,
    right: rect.x + rect.width,
    bottom: rect.y + rect.height,
    toJSON: () => rect,
  });
  return { stage, glyph };
}

/** The lazily created WebGPU canvas (overlay-internal accessor, test seam). */
function gpuCanvasOf(layer) {
  return layer.overlay.gpuCanvas();
}

/**
 * TEST-ONLY: force COPY_SRC on the PRODUCTION overlay frames by wrapping the
 * layer-internal GpuScenePipeline.render (runtime access to the private
 * field 窶・the same test-seam convention the unit tests use). The rendered
 * pixels are identical; only the canvas texture gains COPY_SRC so the
 * presented frame can be stage-read back IN THE SAME TASK as the present.
 * drawImage is NOT a reliable readback for D3DSharedImage-backed canvases
 * whose backing store was resized (returns transparent), which is why every
 * pixel assertion here goes through staging copies instead.
 */
function wrapPipelineDebugReadback(layer) {
  const pipeline = layer.gpuPipeline;
  if (!pipeline) {
    throw new Error("layer has no internal gpuPipeline");
  }
  const original = pipeline.render.bind(pipeline);
  pipeline.render = (input) => original({ ...input, debugReadback: true });
}

/** One normalized RGBA pixel out of tightly packed staging rows. */
function stagingPixel(rows, width, [x, y]) {
  const p = (y * width + x) * 4;
  const pixel = [rows[p], rows[p + 1], rows[p + 2], rows[p + 3]];
  return navigator.gpu.getPreferredCanvasFormat() === "bgra8unorm"
    ? [pixel[2], pixel[1], pixel[0], pixel[3]]
    : pixel;
}

function assertFrameHealthy(layer, gpuCanvas, timeline, dpr, phaseLabel) {
  const state = layer.debugState();
  eq(state.backend, "webgpu", `${phaseLabel} backend`);
  eq(state.gpuFallbackReason, null, `${phaseLabel} gpuFallbackReason`);

  // DPR applied EXACTLY ONCE (device-pixel extents, never DPR^2).
  const expectedW = Math.floor(REGION.w * dpr);
  const expectedH = Math.floor(REGION.h * dpr);
  eq(state.gpuFrame.frame.renderWidth, expectedW, `${phaseLabel} renderWidth`);
  eq(state.gpuFrame.frame.renderHeight, expectedH, `${phaseLabel} renderHeight`);
  if (dpr !== 1) {
    check(
      state.gpuFrame.frame.renderWidth !== Math.floor(REGION.w * dpr * dpr),
      `${phaseLabel} renderWidth is DPR-squared (${state.gpuFrame.frame.renderWidth})`,
    );
  }
  eq(state.dpr, dpr, `${phaseLabel} debugState.dpr`);
  eq(gpuCanvas.width, expectedW, `${phaseLabel} canvas.width`);
  eq(gpuCanvas.height, expectedH, `${phaseLabel} canvas.height`);

  // Lifecycle invariant: nothing may resize the canvas after its present.
  eq(timeline[timeline.length - 1], "submit", `${phaseLabel} last event is a submit`);
  timeline.forEach((event, index) => {
    if (event.startsWith("resize-")) {
      check(
        timeline.slice(index + 1).includes("submit"),
        `${phaseLabel}: "${event}" has no later presentation submit`,
      );
    }
  });
}

async function settle(device) {
  // Wait until all submitted work completed, then give the compositor two
  // frames so the presented content is readable via drawImage.
  await device.queue.onSubmittedWorkDone();
  await nextFrame();
  await nextFrame();
}

async function runFixedDprScenario(dpr) {
  const label = `dpr ${dpr}`;
  const { stage, button } = makeStage();
  const timeline = [];
  const layer = await UkiboriDom.create({
    backend: "webgpu",
    dpr,
    observe: false,
    schedule,
    overlay: { stage },
  });
  try {
    const device = layer.gpuDevice;
    check(device != null, `${label}: internal gpuDevice missing`);
    wrapQueueSubmit(device, timeline);
    // TEST-ONLY seam: production frames become stage-readable (COPY_SRC).
    wrapPipelineDebugReadback(layer);

    const canvases = stage.querySelectorAll("canvas[data-ukibori-overlay]");
    eq(canvases.length, 2, `${label}: overlay canvas count`);
    const gpuCanvas = gpuCanvasOf(layer);
    instrumentBackingStore(gpuCanvas, timeline);

    layer.register(button, BUTTON_OPTIONS);
    flush();
    // SAME TASK as the present: capture the production frame's texture into
    // a staging copy BEFORE any await can recycle the D3D swapchain backing.
    const expectedW = Math.floor(REGION.w * dpr);
    const expectedH = Math.floor(REGION.h * dpr);
    const initialHandle = submitPresentedCopy(device, gpuCanvas.getContext("webgpu"), expectedW, expectedH);
    await settle(device);
    const initialRows = await stagingReadback(initialHandle);

    assertFrameHealthy(layer, gpuCanvas, timeline, dpr, `${label} initial frame`);
    const st = layer.debugState();
    note(
      `${label} diag: gpuErrors=[${layer.debugGpuDiagnostics().join(" | ")}] ` +
        `executed=[${st.gpuFrame.frame.invalidation.executed}] ` +
        `upload=${st.gpuFrame.frame.upload.bytesUploaded}B ` +
        `height={sdf:${st.gpuFrame.frame.height.maskSdfPasses},compose:${st.gpuFrame.frame.height.composePasses},sub:${st.gpuFrame.frame.height.submissions}} ` +
        `normal.sub=${st.gpuFrame.frame.normal.submissions} shadow.sub=${st.gpuFrame.frame.shadow.submissions} ` +
        `lighting.sub=${st.gpuFrame.frame.lighting.submissions} present.sub=${st.gpuFrame.frame.presentation.workSubmitted} ` +
        `drawScan=${JSON.stringify(scanCanvas(gpuCanvas))}`,
    );
    const resizesAfterInitial = timeline.filter((e) => e.startsWith("resize-")).length;
    const submitsAfterInitial = timeline.filter((e) => e === "submit").length;

    // STAGING ground truth: opaque surface pixels on a transparent base plane.
    const [surface0, base0] = [
      stagingPixel(initialRows, expectedW, surfaceCenterPoint(dpr)),
      stagingPixel(initialRows, expectedW, basePlanePoint(dpr)),
    ];
    check(
      surface0[3] === 255,
      `${label} initial frame surface alpha: rgba(${surface0}) at ${surfaceCenterPoint(dpr)}`,
    );
    eq(base0[3], 0, `${label} initial frame base-plane alpha`);

    // RETAINED re-render (byte-identical scene): NO new submissions, NO
    // backing-store writes 窶・the presented frame must survive untouched.
    layer.setShadow({});
    flush();
    layer.invalidate();
    flush();

    eq(
      timeline.filter((e) => e === "submit").length,
      submitsAfterInitial,
      `${label} retained re-render added submissions`,
    );
    eq(
      timeline.filter((e) => e.startsWith("resize-")).length,
      resizesAfterInitial,
      `${label} retained re-render wrote the backing store`,
    );

    const frame = layer.debugState().gpuFrame.frame;
    check(frame.invalidation.retained === true, `${label} last pipeline frame was not retained`);

    // After the retained boundary the pipeline must still present healthy
    // frames: force one REAL change (different shadow options -> full chain
    // incl. presentation) and stage-read it again.
    layer.setShadow({ bias: 0.4 });
    flush();
    const afterRetainedHandle = submitPresentedCopy(device, gpuCanvas.getContext("webgpu"), expectedW, expectedH);
    await settle(device);
    const afterRetainedRows = await stagingReadback(afterRetainedHandle);
    const surface1 = stagingPixel(afterRetainedRows, expectedW, surfaceCenterPoint(dpr));
    const base1 = stagingPixel(afterRetainedRows, expectedW, basePlanePoint(dpr));
    check(
      surface1[3] === 255,
      `${label} post-retained frame surface alpha: rgba(${surface1})`,
    );
    eq(base1[3], 0, `${label} post-retained frame base-plane alpha`);
    note(`${label} post-retained drawScan=${JSON.stringify(scanCanvas(gpuCanvas))}`);
  } finally {
    layer.dispose();
    stage.remove();
  }
}

async function runDprChangeScenario() {
  const label = "dpr change";
  const { stage, button } = makeStage();
  const timeline = [];
  const layer = await UkiboriDom.create({
    backend: "webgpu",
    dpr: 1,
    observe: false,
    schedule,
    overlay: { stage },
  });
  try {
    wrapQueueSubmit(layer.gpuDevice, timeline);
    wrapPipelineDebugReadback(layer);
    const gpuCanvas = gpuCanvasOf(layer);
    instrumentBackingStore(gpuCanvas, timeline);

    layer.register(button, BUTTON_OPTIONS);
    flush();
    assertFrameHealthy(layer, gpuCanvas, timeline, 1, `${label} at dpr 1`);
    const eventsAtDpr1 = timeline.length;

    // 1 -> 2: exactly one guarded resize pair BEFORE the next present.
    layer.setDpr(2);
    flush();
    const handle2 = submitPresentedCopy(layer.gpuDevice, gpuCanvas.getContext("webgpu"), Math.floor(REGION.w * 2), Math.floor(REGION.h * 2));
    await settle(layer.gpuDevice);
    const rows2 = await stagingReadback(handle2);
    const added = timeline.slice(eventsAtDpr1);
    eq(added.filter((e) => e.startsWith("resize-")).length, 2, `${label} 1->2 resize pair count`);
    check(added.includes("resize-width 288->576"), `${label} 1->2 width write: [${added}]`);
    check(added.includes("resize-height 172->344"), `${label} 1->2 height write`);
    eq(timeline[timeline.length - 1], "submit", `${label} 1->2 last event is a submit`);
    assertFrameHealthy(layer, gpuCanvas, timeline, 2, `${label} at dpr 2`);
    const surface2 = stagingPixel(rows2, Math.floor(REGION.w * 2), surfaceCenterPoint(2));
    eq(surface2[3], 255, `${label} at dpr 2 surface alpha`);

    // 2 -> 1.5.
    const eventsAtDpr2 = timeline.length;
    layer.setDpr(1.5);
    flush();
    const handle15 = submitPresentedCopy(layer.gpuDevice, gpuCanvas.getContext("webgpu"), Math.floor(REGION.w * 1.5), Math.floor(REGION.h * 1.5));
    await settle(layer.gpuDevice);
    const rows15 = await stagingReadback(handle15);
    const added15 = timeline.slice(eventsAtDpr2);
    eq(added15.filter((e) => e.startsWith("resize-")).length, 2, `${label} 2->1.5 resize pair count`);
    check(added15.includes("resize-width 576->432"), `${label} 2->1.5 width write: [${added15}]`);
    eq(timeline[timeline.length - 1], "submit", `${label} 2->1.5 last event is a submit`);
    assertFrameHealthy(layer, gpuCanvas, timeline, 1.5, `${label} at dpr 1.5`);
    const surface15 = stagingPixel(rows15, Math.floor(REGION.w * 1.5), surfaceCenterPoint(1.5));
    eq(surface15[3], 255, `${label} at dpr 1.5 surface alpha`);
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/** #56 real-WebGPU proof: live inherited CSS color becomes material albedo. */
/**
 * Phase 1 frame-value frames: a layer that only changes frame values (light,
 * exposure, environment) reuses its retained scene geometry and the
 * pipeline's frame-value path. Its presented pixels must equal a FRESH layer
 * that renders the same end state through the ordinary full build. The same
 * holds for an in-place MaskSource edit announced through updateSurface
 * (which must leave the frame-value path).
 */
async function runFrameValueParityScenario(dpr) {
  const label = `frame-value parity dpr ${dpr}`;
  const lightA = { direction: { x: -0.4, y: -0.6, z: 0.7 }, intensity: 1.2, angularRadius: 0.02 };
  const lightB = { direction: { x: 0.5, y: 0.2, z: 0.6 }, intensity: 1.6, angularRadius: 0.03, color: { r: 1, g: 0.85, b: 0.7 } };
  const environmentB = { intensity: 0.35, specularIntensity: 0.4 };
  const exposureB = 1.15;
  const mask = { width: 40, height: 11, alpha: new Float32Array(40 * 11).fill(1) };
  const maskOptions = {
    id: "mask", shape: { kind: "mask", mask }, elevation: 1, thickness: 3, bevelWidth: 1,
    profile: { kind: "bevel" }, material: "silicone",
  };
  const w = Math.floor(REGION.w * dpr);
  const h = Math.floor(REGION.h * dpr);

  async function present(layer, mutate) {
    const device = layer.gpuDevice;
    mutate();
    flush();
    const handle = submitPresentedCopy(device, gpuCanvasOf(layer).getContext("webgpu"), w, h);
    await settle(device);
    return stagingReadback(handle);
  }
  async function makeLayer(options) {
    const { stage, button } = makeStage();
    const maskEl = document.createElement("span");
    stage.appendChild(maskEl);
    const maskRect = { left: 140, top: 240, width: 80, height: 22, x: 140, y: 240 };
    maskEl.getBoundingClientRect = () => ({ ...maskRect, right: 220, bottom: 262, toJSON: () => maskRect });
    const layer = await UkiboriDom.create({ backend: "webgpu", dpr, observe: false, schedule, overlay: { stage }, ...options });
    wrapPipelineDebugReadback(layer);
    return { layer, stage, button, maskEl };
  }
  function diffCount(a, b) {
    let n = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
    return n;
  }

  // A: retained layer — initial light, then frame values only.
  const a = await makeLayer({ light: lightA });
  let rowsLight;
  let rowsMask;
  try {
    await present(a.layer, () => {
      a.layer.register(a.button, BUTTON_OPTIONS);
      a.layer.register(a.maskEl, maskOptions);
    });
    const generation = a.layer.debugState().geometryGeneration;
    rowsLight = await present(a.layer, () => {
      a.layer.setLight(lightB.direction, lightB.intensity, lightB.angularRadius, lightB.color);
      a.layer.setEnvironment(environmentB);
      a.layer.setExposure(exposureB);
    });
    const state = a.layer.debugState();
    eq(state.gpuFrame.frame.sceneSource, "frame-values", `${label}: light-only sceneSource`);
    eq(state.geometryGeneration, generation, `${label}: light-only geometry generation`);
    eq(state.lastRenderPhases.sceneReused, true, `${label}: light-only scene reuse`);
    // In-place mask edit announced through updateSurface (same object).
    rowsMask = await present(a.layer, () => {
      for (let i = 0; i < 40 * 5; i++) mask.alpha[i] = 0;
      a.layer.updateSurface("mask", { shape: { kind: "mask", mask } });
    });
    const after = a.layer.debugState();
    check(after.gpuFrame.frame.sceneSource !== "frame-values", `${label}: in-place mask edit stayed on the frame-value path`);
    eq(after.geometryGeneration, generation + 1, `${label}: in-place mask edit generation`);
  } finally {
    a.layer.dispose();
    a.stage.remove();
  }

  // B: fresh layers rendering the end states through the full build.
  const fresh = async (alpha) => {
    const freshMask = { width: 40, height: 11, alpha };
    const b = await makeLayer({ light: lightB, environment: environmentB, exposure: exposureB });
    try {
      return await present(b.layer, () => {
        b.layer.register(b.button, BUTTON_OPTIONS);
        b.layer.register(b.maskEl, { ...maskOptions, shape: { kind: "mask", mask: freshMask } });
      });
    } finally {
      b.layer.dispose();
      b.stage.remove();
    }
  };
  const refLight = await fresh(new Float32Array(40 * 11).fill(1));
  const refMask = await fresh(mask.alpha.slice());
  check(stagingMaxAlpha(refLight) === 255, `${label}: reference frame is blank`);
  eq(diffCount(rowsLight, refLight), 0, `${label}: light-only frame differs from a fresh build (bytes)`);
  eq(diffCount(rowsMask, refMask), 0, `${label}: in-place mask frame differs from a fresh build (bytes)`);
  check(diffCount(refLight, refMask) > 0, `${label}: the mask edit did not change the image`);
  note(`${label}: light-only (frame-values) and in-place mask frames byte-identical to fresh builds (${w}x${h})`);
}

async function runGlyphColorScenario() {
  const label = "glyph css color";
  const { stage, glyph } = makeGlyphStage();
  const layer = await UkiboriDom.create({
    backend: "webgpu",
    dpr: 1,
    observe: false,
    schedule,
    overlay: { stage },
  });
  try {
    const device = layer.gpuDevice;
    wrapPipelineDebugReadback(layer);
    const gpuCanvas = gpuCanvasOf(layer);
    const mask = { width: 40, height: 11, alpha: new Float32Array(40 * 11).fill(1) };
    layer.register(glyph, {
      id: "glyph-color",
      shape: { kind: "mask", mask },
      elevation: 2,
      thickness: 2,
      bevelWidth: 1,
      profile: { kind: "bevel" },
      material: "metal",
      castsShadow: false,
      receivesShadow: false,
      delegateTextInk: true,
    });
    flush();
    const context = gpuCanvas.getContext("webgpu");
    const redHandle = submitPresentedCopy(device, context, REGION.w, REGION.h);
    await settle(device);
    const redRows = await stagingReadback(redHandle);
    const red = stagingPixel(redRows, REGION.w, surfaceCenterPoint(1));
    check(red[0] > red[2] + 20, `${label}: red CSS did not produce red albedo rgba(${red})`);
    eq(glyph.getAttribute("data-ukibori-physical-ink"), "", `${label}: opaque red delegation`);
    eq(getComputedStyle(glyph).color, "rgb(255, 0, 0)", `${label}: suppression preserves computed color`);
    check(
      getComputedStyle(glyph).webkitTextFillColor === "rgba(0, 0, 0, 0)",
      `${label}: DOM glyph fill is not transparent while delegated`,
    );

    // Inherited CSS-variable/theme-style update. Explicit invalidate is the
    // observe:false test equivalent of the production document observer.
    stage.style.setProperty("--glyph-color", "rgb(0, 0, 255)");
    layer.invalidate("glyph-color");
    flush();
    const blueHandle = submitPresentedCopy(device, context, REGION.w, REGION.h);
    await settle(device);
    const blueRows = await stagingReadback(blueHandle);
    const blue = stagingPixel(blueRows, REGION.w, surfaceCenterPoint(1));
    check(blue[2] > blue[0] + 20, `${label}: blue update did not produce blue albedo rgba(${blue})`);

    stage.style.setProperty("--glyph-color", "rgba(0, 0, 255, 0.5)");
    layer.invalidate("glyph-color");
    flush();
    eq(glyph.getAttribute("data-ukibori-physical-ink"), null, `${label}: alpha fallback`);
    const alphaHandle = submitPresentedCopy(device, context, REGION.w, REGION.h);
    await settle(device);
    const alphaRows = await stagingReadback(alphaHandle);
    const alphaPhysical = stagingPixel(alphaRows, REGION.w, surfaceCenterPoint(1));
    eq(alphaPhysical[3], 0, `${label}: alpha fallback left a physical glyph`);
    eq(getComputedStyle(glyph).color, "rgba(0, 0, 255, 0.5)", `${label}: native alpha color visible`);

    stage.style.setProperty("--glyph-color", "rgb(17, 17, 17)");
    layer.invalidate("glyph-color");
    flush();
    const blackHandle = submitPresentedCopy(device, context, REGION.w, REGION.h);
    await settle(device);
    const blackRows = await stagingReadback(blackHandle);
    const black = stagingPixel(blackRows, REGION.w, surfaceCenterPoint(1));
    eq(black[3], 255, `${label}: #111 recovery physical alpha`);
    check(
      Math.max(black[0], black[1], black[2]) - Math.min(black[0], black[1], black[2]) <= 2,
      `${label}: #111 physical pigment is not neutral rgba(${black})`,
    );
    check(black[0] > 0 && black[0] < red[0], `${label}: #111 lost black pigment/specular response rgba(${black})`);
    eq(glyph.getAttribute("data-ukibori-physical-ink"), "", `${label}: opaque recovery delegation`);
    eq(getComputedStyle(glyph).color, "rgb(17, 17, 17)", `${label}: #111 computed color preserved`);
    note(
      `${label}: red=rgba(${red}) blue=rgba(${blue}) alphaPhysical=rgba(${alphaPhysical}) ` +
        `black=rgba(${black}) recovery=true`,
    );
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/**
 * CPU control through the SAME UkiboriDom pipeline: if the CPU canvas is
 * opaque at the surface center, DOM geometry/measurement are correct and any
 * GPU-side transparency is a GPU-path defect (not a scene defect).
 */
async function runCpuControlScenario() {
  const { stage, button } = makeStage();
  const layer = await UkiboriDom.create({
    backend: "cpu",
    observe: false,
    schedule,
    overlay: { stage },
  });
  try {
    layer.register(button, BUTTON_OPTIONS);
    flush();
    const canvases = stage.querySelectorAll("canvas[data-ukibori-overlay]");
    const cpuCanvas = canvases[0];
    const ctx = cpuCanvas.getContext("2d");
    const state = layer.debugState();
    const px = ctx.getImageData(144, 86, 1, 1).data;
    note(
      `cpu control: backend=${state.backend} size=${cpuCanvas.width}x${cpuCanvas.height} ` +
        `center=rgba(${Array.from(px)})`,
    );
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/** Real Canvas2D SVG-path fixture: coverage, DPR/cache invalidation and gear shadow. */
function runSvgGearScenario() {
  const stage = document.createElement("div");
  document.body.appendChild(stage);
  const gear = document.createElement("div");
  const receiver = document.createElement("div");
  stage.append(gear, receiver);
  const gearRect = { left: 80, top: 40, width: 96, height: 96 };
  // Keep the receiver larger than the caster so the translated shadow has
  // room for several tooth/valley samples without clipping.
  const receiverRect = { left: 0, top: 0, width: 320, height: 240 };
  const asRect = (r) => ({ ...r, x: r.left, y: r.top, right: r.left + r.width, bottom: r.top + r.height, toJSON: () => r });
  gear.getBoundingClientRect = () => asRect(gearRect);
  receiver.getBoundingClientRect = () => asRect(receiverRect);
  const layer = new UkiboriDom({ backend: "cpu", dpr: 1, observe: false, schedule, overlay: { stage } });
  const gearOptions = {
    id: "svg-gear", shape: GEAR_SHAPE, elevation: 8, thickness: 3, bevelWidth: 2,
    material: "silicone", castsShadow: true, receivesShadow: false,
  };
  layer.register(gear, gearOptions);
  layer.register(receiver, {
    id: "flat-receiver", shape: { kind: "roundedRect", radius: 0 }, elevation: 0,
    thickness: 0, profile: { kind: "flat" }, material: "matte", castsShadow: false, receivesShadow: true,
  });
  flush();
  try {
    const alphaByDpr = [];
    for (const dpr of [1, 2, 3]) {
      if (dpr !== 1) {
        layer.setDpr(dpr);
        flush();
      }
      const state = layer.debugState();
      const scene = buildScene({ registry: layer.registry, region: state.region, dpr,
        light: { direction: { x: 0, y: -1, z: 1 }, intensity: 1 } });
      const shape = scene.surfaces.find((s) => s.id === "svg-gear").shape;
      check(shape.kind === "mask", `gear dpr ${dpr} did not become a mask`);
      const mask = shape.mask;
      eq(mask.width, gearRect.width * dpr, `gear dpr ${dpr} mask width`);
      eq(mask.height, gearRect.height * dpr, `gear dpr ${dpr} mask height`);
      check(maskAlphaAt(mask, 48 * dpr, 48 * dpr) < 0.1, `gear dpr ${dpr} center hole is filled`);
      // Sample well inside a tooth tip (r=40), and just outside the root at
      // the inter-tooth valley (r=40 at half a tooth pitch). These paired
      // samples distinguish the gear from both a circle and a rectangle.
      check(maskAlphaAt(mask, 48 * dpr + 40 * dpr, 48 * dpr) > 0.5, `gear dpr ${dpr} tooth missing`);
      const valley = Math.round(48 * dpr + Math.cos(Math.PI / 16) * 40 * dpr);
      const valleyY = Math.round(48 * dpr + Math.sin(Math.PI / 16) * 40 * dpr);
      check(maskAlphaAt(mask, valley, valleyY) < 0.5, `gear dpr ${dpr} valley lost tooth boundary`);
      const same = buildScene({ registry: layer.registry, region: state.region, dpr,
        light: { direction: { x: 0, y: -1, z: 1 }, intensity: 1 } });
      const sameShape = same.surfaces.find((s) => s.id === "svg-gear").shape;
      check(sameShape.kind === "mask" && sameShape.mask === mask, `gear dpr ${dpr} mask identity changed on rebuild`);
      if (sameShape.kind === "mask") {
        check(sameShape.mask.alpha.length === mask.alpha.length && sameShape.mask.alpha.every((v, i) => v === mask.alpha[i]),
          `gear dpr ${dpr} alpha changed on identical rebuild`);
      }
      alphaByDpr.push({ dpr, alpha: new Float32Array(mask.alpha) });
    }

    // Project known fixture points onto the receiver along the direction
    // opposite the light's XY ray. This checks the actual caster mask through
    // composeSdfHeightField -> binary SDF -> height, rather than only checking
    // Canvas2D alpha. The radii are in the fixture's 100-unit viewBox and the
    // same isotropic fit used by rasterizeSvgPath maps them into mask pixels.
    const shadowLight = { x: -1, y: 0, z: 1.6 };
    const shadowState = layer.debugState();
    const shadowScene = buildScene({ registry: layer.registry, region: shadowState.region, dpr: 1,
      light: { direction: shadowLight, intensity: 1 } });
    const shadowHeight = composeSdfHeightField(shadowScene).height;
    const caster = shadowScene.surfaces.find((s) => s.id === "svg-gear");
    const shadowReceiver = shadowScene.surfaces.find((s) => s.id === "flat-receiver");
    check(caster?.shape.kind === "mask" && shadowReceiver !== undefined,
      "gear shadow fixture surfaces missing");
    if (caster?.shape.kind === "mask" && shadowReceiver !== undefined) {
      const fit = Math.min(caster.shape.mask.width / 100, caster.shape.mask.height / 100);
      const cx = caster.position.x + caster.size.x / 2;
      const cy = caster.position.y + caster.size.y / 2;
      const sourceSample = (svgX, svgY) => [
        Math.round(cx + (svgX - 50) * fit),
        Math.round(cy + (svgY - 50) * fit),
      ];
      const receiverSample = (source) => {
        const [sourceX, sourceY] = source;
        // Aim one scene unit below the top so the ray crosses the tooth
        // interior instead of merely touching the bias-shifted top tangent.
        const projectionHeight = caster.elevation + caster.thickness - 1;
        return [
          Math.round(sourceX - shadowLight.x / shadowLight.z * projectionHeight),
          Math.round(sourceY - shadowLight.y / shadowLight.z * projectionHeight),
        ];
      };
      const sampleRadius = 42;
      const pairs = [0, 1, 15].map((toothIndex) => {
        const toothAngle = toothIndex * Math.PI / 8;
        // Same-radius tooth/valley sampling intentionally rejects circle
        // degeneration: r=42 is inside the r=46 tooth but outside the r=38
        // valley solely because the sample angle changes.
        const toothSource = sourceSample(50 + sampleRadius * Math.cos(toothAngle),
          50 + sampleRadius * Math.sin(toothAngle));
        const valleySource = sourceSample(50 + sampleRadius * Math.cos(toothAngle + Math.PI / 16),
          50 + sampleRadius * Math.sin(toothAngle + Math.PI / 16));
        return {
          toothSource,
          valleySource,
          toothReceiver: receiverSample(toothSource),
          valleyReceiver: receiverSample(valleySource),
        };
      });
      const visibility = lightScene(shadowScene, {
        shadow: { stepSize: 0.25, bias: 0.1 },
      }).visibility;
      for (const [index, pair] of pairs.entries()) {
        const toothHeight = shadowHeight.get(pair.toothSource[0], pair.toothSource[1], 0);
        const valleyHeight = shadowHeight.get(pair.valleySource[0], pair.valleySource[1], 0);
        check(toothHeight > caster.elevation,
          `gear pair ${index} tooth did not survive SDF height composition`);
        check(valleyHeight === 0,
          `gear pair ${index} valley unexpectedly has physical height`);
        const toothVisibility = visibility.get(pair.toothReceiver[0], pair.toothReceiver[1], 0);
        const valleyVisibility = visibility.get(pair.valleyReceiver[0], pair.valleyReceiver[1], 0);
        check(valleyVisibility - toothVisibility > 0.25,
          `gear pair ${index} shadow tooth/valley visibility collapsed (${toothVisibility}/${valleyVisibility})`);
      }
      note(`svg gear projected pairs: ${pairs.map((pair) => `${pair.toothReceiver[0]}/${pair.valleyReceiver[0]}`).join(",")}`);
    }

    const before = layer.debugState().svgRasterizationCount;
    layer.setLight({ x: 0.2, y: -1, z: 1 }, 1);
    flush();
    eq(layer.debugState().svgRasterizationCount, before, "gear light-only rerasterization");
    const lightRetained = buildScene({ registry: layer.registry, region: layer.debugState().region, dpr: 1,
      light: { direction: { x: 0.2, y: -1, z: 1 }, intensity: 1 } });
    const lightMask = lightRetained.surfaces.find((s) => s.id === "svg-gear")?.shape;
    check(lightMask?.kind === "mask" && caster?.shape.kind === "mask" && lightMask.mask === caster.shape.mask,
      "gear light-only update changed MaskSource identity");
    layer.updateSurface("svg-gear", { material: "metal" });
    flush();
    eq(layer.debugState().svgRasterizationCount, before, "gear material-only rerasterization");
    const pathBefore = layer.debugState().svgRasterizationCount;
    layer.updateSurface("svg-gear", { shape: { ...GEAR_SHAPE, d: GEAR_SHAPE.d + "M1 1Z" } });
    flush();
    eq(layer.debugState().svgRasterizationCount, pathBefore + 1, "gear path invalidation");
    layer.updateSurface("svg-gear", { shape: { ...GEAR_SHAPE, viewBox: [0, 0, 120, 120] } });
    flush();
    eq(layer.debugState().svgRasterizationCount, pathBefore + 2, "gear viewBox invalidation");
    layer.updateSurface("svg-gear", { shape: { ...GEAR_SHAPE, fillRule: "nonzero" } });
    flush();
    eq(layer.debugState().svgRasterizationCount, pathBefore + 3, "gear fillRule invalidation");
    const resizeBefore = layer.debugState().svgRasterizationCount;
    gearRect.width = 120;
    gearRect.height = 120;
    layer.invalidate("svg-gear");
    flush();
    eq(layer.debugState().svgRasterizationCount, resizeBefore + 1, "gear CSS resize invalidation");
    layer.invalidate("svg-gear");
    flush();
    eq(layer.debugState().svgRasterizationCount, resizeBefore + 1, "gear unchanged resize frame retained");

    // The receiver's visibility contains tooth-scale variation that vanishes
    // when the caster is removed, proving the shadow boundary is path-derived.
    const current = buildScene({ registry: layer.registry, region: layer.debugState().region, dpr: 1,
      light: { direction: { x: 0, y: -1, z: 1 }, intensity: 1 } });
    const withGear = lightScene(current).visibility;
    const receiverOnly = lightScene({ ...current, surfaces: current.surfaces.filter((s) => s.id !== "svg-gear") }).visibility;
    let shadowDelta = 0;
    for (let y = 150; y < current.height; y++) {
      for (let x = 0; x < current.width; x++) {
        shadowDelta = Math.max(shadowDelta, (receiverOnly.get(x, y, 0) ?? 0) - (withGear.get(x, y, 0) ?? 0));
      }
    }
    check(shadowDelta > 0, "gear caster produced no receiver shadow boundary");
    note(`svg gear: dpr=1/2/3 coverage + cache count=${layer.debugState().svgRasterizationCount} shadowDelta=${shadowDelta.toFixed(4)}`);
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/** Fractional layout and narrow/diagonal feature contract for SVG paths. */
function runSvgFractionalScenario() {
  const stage = document.createElement("div");
  document.body.appendChild(stage);
  const surface = document.createElement("div");
  stage.appendChild(surface);
  const rect = { left: 48, top: 32, width: 100.5, height: 50.25 };
  surface.getBoundingClientRect = () => ({ ...rect, x: rect.left, y: rect.top,
    right: rect.left + rect.width, bottom: rect.top + rect.height, toJSON: () => rect });
  const layer = new UkiboriDom({ backend: "cpu", dpr: 1, observe: false, schedule, overlay: { stage } });
  // A diagonal 2-CSS-px band exercises antialiasing and a narrow feature.
  const shape = { kind: "svgPath", d: "M1 1L99 49L99 47L1 3Z", viewBox: [0, 0, 100, 50] };
  layer.register(surface, { id: "svg-fractional", shape, elevation: 3, thickness: 1,
    bevelWidth: 1, material: "silicone", castsShadow: true, receivesShadow: false });
  try {
    for (const [dpr, width, height] of [[1, 101, 50], [1.5, 151, 75], [2, 201, 101], [3, 302, 151]]) {
      if (dpr !== 1) layer.setDpr(dpr);
      flush();
      const state = layer.debugState();
      const scene = buildScene({ registry: layer.registry, region: state.region, dpr,
        light: { direction: { x: 0, y: -1, z: 1 }, intensity: 1 } });
      const node = scene.surfaces[0];
      check(node.size.x === width && node.size.y === height, `fractional dpr ${dpr} physical footprint`);
      check(node.shape.kind === "mask" && node.shape.mask.width === width && node.shape.mask.height === height,
        `fractional dpr ${dpr} mask footprint`);
      check(Math.abs(node.size.x / node.size.y - node.shape.mask.width / node.shape.mask.height) < 1e-9,
        `fractional dpr ${dpr} anisotropic mapping`);
      const mask = node.shape.mask;
      check(mask.alpha.some((alpha) => alpha > 0 && alpha < 1), `fractional dpr ${dpr} lost Canvas2D AA coverage`);
      // The path is a two-pixel diagonal band in viewBox space. Derive one
      // interior and one exterior point from its left branch, then inspect
      // the composed height (the existing alpha>=0.5 binary SDF threshold is
      // exercised inside composeSdfHeightField).
      const fit = Math.min(mask.width / 100, mask.height / 50);
      const offsetX = (mask.width - 100 * fit) / 2;
      const offsetY = (mask.height - 50 * fit) / 2;
      const leftBranchY = (1 + 48 * 9 / 98 + 3 + 44 * 9 / 98) / 2;
      const toMaskPixel = (svgX, svgY) => [
        Math.floor(offsetX + svgX * fit),
        Math.floor(offsetY + svgY * fit),
      ];
      const [insideX, insideY] = toMaskPixel(10, leftBranchY);
      const [outsideX, outsideY] = toMaskPixel(10, 25);
      check(maskAlphaAt(mask, insideX, insideY) >= 0.5,
        `fractional dpr ${dpr} fixture interior did not cross binary threshold`);
      check(maskAlphaAt(mask, outsideX, outsideY) < 0.5,
        `fractional dpr ${dpr} fixture exterior unexpectedly crossed binary threshold`);
      const heightField = composeSdfHeightField(scene).height;
      const scenePixel = (mx, my) => [
        Math.floor(node.position.x + mx),
        Math.floor(node.position.y + my),
      ];
      const [insideSceneX, insideSceneY] = scenePixel(insideX, insideY);
      const [outsideSceneX, outsideSceneY] = scenePixel(outsideX, outsideY);
      check(heightField.get(insideSceneX, insideSceneY, 0) > 3,
        `fractional dpr ${dpr} narrow diagonal disappeared after SDF/height composition`);
      check(heightField.get(outsideSceneX, outsideSceneY, 0) === 0,
        `fractional dpr ${dpr} diagonal exterior acquired physical height`);
      const same = buildScene({ registry: layer.registry, region: state.region, dpr,
        light: { direction: { x: 0.1, y: -1, z: 1 }, intensity: 0.5 } });
      check(same.surfaces[0].shape.mask === mask, `fractional dpr ${dpr} unstable retained mask`);
    }
    const before = layer.debugState().svgRasterizationCount;
    rect.width = 100.6; // still rounds to the same effective footprint
    layer.invalidate("svg-fractional");
    flush();
    check(layer.debugState().svgRasterizationCount === before, "fractional same-footprint rerasterized");
    rect.width = 101.6; // effective device width becomes 102 at DPR 1
    layer.invalidate("svg-fractional");
    flush();
    check(layer.debugState().svgRasterizationCount === before + 1, "fractional changed-footprint did not invalidate");
    note(`svg fractional: DPR 1/1.5/2/3 diagonal AA + SDF/height + effective-footprint retention count=${layer.debugState().svgRasterizationCount}`);
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/** The same authoring fixture through the real WebGPU path. */
async function runGpuSvgGearScenario() {
  const stage = document.createElement("div");
  document.body.appendChild(stage);
  const gear = document.createElement("div");
  stage.appendChild(gear);
  const rect = { left: 80, top: 40, width: 96, height: 96 };
  gear.getBoundingClientRect = () => ({ ...rect, x: rect.left, y: rect.top,
    right: rect.left + rect.width, bottom: rect.top + rect.height, toJSON: () => rect });
  const layer = await UkiboriDom.create({ backend: "webgpu", dpr: 2, observe: false, schedule, overlay: { stage } });
  try {
    const device = layer.gpuDevice;
    check(device != null && layer.debugState().backend === "webgpu", "SVG gear WebGPU path unavailable");
    if (device == null) return;
    wrapPipelineDebugReadback(layer);
    layer.register(gear, { id: "gpu-svg-gear", shape: GEAR_SHAPE, elevation: 8, thickness: 3,
      bevelWidth: 2, material: "silicone", castsShadow: true, receivesShadow: false });
    flush();
    const state = layer.debugState();
    check(state.svgRasterizationCount === 1, "SVG gear WebGPU did not rasterize exactly once");
    const canvas = gpuCanvasOf(layer);
    const handle = submitPresentedCopy(device, canvas.getContext("webgpu"), state.renderSize.width, state.renderSize.height);
    await settle(device);
    const rows = await stagingReadback(handle);
    const dpr = 2;
    const sx = (rect.left - state.region.x) * dpr;
    const sy = (rect.top - state.region.y) * dpr;
    const tooth = stagingPixel(rows, state.renderSize.width, [Math.round(sx + (48 + 40) * dpr), Math.round(sy + 48 * dpr)]);
    const hole = stagingPixel(rows, state.renderSize.width, [Math.round(sx + 48 * dpr), Math.round(sy + 48 * dpr)]);
    check(tooth[3] > 0, "SVG gear WebGPU tooth pixel is transparent");
    check(hole[3] === 0, "SVG gear WebGPU evenodd hole is opaque");
    note(`svg gear WebGPU: dpr=2 toothAlpha=${tooth[3]} holeAlpha=${hole[3]} upload=${state.gpuFrame.frame.upload.bytesUploaded}B`);
  } finally {
    layer.dispose();
    stage.remove();
  }
}

/**
 * TEST-ONLY presented-frame capture (the parity harness pattern, CRITICAL on
 * Windows/D3D): the current texture MUST be captured and the staging copy
 * SUBMITTED SYNCHRONOUSLY IN THE SAME TASK as the presentation submission.
 * After an await, the D3DSharedImage swapchain backing may be recycled
 * ("Destroyed texture ... used in a submit") and a late copy would silently
 * read zeros. Returns a pending handle; resolve it with readStaging().
 */
function submitPresentedCopy(device, context, width, height) {
  const captured = context.getCurrentTexture();
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const staging = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture: captured, mipLevel: 0, origin: { x: 0, y: 0 } },
    { buffer: staging, bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  return { staging, width, height, bytesPerRow };
}

async function stagingReadback(handle) {
  const { staging, width, height, bytesPerRow } = handle;
  try {
    await staging.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(staging.getMappedRange().slice());
    const rows = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      rows.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    }
    return rows;
  } finally {
    staging.destroy();
  }
}

function stagingMaxAlpha(rows) {
  let maxAlpha = 0;
  for (let i = 3; i < rows.length; i += 4) {
    if (rows[i] > maxAlpha) {
      maxAlpha = rows[i];
    }
  }
  return maxAlpha;
}


async function main() {
  const resultEl = document.getElementById("result");
  if (!navigator.gpu) {
    resultEl.textContent =
      `${MARKER_SKIP} navigator.gpu unavailable in this browser`;
    return;
  }
  try {
    // Environment gate: a raw hand-rolled pipeline on a NEVER-RESIZED canvas
    // must present opaque pixels readable via drawImage. If this fails, the
    // browser/adapter environment itself is broken (not the app code).
    const sanity = await runRawWebgpuReadbackSanity();
    check(sanity.maxAlpha === 255, `raw webgpu readback sanity: ${JSON.stringify(sanity)}`);

    await runCpuControlScenario();
    runSvgGearScenario();
    runSvgFractionalScenario();
    await runGpuSvgGearScenario();
    await runFixedDprScenario(1);
    await runFixedDprScenario(1.5);
    await runFixedDprScenario(2);
    await runDprChangeScenario();
    await runFrameValueParityScenario(1);
    await runFrameValueParityScenario(2);
    await runGlyphColorScenario();
    const notesText =
      notes.map((n) => `  # ${n}`).join("\n") +
      (gpuErrors.length > 0
        ? "\n" + gpuErrors.map((e) => `  ! ${e}`).join("\n")
        : "");
    if (failures.length === 0) {
      resultEl.textContent =
        `${MARKER_PASS} dom+gpu lifecycle verified at dpr 1/1.5/2 incl. retained survival\n${notesText}`;
    } else {
      resultEl.textContent =
        `${MARKER_FAIL} ${failures.length} failure(s):\n` +
        failures.map((f) => `  - ${f}`).join("\n") +
        `\n${notesText}`;
    }
  } catch (error) {
    resultEl.textContent =
      `${MARKER_FAIL} harness threw: ${error && error.stack ? error.stack : String(error)}\n` +
      failures.map((f) => `  - ${f}`).join("\n") +
      "\n" +
      notes.map((n) => `  # ${n}`).join("\n");
  }
}

/**
 * Raw-WebGPU control: present one fullscreen OPAQUE triangle through a
 * hand-rolled pipeline (no ukibori code) and scan the canvas. Proves (or
 * refutes) that drawImage readback of a presented WebGPU canvas works in
 * this browser/environment at all.
 */
async function runRawWebgpuReadbackSanity() {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    return { maxAlpha: -1, note: "no adapter" };
  }
  const device = await adapter.requestDevice();
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const context = canvas.getContext("webgpu");
  context.configure({
    device,
    format: navigator.gpu.getPreferredCanvasFormat(),
    alphaMode: "premultiplied",
  });
  const module = device.createShaderModule({
    code: `
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
        var pos = array<vec2<f32>, 3>(
          vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
        return vec4<f32>(pos[i], 0.0, 1.0);
      }
      @fragment fn fs() -> @location(0) vec4<f32> {
        return vec4<f32>(0.0, 0.5, 1.0, 1.0);
      }
    `,
  });
  const pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module, entryPoint: "vs" },
    fragment: { module, entryPoint: "fs", targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }] },
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: "clear",
        storeOp: "store",
      },
    ],
  });
  pass.setPipeline(pipeline);
  pass.draw(3);
  pass.end();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await nextFrame();
  await nextFrame();
  const scan = scanCanvas(canvas);
  device.destroy();
  canvas.remove();
  return scan;
}

// Auto-run the full harness ONLY on the dom-gpu page; probe.html imports
// this module for the exported runProbe() control alone.
if (
  typeof location !== "undefined" &&
  location.pathname.endsWith("dom-gpu.html")
) {
  void main();
}

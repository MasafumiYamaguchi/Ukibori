import { createOracle } from './oracle.mjs';
import { FIELD_POLICY } from './parity-policy.mjs';

// Large-mask SDF parity: the GPU mask-SDF stage (seed rows, seed columns,
// bounded refine) against the CPU `computeMaskSdf`, read straight from the
// HeightPass mask workspace. Masks this size never finished under the old
// exhaustive per-cell scan, so this also guards the bounded search.
// Tolerances come from the parity policy (docs/reports/PARITY_POLICY.md:
// FIELD_POLICY.maskSdf / .height); measured maxima are reported.
// All readbacks are TEST ONLY.

const WIDTH = 512;
const HEIGHT = 256;
const SDF_TOLERANCE = FIELD_POLICY.maskSdf.abs;
// The GPU keeps its historical far-positive value for a mask with no
// contour; the CPU writes a smaller far-positive value (both mean "no
// coverage anywhere"), so that mask is checked for sign and the GPU value.
const GPU_NO_CONTOUR = Math.fround(Math.fround(Math.sqrt(3.4028234663852886e38)) * 0.5);

/**
 * Glyph-like anti-aliased coverage: several separate blobs, two of them with
 * holes (a ring and a rectangular frame), a slanted stroke, a thin stroke
 * and small dots. Coverage is clamp(0.5 - d) of a pixel-unit signed
 * distance, so the interior is exactly 1, the exterior exactly 0 and the
 * outline carries partial coverage.
 */
function glyphAlpha() {
  const alpha = new Float32Array(WIDTH * HEIGHT);
  const circle = (x, y, cx, cy, r) => Math.hypot(x - cx, y - cy) - r;
  const box = (x, y, cx, cy, hx, hy) => {
    const qx = Math.abs(x - cx) - hx, qy = Math.abs(y - cy) - hy;
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
  };
  const capsule = (x, y, ax, ay, bx, by, r) => {
    const pax = x - ax, pay = y - ay, abx = bx - ax, aby = by - ay;
    const t = Math.min(1, Math.max(0, (pax * abx + pay * aby) / (abx * abx + aby * aby)));
    return Math.hypot(pax - abx * t, pay - aby * t) - r;
  };
  for (let row = 0; row < HEIGHT; row++) {
    for (let col = 0; col < WIDTH; col++) {
      const x = col + 0.5, y = row + 0.5;
      const d = Math.min(
        Math.abs(circle(x, y, 96, 128, 58)) - 15, // ring with a hole
        Math.abs(box(x, y, 300, 128, 64, 92)) - 11, // frame with a hole
        capsule(x, y, 178, 36, 222, 224, 9), // slanted stroke
        capsule(x, y, 392, 128, 492, 136, 3.5), // thin stroke
        circle(x, y, 452, 56, 18), // dot
        circle(x, y, 470, 206, 5.2), // small dot
        box(x, y, 300, 128, 14, 14), // block inside the frame's hole
      );
      alpha[row * WIDTH + col] = Math.min(1, Math.max(0, 0.5 - d));
    }
  }
  return alpha;
}

export async function runLargeMaskSdfParity(api, device) {
  const check = (ok, message) => { if (!ok) throw new Error(`large-mask SDF: ${message}`); };
  const oracle = createOracle(api);
  const glyph = glyphAlpha();
  const masks = [
    { label: 'glyph-f32', mask: { width: WIDTH, height: HEIGHT, alpha: glyph } },
    { label: 'glyph-u8', mask: { width: WIDTH, height: HEIGHT, alpha: Uint8Array.from(glyph, (a) => Math.round(a * 255)) } },
    { label: 'no-ink', mask: { width: WIDTH, height: HEIGHT, alpha: new Float32Array(WIDTH * HEIGHT) } },
    { label: 'full-ink', mask: { width: WIDTH, height: HEIGHT, alpha: new Uint8Array(WIDTH * HEIGHT).fill(255) } },
    { label: 'small-4x4', mask: { width: 4, height: 4, alpha: new Uint8Array([0,255,255,0,255,0,255,255,255,255,0,255,0,255,255,0]) } },
  ];
  const surfaces = masks.map(({ label, mask }, i) => ({
    id: label, position: { x: 4 + (i % 3) * 30, y: 4 + Math.floor(i / 3) * 30 },
    size: { x: 24, y: 24 * mask.height / mask.width }, elevation: 2 + i, thickness: 1,
    shape: { kind: 'mask', mask }, profile: { kind: 'smooth' }, material: 'resin',
    castsShadow: false, receivesShadow: false,
  }));
  const scene = api.createScene({ width: 96, height: 64, surfaces,
    materials: { resin: { baseColor: { r: 0.3, g: 0.35, b: 0.4 }, roughness: 0.4, metallic: 0 } } });
  const dpr = 1;
  const encoded = api.encodeScene(scene, dpr);
  const uploader = new api.SceneUploader(device);
  const pass = new api.HeightPass(device);
  device.pushErrorScope('validation');
  let scopeOpen = true;
  let maxHeightError = 0;
  try {
    uploader.upload(encoded);
    const started = performance.now();
    const stats = pass.dispatch(encoded, uploader.getBindings());
    await device.queue.onSubmittedWorkDone();
    const gpuMs = performance.now() - started;
    check(stats.maskSdfPasses === 1, `maskSdfPasses ${stats.maskSdfPasses}`);
    // Test-only peek at the private workspace allocation (no public seam).
    const workspace = pass.allocations.get('maskWorkspace');
    check(workspace !== undefined, 'missing maskWorkspace allocation');
    const totalCells = pass.getSnapshot().lastDispatch.totalMaskCells;
    const staging = device.createBuffer({ size: totalCells * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    let gpu;
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(workspace, 0, staging, 0, totalCells * 4);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      gpu = new Float32Array(staging.getMappedRange().slice(0));
      staging.unmap();
    } finally { staging.destroy(); }

    // Masks are packed in first-appearance order of the (possibly
    // reordered) scene surfaces; padded grids sit back-to-back.
    const order = [];
    for (const surface of scene.surfaces) {
      if (surface.shape.kind === 'mask' && !order.includes(surface.shape.mask)) order.push(surface.shape.mask);
    }
    check(order.length === masks.length, `mask count ${order.length}`);
    let offset = 0;
    const perMask = {};
    for (const mask of order) {
      const label = masks.find((m) => m.mask === mask).label;
      const cpu = api.computeMaskSdf(mask).sdf;
      const cells = (mask.width + 2) * (mask.height + 2);
      check(cpu.length === cells, `${label} CPU extent`);
      let maxError = 0;
      for (let i = 0; i < cells; i++) {
        const g = gpu[offset + i];
        if (label === 'no-ink') {
          check(g === GPU_NO_CONTOUR, `${label}[${i}] GPU ${g} != far sentinel ${GPU_NO_CONTOUR}`);
          check(cpu[i] > 0, `${label}[${i}] CPU ${cpu[i]} not far-positive`);
          continue;
        }
        const error = Math.abs(g - cpu[i]);
        check(Number.isFinite(g) && error <= SDF_TOLERANCE,
          `${label}[${i}] (r ${Math.floor(i / (mask.width + 2))}, c ${i % (mask.width + 2)}): GPU ${g} vs CPU ${cpu[i]}`);
        if (error > maxError) maxError = error;
      }
      perMask[label] = { cells, maxError };
      offset += cells;
    }
    check(offset === totalCells, `workspace cells ${totalCells} != ${offset}`);

    // End to end: the composed height of the mask surfaces stays on the CPU oracle.
    const heightOut = pass.getOutputs().height;
    const heightStaging = device.createBuffer({ size: heightOut.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(heightOut.buffer, 0, heightStaging, 0, heightOut.byteLength);
      device.queue.submit([encoder.finish()]);
      await heightStaging.mapAsync(GPUMapMode.READ);
      const height = new Float32Array(heightStaging.getMappedRange().slice(0));
      heightStaging.unmap();
      const expected = oracle.cpuOracle(scene, dpr).height;
      check(height.length === expected.length, 'height extent');
      for (let i = 0; i < height.length; i++) {
        const error = Math.abs(height[i] - expected[i]);
        check(error <= FIELD_POLICY.height.abs, `height[${i}]: GPU ${height[i]} vs CPU ${expected[i]}`);
        maxHeightError = Math.max(maxHeightError, error);
      }
    } finally { heightStaging.destroy(); }
    scopeOpen = false;
    const error = await device.popErrorScope();
    check(!error, error?.message);
    return {
      masks: perMask, totalCells, firstDispatchMs: Number(gpuMs.toFixed(2)), tolerance: SDF_TOLERANCE,
      maxSdfError: Math.max(...Object.values(perMask).map((m) => m.maxError)),
      maxHeightError, heightTolerance: FIELD_POLICY.height.abs,
    };
  } finally {
    if (scopeOpen) await device.popErrorScope().catch(() => undefined);
    pass.dispose();
    uploader.dispose();
  }
}

import { createOracle } from './oracle.mjs';
import { compareExactValues, compareVisibilityField } from './parity-policy.mjs';

// Sweep shadow parity (phase 3-1): the GPU ShadowPass (height-field sweeps)
// against the CPU `computeVisibility` reference under the visibility parity
// policy (docs/reports/PARITY_POLICY.md: hard exact except budgeted boundary
// flips, soft within 1/64 except budgeted boundary texels). The reference is
// fed the GPU's own height, caster and object-id fields, so the comparison
// isolates the sweep itself (no height tolerance, no razor-edge
// perturbation). Cases cover every light quadrant, the axes and diagonals
// (x-major and y-major sweeps), DPR 0.75 / 1 / 1.5 / 2, hard and soft light,
// a non-receiving surface, a non-casting surface, the floor, a vertical
// light, and finite `maxDistance` windows (the van Herk / Gil-Werman path),
// including one where the window visibly truncates the shadow.
//
// GPU-vs-GPU checks stay EXACT: a band (region) dispatch equals the full
// dispatch (the sweep always recomputes the whole field), a repeated
// dispatch with the retained packed height pairs equals the first, and a
// dispatch after `discardRetained()` (packed pairs rebuilt) equals it too.
// A report-only timing of a demo-sized scene closes the run.

// Logical extent chosen so that no render extent below is a multiple of 8 or
// 16 texels at DPR 0.75 / 1 / 1.5 / 2.
const WIDTH = 154;
const HEIGHT = 106;

function lightDirection(elevationDeg, azimuthDeg) {
  const el = (elevationDeg * Math.PI) / 180;
  const az = (azimuthDeg * Math.PI) / 180;
  return { x: Math.cos(el) * Math.cos(az), y: Math.cos(el) * Math.sin(az), z: Math.sin(el) };
}

const material = { baseColor: { r: 0.8, g: 0.78, b: 0.74 }, roughness: 0.6, metallic: 0 };

function surface(id, x, y, w, h, elevation, thickness, extra = {}) {
  return {
    id, position: { x, y }, size: { x: w, y: h }, elevation, thickness,
    shape: { kind: 'roundedRect', radius: 0 }, profile: { kind: 'flat' }, material: 'm',
    castsShadow: true, receivesShadow: true, ...extra,
  };
}

/**
 * Posts and blocks on the floor and on a raised plinth: tall thin posts
 * (thin casters, long shadows), a receiving plinth, a surface that does not
 * receive shadows, and one that does not cast.
 */
function sweepScene(light, angularRadius) {
  return {
    width: WIDTH,
    height: HEIGHT,
    surfaces: [
      surface('plinth', 64, 32, 80, 64, 6, 0),
      surface('post-tall', 30, 22, 4, 4, 0, 56, { shape: { kind: 'roundedRect', radius: 999 } }),
      surface('post-on-plinth', 112, 58, 3, 3, 6, 30),
      surface('low-block', 8, 80, 24, 16, 0, 4),
      surface('no-receive', 70, 74, 14, 10, 6, 2, { receivesShadow: false }),
      // receives but never casts: its top must not hide the plinth below
      surface('glass', 96, 8, 30, 12, 0, 12, { castsShadow: false }),
    ],
    light: { direction: light, intensity: 1, angularRadius },
    materials: { m: material },
  };
}

const CASES = [
  { id: 'hard-dpr1-az216', dpr: 1, el: 15, az: 216, radius: 0, options: {} },
  { id: 'soft4-dpr1-az216', dpr: 1, el: 15, az: 216, radius: 0.03, options: { samples: 4 } },
  { id: 'soft8-dpr0.75-az230-el10', dpr: 0.75, el: 10, az: 230, radius: 0.03, options: { samples: 8 } },
  { id: 'hard-dpr1.5-az200', dpr: 1.5, el: 20, az: 200, radius: 0, options: {} },
  { id: 'soft16-dpr2-az216', dpr: 2, el: 15, az: 216, radius: 0.03, options: { samples: 16 } },
  { id: 'hard-dpr2-az45', dpr: 2, el: 12, az: 45, radius: 0, options: {} },
  { id: 'soft4-dpr1-az135', dpr: 1, el: 18, az: 135, radius: 0.05, options: { samples: 4 } },
  { id: 'hard-dpr1-az315', dpr: 1, el: 25, az: 315, radius: 0, options: {} },
  { id: 'hard-dpr1-axis-x', dpr: 1, el: 15, az: 180, radius: 0, options: {} },
  { id: 'hard-dpr1.5-axis-y', dpr: 1.5, el: 15, az: 270, radius: 0, options: {} },
  { id: 'soft4-dpr1-axis-x+', dpr: 1, el: 15, az: 0, radius: 0.03, options: { samples: 4 } },
  { id: 'soft8-dpr1.5-near-diagonal', dpr: 1.5, el: 16, az: 44.5, radius: 0.03, options: { samples: 8 } },
  { id: 'hard-dpr1-high-60deg', dpr: 1, el: 60, az: 120, radius: 0, options: {} },
  // finite windows: the van Herk / Gil-Werman split (the tall post's
  // shadow, 56 / tan(10deg) = 318 px, is longer than the reach)
  { id: 'hard-dpr1-window60', dpr: 1, el: 10, az: 200, radius: 0, options: { maxDistance: 60 }, window: true },
  { id: 'soft4-dpr2-window45', dpr: 2, el: 10, az: 250, radius: 0.03, options: { samples: 4, maxDistance: 45 }, window: true },
  { id: 'hard-dpr1.5-window1', dpr: 1.5, el: 8, az: 30, radius: 0, options: { maxDistance: 1 }, window: true },
];

async function readback(device, buffer, byteLength) {
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    label: 'ukibori-test-staging',
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'ukibori-test-readback' });
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    return copy;
  } finally {
    staging.destroy();
  }
}

/** One HeightPass chain for a scene; returns the GPU fields and the ShadowPass input. */
async function runChain(api, device, scene, dpr) {
  const encoded = api.encodeScene(scene, dpr);
  const uploader = new api.SceneUploader(device);
  const heightPass = new api.HeightPass(device);
  uploader.upload(encoded);
  heightPass.dispatch(encoded, uploader.getBindings());
  const snapshot = heightPass.getSnapshot();
  const outputs = heightPass.getOutputs();
  const [height, caster, objectId] = await Promise.all([
    readback(device, outputs.height.buffer, outputs.height.byteLength).then((b) => new Float32Array(b)),
    readback(device, outputs.casterHeight.buffer, outputs.casterHeight.byteLength).then((b) => new Float32Array(b)),
    readback(device, outputs.objectId.buffer, outputs.objectId.byteLength).then((b) => new Uint32Array(b)),
  ]);
  const input = {
    scene: encoded,
    bindings: uploader.getBindings(),
    ...api.shadowHeightBindingsFromHeightPass(snapshot),
  };
  return {
    input, height, caster, objectId,
    rw: snapshot.width, rh: snapshot.height,
    dispose() { heightPass.dispose(); uploader.dispose(); },
  };
}

async function readVisibility(device, shadowPass) {
  const out = shadowPass.getSnapshot().output;
  return new Float32Array(await readback(device, out.buffer, out.byteLength));
}

function compareToReference(label, gpu, cpu, rw, mode) {
  const report = compareVisibilityField(cpu, gpu, rw, { mode });
  if (!report.ok) {
    const first = report.samples[0];
    throw new Error(
      `sweep parity ${label}: ${report.failures} visibility texels outside the parity policy ` +
        `(boundary ${report.boundaryCount}/${report.boundaryAllowed} allowed)` +
        (first ? `, first texel (${first.index % rw}, ${Math.floor(first.index / rw)}): ` +
          `GPU ${first.actual} vs CPU ${first.reference}: ${first.reason}` : ''),
    );
  }
  return report;
}

function compareGpuExact(label, a, b, rw) {
  const result = compareExactValues(a, b);
  if (!result.ok) {
    const g = result.firstIndex;
    throw new Error(
      `sweep parity ${label}: ${result.failures} texels differ (exact GPU-vs-GPU equality required), ` +
        `first texel (${g % rw}, ${Math.floor(g / rw)}): ${a[g]} vs ${b[g]}`,
    );
  }
  return a.length;
}

function countShadowed(visibility) {
  let n = 0;
  for (const v of visibility) if (v < 1) n += 1;
  return n;
}

/**
 * Demo-sized report-only timing: the sundial rough's wordmark block and pegs
 * (heights up to 56) under its low light at 1280x800, DPR 2, maxDistance
 * 420, for 1 (hard) / 4 / 8 / 16 samples. Wall-clock per dispatch including
 * the queue round trip (report only, never a gate; `bench:frame` measures
 * the GPU timestamps of the real demo).
 */
export async function runSweepShadowBenchmark(api, device) {
  const light = { x: -0.6, y: -0.8, z: 0.32 };
  const length = Math.hypot(light.x, light.y, light.z);
  const pegs = [10, 18, 28, 40, 56].map((h, i) =>
    surface(`peg-${i}`, 60 + i * 50, 700, 24, 24, 0, h, { shape: { kind: 'roundedRect', radius: 999 } }));
  const scene = {
    width: 1280,
    height: 800,
    surfaces: [surface('wordmark', 360, 240, 560, 220, 0, 16), surface('cta', 1040, 700, 180, 48, 0, 7), ...pegs],
    light: { direction: { x: light.x / length, y: light.y / length, z: light.z / length }, intensity: 1, angularRadius: 0.03 },
    materials: { m: material },
  };
  const median = (samples) => {
    const sorted = [...samples].sort((a, b) => a - b);
    return Number(sorted[Math.floor(sorted.length / 2)].toFixed(2));
  };
  const rows = [];
  const chain = await runChain(api, device, api.createScene(scene), 2);
  try {
    for (const samples of [1, 4, 8, 16]) {
      const shadowPass = new api.ShadowPass(device);
      try {
        const options = { samples, maxDistance: 420 };
        shadowPass.dispatch({ ...chain.input, options });
        await device.queue.onSubmittedWorkDone();
        const times = [];
        for (let i = 0; i < 7; i++) {
          const started = performance.now();
          shadowPass.dispatch({ ...chain.input, options });
          await device.queue.onSubmittedWorkDone();
          times.push(performance.now() - started);
        }
        const last = shadowPass.getSnapshot().lastDispatch;
        rows.push({
          samples, render: `${chain.rw}x${chain.rh}`, sweeps: last.sweepCount, lines: last.lineCount,
          windowed: last.windowed, wallMs: median(times),
        });
      } finally {
        shadowPass.dispose();
      }
    }
  } finally {
    chain.dispose();
  }
  return rows;
}

export async function runSweepShadowParity(api, device) {
  const check = (ok, message) => { if (!ok) throw new Error(`sweep parity: ${message}`); };
  const oracle = createOracle(api);
  device.pushErrorScope('validation');
  let scopeOpen = true;
  const results = [];
  let texels = 0;
  let exactTexels = 0;
  try {
    for (const c of CASES) {
      const scene = api.createScene(sweepScene(lightDirection(c.el, c.az), c.radius));
      const chain = await runChain(api, device, scene, c.dpr);
      const shadowPass = new api.ShadowPass(device);
      try {
        check(chain.rw % 8 !== 0 && chain.rh % 8 !== 0, `${c.id}: render ${chain.rw}x${chain.rh} is a multiple of 8`);
        shadowPass.dispatch({ ...chain.input, options: c.options });
        const gpu = await readVisibility(device, shadowPass);
        const snap = shadowPass.getSnapshot();
        const cpu = oracle.shadowOracleCPU(
          scene, chain.rw, chain.rh, chain.height, chain.caster, chain.objectId, c.dpr, snap.options,
        );
        check(snap.decimation === 1 && snap.outputWidth === chain.rw, `${c.id}: output is not the render extent`);
        check(snap.lastDispatch.windowed === (c.window === true), `${c.id}: windowed ${snap.lastDispatch.windowed}`);
        const mode = c.radius > 0 && (c.options.samples ?? 4) > 1 ? 'soft' : 'hard';
        const parity = compareToReference(c.id, gpu, cpu, chain.rw, mode);
        texels += parity.total;
        const shadowed = countShadowed(cpu);
        // (a one-step window leaves only contact shadows)
        check(shadowed > (c.id === 'hard-dpr1.5-window1' ? 0 : cpu.length * 0.01), `${c.id}: only ${shadowed} shadowed texels`);
        // the non-receiving surface stays lit (its texels exist in the field)
        const noReceive = scene.surfaces.findIndex((s) => s.id === 'no-receive');
        for (let g = 0; g < gpu.length; g++) {
          if (chain.objectId[g] === noReceive) check(gpu[g] === 1, `${c.id}: non-receiving texel ${g} is ${gpu[g]}`);
        }
        const row = {
          id: c.id, render: `${chain.rw}x${chain.rh}`, shadowed, sweeps: snap.lastDispatch.sweepCount,
          windowed: snap.lastDispatch.windowed,
          maxAbsError: parity.maxAbsError, boundary: parity.boundaryCount, boundaryAllowed: parity.boundaryAllowed,
        };
        if (c.window === true && c.id !== 'hard-dpr1.5-window1') {
          // the window is live: the unbounded sweep shadows strictly more
          const unbounded = oracle.shadowOracleCPU(
            scene, chain.rw, chain.rh, chain.height, chain.caster, chain.objectId, c.dpr,
            { ...snap.options, maxDistance: 1e6 },
          );
          row.unboundedShadowed = countShadowed(unbounded);
          check(row.unboundedShadowed > shadowed, `${c.id}: the window does not truncate any shadow`);
        }
        // GPU-vs-GPU exact: retained packed pairs, rebuilt pairs, band dispatch
        shadowPass.dispatch({ ...chain.input, options: c.options });
        exactTexels += compareGpuExact(`${c.id} (retained pairs)`, await readVisibility(device, shadowPass), gpu, chain.rw);
        shadowPass.discardRetained();
        shadowPass.dispatch({ ...chain.input, options: c.options });
        exactTexels += compareGpuExact(`${c.id} (rebuilt pairs)`, await readVisibility(device, shadowPass), gpu, chain.rw);
        const y0 = Math.floor(chain.rh / 3);
        shadowPass.dispatch({ ...chain.input, options: c.options, region: { y0, y1: y0 + 7 } });
        exactTexels += compareGpuExact(`${c.id} (band)`, await readVisibility(device, shadowPass), gpu, chain.rw);
        results.push(row);
      } finally {
        shadowPass.dispose();
        chain.dispose();
      }
    }
    // a vertical light casts no shadow
    {
      const scene = api.createScene(sweepScene({ x: 0, y: 0, z: 1 }, 0));
      const chain = await runChain(api, device, scene, 1);
      const shadowPass = new api.ShadowPass(device);
      try {
        shadowPass.dispatch({ ...chain.input });
        const gpu = await readVisibility(device, shadowPass);
        check(countShadowed(gpu) === 0, 'vertical light: shadowed texels');
        texels += gpu.length;
      } finally {
        shadowPass.dispose();
        chain.dispose();
      }
    }
    const benchmark = await runSweepShadowBenchmark(api, device);
    scopeOpen = false;
    const error = await device.popErrorScope();
    check(!error, error?.message);
    return {
      cases: results.length, texels, exactTexels, mismatches: 0,
      maxAbsError: Math.max(0, ...results.map((r) => r.maxAbsError)),
      boundaryTexels: results.reduce((n, r) => n + r.boundary, 0),
      policy: 'visibility: hard exact except budgeted boundary flips, soft within 1/64; retained / rebuilt / band exact',
      results, benchmark,
    };
  } finally {
    if (scopeOpen) await device.popErrorScope().catch(() => undefined);
  }
}

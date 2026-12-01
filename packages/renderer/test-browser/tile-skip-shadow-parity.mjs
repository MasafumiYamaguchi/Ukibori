import { createOracle } from './oracle.mjs';
import { compareExactValues, compareVisibilityField } from './parity-policy.mjs';

// Shadow tile-skip parity: the GPU ShadowPass (caster tile bounds + the
// rising-ray empty-space skip) against the CPU `computeVisibility` oracle
// under the visibility parity policy (docs/reports/PARITY_POLICY.md: hard
// exact except budgeted boundary flips, soft within 1/64). The oracle is fed
// the GPU's own height, caster and object-id fields, so the comparison
// isolates the march itself (no height tolerance and no razor-edge
// perturbation is involved). The measured max error and boundary count are
// reported per case. GPU-vs-GPU checks (restored pipeline vs clean frame,
// rows retained outside a band dispatch) stay EXACT.
//
// It also proves the skip is live: with every tile bound poisoned to zero
// (a test-only swap of the private build pipeline), every rising ray must
// skip every step and come out lit, so the clean frame's occluded texels
// disappear. Finally it reports the march time of a demo-sized tall-post
// scene (report-only, never a gate). All readbacks are TEST ONLY.

// Logical extent chosen so that no render extent below is a multiple of 8,
// 16 or 32 texels at DPR 0.75 / 1 / 1.5 / 2.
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
 * Tall thin posts under a low light. The raised plinth's edges sit exactly
 * on tile boundaries for 8/16/32-texel tiles at DPR 1 and 2 (x = 64 / 144,
 * y = 32 / 96 scene units), so the step in caster height coincides with a
 * tile edge, and the plinth (elevation > 0) receives the long post shadows.
 */
function tileSkipScene(light, angularRadius) {
  return {
    width: WIDTH,
    height: HEIGHT,
    surfaces: [
      surface('plinth', 64, 32, 80, 64, 6, 0),
      surface('post-tall', 30, 22, 4, 4, 0, 56, { shape: { kind: 'roundedRect', radius: 999 } }),
      surface('post-on-plinth', 112, 58, 3, 3, 6, 30),
      surface('low-block', 8, 80, 24, 16, 0, 4),
      // receives but never casts: its top must not hide the plinth below
      surface('glass', 96, 8, 30, 12, 0, 12, { castsShadow: false }),
    ],
    light: { direction: light, intensity: 1, angularRadius },
    materials: { m: material },
  };
}

// Hard (angularRadius 0) and soft (8 samples, full-resolution raster; plus
// two half-resolution soft cases) paths, non-dyadic steps, every DPR,
// elevations 10..20 degrees and axis-aligned directions.
const CASES = [
  { id: 'hard-dpr1-15deg', dpr: 1, el: 15, az: 216, radius: 0, options: { stepSize: 0.5 } },
  { id: 'soft8-dpr1-15deg', dpr: 1, el: 15, az: 216, radius: 0.03, options: { stepSize: 0.5, samples: 8, resolution: 'full' } },
  { id: 'soft8-dpr0.75-10deg', dpr: 0.75, el: 10, az: 230, radius: 0.03, options: { stepSize: 0.5, samples: 8, resolution: 'full' } },
  { id: 'hard-dpr1.5-20deg', dpr: 1.5, el: 20, az: 200, radius: 0, options: { stepSize: 0.5 } },
  { id: 'soft8-dpr2-15deg', dpr: 2, el: 15, az: 216, radius: 0.03, options: { stepSize: 0.5, samples: 8, resolution: 'full' } },
  { id: 'hard-dpr2-12deg-step0.3', dpr: 2, el: 12, az: 225, radius: 0, options: { stepSize: 0.3 } },
  { id: 'hard-dpr1-18deg-step0.1', dpr: 1, el: 18, az: 210, radius: 0, options: { stepSize: 0.1 } },
  { id: 'soft8-dpr1.5-15deg-step0.3', dpr: 1.5, el: 15, az: 240, radius: 0.03, options: { stepSize: 0.3, samples: 8, resolution: 'full' } },
  { id: 'hard-dpr0.75-14deg-step0.1', dpr: 0.75, el: 14, az: 190, radius: 0, options: { stepSize: 0.1 } },
  { id: 'hard-dpr1-15deg-axis-x', dpr: 1, el: 15, az: 180, radius: 0, options: { stepSize: 0.5 } },
  { id: 'hard-dpr1.5-15deg-axis-y', dpr: 1.5, el: 15, az: 270, radius: 0, options: { stepSize: 0.5 } },
  // half-resolution soft raster (the default): the decimated march must
  // match computeDecimatedVisibility exactly, tile skip included
  { id: 'soft4-half-dpr1.5-15deg', dpr: 1.5, el: 15, az: 216, radius: 0.03, options: { stepSize: 0.5 } },
  { id: 'soft8-half-dpr2-12deg', dpr: 2, el: 12, az: 230, radius: 0.03, options: { stepSize: 0.5, samples: 8, resolution: 'half' } },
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

function tileSizeOf(api) {
  const match = /const SHADOW_TILE_SIZE: u32 = (\d+)u;/.exec(api.SHADOW_PASS_WGSL);
  if (match === null) throw new Error('tile-skip parity: SHADOW_TILE_SIZE not found in SHADOW_PASS_WGSL');
  return Number(match[1]);
}

const POISON_WGSL = /* wgsl */ `
@group(0) @binding(2) var<storage, read_write> casterTileMax: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  for (var i = gid.x; i < arrayLength(&casterTileMax); i += n.x * 64u) {
    casterTileMax[i] = 0.0;
  }
}
`;

/** One HeightPass + ShadowPass chain for a scene; returns GPU fields. */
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
    encoded, uploader, heightPass, input, height, caster, objectId,
    rw: snapshot.width, rh: snapshot.height,
    dispose() { heightPass.dispose(); uploader.dispose(); },
  };
}

async function readVisibility(device, shadowPass) {
  const out = shadowPass.getSnapshot().output;
  return new Float32Array(await readback(device, out.buffer, out.byteLength));
}

/** CPU reference vs GPU visibility under the parity policy; returns the report. */
function compareToReference(label, gpu, cpu, rw, mode, rows = null) {
  const report = compareVisibilityField(cpu, gpu, rw, { mode, ...(rows === null ? {} : { rows }) });
  if (!report.ok) {
    const first = report.samples[0];
    throw new Error(
      `tile-skip parity ${label}: ${report.failures} visibility texels outside the parity policy ` +
        `(boundary ${report.boundaryCount}/${report.boundaryAllowed} allowed)` +
        (first ? `, first texel (${first.index % rw}, ${Math.floor(first.index / rw)}): ` +
          `GPU ${first.actual} vs CPU ${first.reference}: ${first.reason}` : ''),
    );
  }
  return report;
}

/** GPU vs GPU visibility (same implementation): exact, optionally on a row range. */
function compareGpuExact(label, a, b, rw, rows = null) {
  const y0 = rows === null ? 0 : rows[0];
  const y1 = rows === null ? b.length / rw - 1 : rows[1];
  const result = compareExactValues(a.subarray(y0 * rw, (y1 + 1) * rw), b.subarray(y0 * rw, (y1 + 1) * rw));
  if (!result.ok) {
    const g = y0 * rw + result.firstIndex;
    throw new Error(
      `tile-skip parity ${label}: ${result.failures} texels differ (exact GPU-vs-GPU equality required), ` +
        `first texel (${g % rw}, ${Math.floor(g / rw)}): ${a[g]} vs ${b[g]}`,
    );
  }
  return (y1 - y0 + 1) * rw;
}

function countShadowed(visibility) {
  let n = 0;
  for (const v of visibility) if (v < 1) n += 1;
  return n;
}

/** Check the built tile bounds against the caster field they cover. */
function checkTileBounds(label, tiles, caster, rw, rh, tileSize) {
  const tilesX = Math.floor((rw - 1) / tileSize) + 1;
  const tilesY = Math.floor((rh - 1) / tileSize) + 1;
  if (tiles.length !== tilesX * tilesY) {
    throw new Error(`tile-skip parity ${label}: ${tiles.length} tile bounds != ${tilesX}x${tilesY}`);
  }
  for (let t = 0; t < tiles.length; t++) {
    const ox = (t % tilesX) * tileSize;
    const oy = Math.floor(t / tilesX) * tileSize;
    let highest = -Infinity;
    let magnitude = 0;
    for (let y = Math.max(oy - 2, 0); y <= Math.min(oy + tileSize + 1, rh - 1); y++) {
      for (let x = Math.max(ox - 2, 0); x <= Math.min(ox + tileSize + 1, rw - 1); x++) {
        const v = caster[y * rw + x];
        highest = Math.max(highest, v);
        magnitude = Math.max(magnitude, Math.abs(v));
      }
    }
    // documented bound: V + M * 2^-16 + 2^-100 (both slack terms > 0)
    const lower = highest + magnitude * 2 ** -17;
    const upper = highest + magnitude * 2 ** -15 + 1e-29;
    if (!(tiles[t] > highest && tiles[t] >= lower && tiles[t] <= upper)) {
      throw new Error(
        `tile-skip parity ${label}: tile ${t} bound ${tiles[t]} outside [${lower}, ${upper}] (max ${highest})`,
      );
    }
  }
  return tiles.length;
}

/**
 * Demo-sized report-only timing: the sundial rough's pegs (heights up to 56)
 * under its low light at 1280x800 and DPR 2. Each row times the shadow
 * stage AS CONSUMED (ShadowPass + the reconstruction pass that turns the raw
 * field into the display field: mode 2 upsample for the half-resolution
 * raster, mode 0 value-bilateral reconstruction for the full one) for the
 * half / full raster at 8 and 4 samples. `shadowMs` is the ShadowPass alone.
 */
export async function runTallPostShadowBenchmark(api, device) {
  const light = { x: -0.6, y: -0.8, z: 0.32 };
  const length = Math.hypot(light.x, light.y, light.z);
  const pegs = [10, 18, 28, 40, 56].map((h, i) =>
    surface(`peg-${i}`, 60 + i * 50, 700, 24, 24, 0, h, { shape: { kind: 'roundedRect', radius: 999 }, receivesShadow: true }));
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
  for (const variant of ['tall-pegs', 'without-56-peg']) {
    const s = variant === 'tall-pegs' ? scene : { ...scene, surfaces: scene.surfaces.filter((x) => x.id !== 'peg-4') };
    const chain = await runChain(api, device, api.createScene(s), 2);
    try {
      for (const resolution of ['full', 'half']) {
        for (const samples of [8, 4]) {
          const shadowPass = new api.ShadowPass(device);
          const reconPass = new api.ReconstructionPass(device);
          try {
            const options = { samples, maxDistance: 420, resolution };
            const runShadow = () => shadowPass.dispatch({ ...chain.input, options });
            const runRecon = () => {
              const snap = shadowPass.getSnapshot();
              reconPass.dispatch({
                rawVisibility: {
                  buffer: snap.output.buffer,
                  byteLength: snap.output.byteLength,
                  format: 'f32',
                  usage: snap.output.usage,
                  width: snap.outputWidth,
                  height: snap.outputHeight,
                  provenance: snap.provenance,
                },
                height: chain.input.height,
                objectId: chain.input.objectId,
                dpr: 2,
                mode: snap.decimation === 2 ? 2 : 0,
              });
            };
            runShadow();
            runRecon();
            await device.queue.onSubmittedWorkDone();
            const shadowSamples = [];
            const totalSamples = [];
            for (let i = 0; i < 7; i++) {
              let started = performance.now();
              runShadow();
              await device.queue.onSubmittedWorkDone();
              shadowSamples.push(performance.now() - started);
              started = performance.now();
              runShadow();
              runRecon();
              await device.queue.onSubmittedWorkDone();
              totalSamples.push(performance.now() - started);
            }
            const snap = shadowPass.getSnapshot();
            rows.push({
              variant,
              resolution,
              samples,
              render: `${chain.rw}x${chain.rh}`,
              raster: `${snap.outputWidth}x${snap.outputHeight}`,
              shadowMs: median(shadowSamples),
              medianMs: median(totalSamples),
            });
          } finally {
            reconPass.dispose();
            shadowPass.dispose();
          }
        }
      }
    } finally {
      chain.dispose();
    }
  }
  return rows;
}

export async function runTileSkipShadowParity(api, device) {
  const check = (ok, message) => { if (!ok) throw new Error(`tile-skip parity: ${message}`); };
  const oracle = createOracle(api);
  const tileSize = tileSizeOf(api);
  device.pushErrorScope('validation');
  let scopeOpen = true;
  const results = [];
  let texels = 0;
  let tileBounds = 0;
  try {
    for (const c of CASES) {
      const scene = api.createScene(tileSkipScene(lightDirection(c.el, c.az), c.radius));
      const chain = await runChain(api, device, scene, c.dpr);
      const shadowPass = new api.ShadowPass(device);
      try {
        check(chain.rw % 8 !== 0 && chain.rh % 8 !== 0, `${c.id}: render ${chain.rw}x${chain.rh} is a tile multiple`);
        shadowPass.dispatch({ ...chain.input, options: c.options });
        const gpu = await readVisibility(device, shadowPass);
        const effective = shadowPass.getSnapshot().options;
        const cpu = oracle.shadowOracleCPU(
          scene, chain.rw, chain.rh, chain.height, chain.caster, chain.objectId, c.dpr, effective,
        );
        // output raster width (half of the render width on the decimated
        // soft raster, cross-checked against the CPU-derived decimation)
        const snap = shadowPass.getSnapshot();
        check(snap.decimation === oracle.shadowDecimationFor(scene, effective), `${c.id}: decimation mismatch`);
        const ow = snap.outputWidth;
        const mode = c.radius > 0 ? 'soft' : 'hard';
        const parity = compareToReference(c.id, gpu, cpu, ow, mode);
        texels += parity.total;
        const shadowed = countShadowed(cpu);
        check(shadowed > cpu.length * 0.02, `${c.id}: only ${shadowed} shadowed texels`);
        const tileBuffer = shadowPass.allocations.get('casterTileMax');
        check(tileBuffer !== undefined, 'missing casterTileMax allocation');
        const tileCount = (Math.floor((chain.rw - 1) / tileSize) + 1) * (Math.floor((chain.rh - 1) / tileSize) + 1);
        const tiles = new Float32Array(await readback(device, tileBuffer, tileCount * 4));
        tileBounds += checkTileBounds(c.id, tiles, chain.caster, chain.rw, chain.rh, tileSize);
        const row = {
          id: c.id, render: `${chain.rw}x${chain.rh}`, shadowed, steps: shadowPass.getSnapshot().lastDispatch.stepCount,
          maxAbsError: parity.maxAbsError, boundary: parity.boundaryCount, boundaryAllowed: parity.boundaryAllowed,
        };

        if (c.id === 'hard-dpr1-15deg' || c.id === 'soft8-dpr2-15deg') {
          // Skip-is-live proof: poison every tile bound to 0 through a
          // test-only swap of the private build pipeline. Every ray here
          // rises with bias 0.5 (threshold >= 0.5 > 0), so every step must
          // be skipped and nothing may stay shadowed. A march that ignored
          // casterTileMax would reproduce the clean shadows instead.
          const cached = shadowPass.cached;
          check(cached?.tilePipeline !== undefined, 'missing private tile pipeline');
          const original = cached.tilePipeline;
          cached.tilePipeline = device.createComputePipeline({
            layout: cached.tilePipelineLayout,
            compute: { module: device.createShaderModule({ code: POISON_WGSL }), entryPoint: 'main' },
          });
          try {
            // the bounds are retained per height field: force the rebuild
            shadowPass.discardRetained();
            shadowPass.dispatch({ ...chain.input, options: c.options });
            const poisoned = await readVisibility(device, shadowPass);
            row.poisonedShadowed = countShadowed(poisoned);
            check(row.poisonedShadowed === 0,
              `${c.id}: ${row.poisonedShadowed} texels stay shadowed with zero tile bounds (skip not live)`);
          } finally {
            cached.tilePipeline = original;
          }
          // and the restored pipeline reproduces the clean GPU frame exactly
          shadowPass.discardRetained();
          shadowPass.dispatch({ ...chain.input, options: c.options });
          compareGpuExact(`${c.id} (restored)`, await readVisibility(device, shadowPass), gpu, ow);
        }

        if (c.id === 'soft8-dpr1.5-15deg-step0.3') {
          // Band (region) dispatch: a full frame with one option set, then a
          // band with another. The band rows must match the second oracle and
          // the retained rows the first; the whole-frame tile bounds of this
          // height field are retained (they depend on the height field only).
          const bandOptions = { stepSize: 0.5, samples: 4, resolution: 'full' };
          const y0 = 37;
          const y1 = 101;
          shadowPass.dispatch({ ...chain.input, options: bandOptions, region: { y0, y1 } });
          const banded = await readVisibility(device, shadowPass);
          const bandCpu = oracle.shadowOracleCPU(
            scene, chain.rw, chain.rh, chain.height, chain.caster, chain.objectId, c.dpr,
            shadowPass.getSnapshot().options,
          );
          texels += compareToReference(`${c.id} band`, banded, bandCpu, chain.rw, 'soft', [y0, y1]).total;
          // rows outside the band keep the first (full-frame) GPU dispatch
          compareGpuExact(`${c.id} retained above band`, banded, gpu, chain.rw, [0, y0 - 1]);
          compareGpuExact(`${c.id} retained below band`, banded, gpu, chain.rw, [y1 + 1, chain.rh - 1]);
          row.band = [y0, y1];
        }
        results.push(row);
      } finally {
        shadowPass.dispose();
        chain.dispose();
      }
    }
    const benchmark = await runTallPostShadowBenchmark(api, device);
    scopeOpen = false;
    const error = await device.popErrorScope();
    check(!error, error?.message);
    return {
      tileSize, cases: results.length, texels, tileBounds, mismatches: 0,
      maxAbsError: Math.max(0, ...results.map((r) => r.maxAbsError)),
      boundaryTexels: results.reduce((n, r) => n + r.boundary, 0),
      policy: 'visibility: hard exact except budgeted boundary flips, soft within 1/64; restored / retained rows exact',
      results, benchmark,
    };
  } finally {
    if (scopeOpen) await device.popErrorScope().catch(() => undefined);
  }
}

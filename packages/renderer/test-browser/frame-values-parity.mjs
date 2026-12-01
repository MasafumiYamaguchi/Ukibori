import { compareExactValues } from './parity-policy.mjs';

/**
 * Real-adapter checks for the GpuScenePipeline frame-value fast path and the
 * retained geometry-only GPU results (shadow caster tile bounds, emissive
 * light term, bloom horizontal pass, AO factor):
 *
 * 1. the `geometryGeneration` fast path presents byte-identical canvases to
 *    the normal path, frame by frame, while only frame values change;
 * 2. both match a FRESH pipeline (nothing retained) rendering the same
 *    frame, so every retained intermediate equals its recomputation;
 * 3. after geometry / in-place mask / material edits (with a new generation)
 *    the retained results are invalidated: the frame again equals a fresh
 *    pipeline.
 *
 * Every comparison here is GPU vs GPU (the same implementation), so it stays
 * EXACT under the parity policy (docs/reports/PARITY_POLICY.md): these are
 * determinism / cache-correctness checks, not CPU-reference tolerances.
 */
export async function runFrameValuesParity(api, device) {
  const width = 72, height = 40;
  const makeTarget = () => {
    const canvas = { width: 1, height: 1 };
    let texture = null;
    const context = {
      canvas,
      configure() {},
      unconfigure() {},
      getCurrentTexture() {
        if (!texture || texture.width !== canvas.width || texture.height !== canvas.height) {
          texture?.destroy();
          // RENDER_ATTACHMENT | COPY_SRC
          texture = device.createTexture({ size: [canvas.width, canvas.height], format: 'rgba8unorm', usage: 0x10 | 0x01 });
        }
        return texture;
      },
    };
    const pipeline = new api.GpuScenePipeline(device, context, 'rgba8unorm');
    return {
      pipeline,
      async image() {
        const w = canvas.width, h = canvas.height, row = Math.ceil((w * 4) / 256) * 256;
        const staging = device.createBuffer({ size: row * h, usage: 0x01 | 0x08 });
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: row }, [w, h]);
          device.queue.submit([encoder.finish()]);
          await staging.mapAsync(1);
          const mapped = new Uint8Array(staging.getMappedRange());
          const pixels = new Uint8Array(w * h * 4);
          for (let y = 0; y < h; y++) pixels.set(mapped.subarray(y * row, y * row + w * 4), y * w * 4);
          staging.unmap();
          return pixels;
        } finally {
          staging.destroy();
        }
      },
      dispose() {
        pipeline.dispose();
        texture?.destroy();
      },
    };
  };
  const mask = { width: 12, height: 10, alpha: new Float32Array(120) };
  for (let y = 0; y < 10; y++) for (let x = 0; x < 12; x++) {
    mask.alpha[y * 12 + x] = Math.max(0, Math.min(1, 5 - Math.hypot(x - 5.5, y - 4.5)));
  }
  const surface = (id, x, y, w, h, elevation, material, extra = {}) => ({
    id, position: { x, y }, size: { x: w, y: h }, elevation, thickness: 0,
    shape: { kind: 'roundedRect', radius: 2 }, profile: { kind: 'bevel' }, material,
    castsShadow: true, receivesShadow: true, ...extra,
  });
  const base = (elevation = 3, emissive = { r: 4, g: 1, b: 0.2 }) => ({
    width, height,
    surfaces: [
      surface('plate', 4, 6, 30, 24, elevation, 'plate', { bevelWidth: 3 }),
      surface('glyph', 40, 8, 12, 10, 4, 'plate', { shape: { kind: 'mask', mask } }),
      surface('led', 56, 14, 8, 8, 5, 'led'),
    ],
    materials: {
      plate: { baseColor: { r: 0.8, g: 0.75, b: 0.7 }, roughness: 0.5, metallic: 0 },
      led: { baseColor: { r: 0.1, g: 0.1, b: 0.1 }, roughness: 0.9, metallic: 0, emissive },
    },
  });
  const frames = [
    { light: { direction: { x: -0.6, y: -0.3, z: 0.74 }, intensity: 1, angularRadius: 0.12 } },
    { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1, angularRadius: 0.12 } },
    { light: { direction: { x: 0.5, y: 0.4, z: 0.77 }, intensity: 1.6, angularRadius: 0.12 } },
    { light: { direction: { x: 0.5, y: 0.4, z: 0.77 }, intensity: 1.6, angularRadius: 0.2, color: { r: 1, g: 0.8, b: 0.6 } } },
    { light: { direction: { x: 0.2, y: 0.4, z: 0.89 }, intensity: 1.6, angularRadius: 0.2 }, exposure: 1.3 },
    { light: { direction: { x: 0.2, y: 0.4, z: 0.89 }, intensity: 1.6, angularRadius: 0.2 }, exposure: 1.3,
      environment: { intensity: 0.7, diffuseIntensity: 0.6, specularIntensity: 0.4 } },
  ];
  const options = {
    shadowOptions: { samples: 4 },
    compositeOptions: {
      shadowColor: [12, 16, 28], shadowAlpha: 0.35,
      emissive: { illumination: { radius: 14, intensity: 2 }, bloom: { radius: 6, threshold: 0.5 } },
      finish: { ambientOcclusion: { radius: 5, intensity: 1 }, antialias: true },
    },
  };
  const compare = (label, a, b) => {
    if (a.length !== b.length) throw new Error(`frame-values parity: ${label}: length ${a.length} != ${b.length}`);
    const result = compareExactValues(a, b);
    if (!result.ok) {
      const i = result.firstIndex;
      throw new Error(`frame-values parity: ${label}: ${result.failures} bytes differ, first byte ${i} (${a[i]} vs ${b[i]})`);
    }
    return a.length;
  };
  const fresh = async (input) => {
    const target = makeTarget();
    try {
      target.pipeline.render(input);
      return await target.image();
    } finally {
      target.dispose();
    }
  };

  device.pushErrorScope('validation');
  let comparedBytes = 0, frameCount = 0, fastFrames = 0, invalidations = 0;
  const fast = makeTarget(), normal = makeTarget();
  try {
    for (const dpr of [1, 2]) {
      for (const [index, values] of frames.entries()) {
        const scene = api.createScene({ ...base(), ...values });
        const a = fast.pipeline.render({ ...options, scene, dpr, geometryGeneration: 1 });
        const b = normal.pipeline.render({ ...options, scene, dpr });
        if (index > 0) {
          if (a.sceneSource !== 'frame-values') throw new Error(`frame-values parity: dpr ${dpr} frame ${index} took ${a.sceneSource}`);
          fastFrames++;
        }
        // (frame 0 of the second DPR follows different histories: the fast
        // pipeline also rendered the edit frames below)
        if (index > 0 && a.invalidation.reasons.join() !== b.invalidation.reasons.join()) {
          throw new Error(`frame-values parity: reasons ${a.invalidation.reasons} != ${b.invalidation.reasons}`);
        }
        const imageA = await fast.image(), imageB = await normal.image();
        comparedBytes += compare(`dpr ${dpr} frame ${index} fast vs normal`, imageA, imageB);
        comparedBytes += compare(`dpr ${dpr} frame ${index} fast vs fresh`, imageA, await fresh({ ...options, scene, dpr }));
        frameCount++;
      }
      // invalidation of the retained results: geometry, in-place mask edit
      // and material edit, each with a new caller generation
      const last = frames[frames.length - 1];
      const edits = [
        ['geometry', () => api.createScene({ ...base(5), ...last }), 2],
        ['mask', () => {
          for (let i = 0; i < 40; i++) mask.alpha[i] = 0;
          return api.createScene({ ...base(5), ...last });
        }, 3],
        ['material', () => api.createScene({ ...base(5, { r: 0.5, g: 3, b: 1 }), ...last }), 4],
      ];
      for (const [label, make, generation] of edits) {
        const scene = make();
        const stats = fast.pipeline.render({ ...options, scene, dpr, geometryGeneration: generation + dpr * 10 });
        if (stats.sceneSource === 'frame-values') throw new Error(`frame-values parity: ${label} edit reused the fast path`);
        comparedBytes += compare(`dpr ${dpr} ${label} edit vs fresh`, await fast.image(), await fresh({ ...options, scene, dpr }));
        // and a light move right after the edit is again exact
        const moved = api.createScene({ ...base(5, label === 'material' ? { r: 0.5, g: 3, b: 1 } : undefined), ...frames[1] });
        const after = fast.pipeline.render({ ...options, scene: moved, dpr, geometryGeneration: generation + dpr * 10 });
        if (after.sceneSource !== 'frame-values') throw new Error(`frame-values parity: ${label} follow-up took ${after.sceneSource}`);
        comparedBytes += compare(`dpr ${dpr} ${label} follow-up vs fresh`, await fast.image(), await fresh({ ...options, scene: moved, dpr }));
        invalidations++;
      }
      // restore the mask for the next DPR
      for (let y = 0; y < 10; y++) for (let x = 0; x < 12; x++) {
        mask.alpha[y * 12 + x] = Math.max(0, Math.min(1, 5 - Math.hypot(x - 5.5, y - 4.5)));
      }
      // new DPR: the generation counter is per caller; reuse 1 for frames
    }
  } finally {
    fast.dispose();
    normal.dispose();
  }
  const error = await device.popErrorScope();
  if (error) throw new Error(`frame-values parity: ${error.message}`);
  return { frames: frameCount, fastFrames, invalidations, comparedBytes, policy: 'GPU vs GPU: exact' };
}

import { compareExactValues } from './parity-policy.mjs';

/**
 * Real-adapter check of the conservative emitter region
 * (`gpu/emissive-region.ts`): the emissive light term, the bloom horizontal
 * pass and the bloom vertical gather compute only around the emitters, yet
 * the presented frame must be BIT-IDENTICAL to the whole-frame reference
 * (`debugEmissiveFullFrame`). Two pipelines render the same frame sequence;
 * every frame is compared exactly (GPU vs GPU, docs/reports/PARITY_POLICY.md).
 *
 * The sequence varies the emitter position (centre, screen edge, partly
 * off-screen, none), shrinks the emitter region on the next frame, zeroes
 * the emission on the next frame (and restores it), and includes a
 * light-only `geometryGeneration` frame and a #32 partial frame, for several
 * illumination / bloom radii at DPR 1 / 1.5 / 2. On every frame the GPU
 * material-id field is read back and every emitting texel must lie inside
 * `emitterTexelRect` of the encoded scene (the region is never too small).
 */
export async function runEmissiveRegionParity(api, device) {
  const assert = (ok, message) => { if (!ok) throw new Error(`emissive region ${message}`); };
  const W = 80, H = 56;
  const makeTarget = (reference) => {
    const canvas = { width: 1, height: 1 };
    let texture = null;
    const context = {
      canvas, configure() {}, unconfigure() {},
      getCurrentTexture() {
        if (!texture || texture.width !== canvas.width || texture.height !== canvas.height) {
          texture?.destroy();
          texture = device.createTexture({ size: [canvas.width, canvas.height], format: 'rgba8unorm', usage: 0x10 | 0x01 });
        }
        return texture;
      },
    };
    const pipeline = new api.GpuScenePipeline(device, context, 'rgba8unorm');
    return {
      pipeline,
      render: (input) => pipeline.render(reference ? { ...input, debugEmissiveFullFrame: true } : input),
      async image() {
        const w = canvas.width, h = canvas.height, row = Math.ceil((w * 4) / 256) * 256;
        const staging = device.createBuffer({ size: row * h, usage: 0x01 | 0x08 });
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: row }, [w, h]);
          device.queue.submit([encoder.finish()]);
          await staging.mapAsync(1);
          const mapped = new Uint8Array(staging.getMappedRange()), pixels = new Uint8Array(w * h * 4);
          for (let y = 0; y < h; y++) pixels.set(mapped.subarray(y * row, y * row + w * 4), y * w * 4);
          staging.unmap();
          return pixels;
        } finally { staging.destroy(); }
      },
      dispose() { pipeline.dispose(); texture?.destroy(); },
    };
  };
  async function readU32(binding) {
    const staging = device.createBuffer({ size: binding.byteLength, usage: 0x01 | 0x08 });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(binding.buffer, 0, staging, 0, binding.byteLength);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(1);
      const data = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      return data;
    } finally { staging.destroy(); }
  }

  const ring = (() => {
    const n = 12, alpha = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const r = Math.hypot(x + 0.5 - n / 2, y + 0.5 - n / 2);
      alpha[y * n + x] = r > 2.5 && r < 5.5 ? 1 : 0;
    }
    return { width: n, height: n, alpha };
  })();
  const surface = (id, x, y, w, h, elevation, material, shape = { kind: 'roundedRect', radius: 1.5 }) => ({
    id, position: { x, y }, size: { x: w, y: h }, elevation, thickness: 1, bevelWidth: 1,
    shape, profile: { kind: 'smooth' }, material, castsShadow: true, receivesShadow: true,
  });
  /** emitters: [{x, y, w, h, mask?}] (logical units), emission scale, receiver x, light direction x */
  const sceneOf = ({ emitters, emission = 1, receiverX = 6, lightX = -0.5 }) => api.createScene({
    width: W, height: H,
    light: { direction: { x: lightX, y: -0.4, z: 1 }, intensity: 1.2, color: { r: 1, g: 1, b: 1 } },
    environment: { intensity: 0.3 },
    materials: {
      body: { baseColor: { r: 0.55, g: 0.5, b: 0.45 }, roughness: 0.6, metallic: 0 },
      led: { baseColor: { r: 0.1, g: 0.1, b: 0.1 }, roughness: 0.9, metallic: 0, emissive: { r: 3 * emission, g: 1.2 * emission, b: 0.4 * emission } },
    },
    surfaces: [
      surface('receiver', receiverX, 30, 16, 14, 3, 'body'),
      surface('pillar', 50, 6, 6, 20, 8, 'body'),
      ...emitters.map((e, i) => surface(`led${i}`, e.x, e.y, e.w, e.h, 4, 'led', e.mask ? { kind: 'mask', mask: ring } : undefined)),
    ],
  });
  const centre = [{ x: 30, y: 20, w: 12, h: 10 }, { x: 18, y: 8, w: 12, h: 12, mask: true }];
  const steps = [
    ['centre', { emitters: centre }],
    ['edge', { emitters: [{ x: W - 6, y: H - 5, w: 12, h: 10 }] }],
    ['off-screen', { emitters: [{ x: -5, y: -4, w: 12, h: 12, mask: true }] }],
    ['shrink', { emitters: [{ x: 36, y: 24, w: 3, h: 2 }] }],
    ['emission-0', { emitters: [{ x: 36, y: 24, w: 3, h: 2 }], emission: 0 }],
    ['emission-back', { emitters: [{ x: 36, y: 24, w: 3, h: 2 }] }],
    ['light-only', { emitters: [{ x: 36, y: 24, w: 3, h: 2 }], lightX: 0.3 }, 'same-generation'],
    ['partial', { emitters: [{ x: 36, y: 24, w: 3, h: 2 }], lightX: 0.3, receiverX: 7 }],
    ['none', { emitters: [], lightX: 0.3, receiverX: 7 }],
    ['centre-again', { emitters: centre, lightX: 0.3, receiverX: 7 }],
  ];
  const optionsList = [
    { emissive: { illumination: { radius: 24, intensity: 2 }, bloom: { radius: 6, intensity: 0.8, threshold: 0.5 }, quality: 4 }, basePlane: { baseColor: { r: 0.4, g: 0.42, b: 0.45 } } },
    { emissive: { illumination: { radius: 9.5, intensity: 1.5 }, quality: 2 } },
    { emissive: { bloom: { radius: 12.5, intensity: 1, threshold: 0 } }, basePlane: { baseColor: { r: 0.3, g: 0.3, b: 0.3 } } },
    { emissive: { illumination: { radius: 48, intensity: 1 }, bloom: { radius: 2, intensity: 2, threshold: 0.2 }, quality: 6 } },
  ];
  const partialReasons = new Set();
  let frames = 0, exactChecks = 0, partialFrames = 0, lightOnlyFrames = 0, coveredTexels = 0, comparedBytes = 0;
  device.pushErrorScope('validation');
  try {
    for (const dpr of [1, 1.5, 2]) for (const options of optionsList) {
      const restricted = makeTarget(false), reference = makeTarget(true);
      try {
        let generation = 0;
        for (const [name, spec, mode] of steps) {
          if (mode !== 'same-generation') generation++;
          const scene = sceneOf(spec);
          const compositeOptions = { ...(options.basePlane ? { basePlane: options.basePlane } : {}), emissive: options.emissive, shadowColor: [20, 24, 40], shadowAlpha: 0.35 };
          const input = { scene, dpr, compositeOptions, shadowOptions: { samples: 4, maxDistance: 8 }, tileSize: 8, geometryGeneration: generation };
          const label = `dpr${dpr}/${JSON.stringify(options.emissive)}/${name}`;
          const stats = restricted.render(input);
          const expected = reference.render(input);
          if (mode === 'same-generation') {
            assert(stats.sceneSource === 'frame-values', `${label}: light-only frame did not take the geometryGeneration fast path`);
            lightOnlyFrames++;
          }
          if (stats.planning.mode === 'partial') partialFrames++;
          if (name === 'partial') partialReasons.add(stats.planning.reason);
          assert(expected.planning.mode === stats.planning.mode, `${label}: planning differs between the pipelines`);
          const actual = await restricted.image(), full = await reference.image();
          const result = compareExactValues(full, actual);
          assert(result.ok, `${label}: ${result.failures} bytes differ from the whole-frame reference, first byte ${result.firstIndex}`);
          exactChecks++;
          comparedBytes += actual.length;
          // the emitter rect covers every emitting texel of the GPU field
          const encoded = api.encodeScene(scene, dpr);
          const header = api.parseHeader(encoded.bytes);
          const rect = api.emitterTexelRect(encoded.bytes, header);
          const view = new DataView(encoded.bytes.buffer, encoded.bytes.byteOffset, encoded.bytes.byteLength);
          const materialsOffset = 128 + header.surfaceCount * 128 + header.maskCount * 32;
          const emitting = (m) => m < header.materialCount && [0, 4, 8].some((o) => view.getFloat32(materialsOffset + m * 64 + 32 + o, true) !== 0);
          const snapshot = restricted.pipeline.getSnapshot();
          const ids = await readU32(api.lightingMaterialIdBindingFromHeightPass(snapshot.heightPass));
          for (let g = 0; g < header.renderWidth * header.renderHeight; g++) {
            if (!emitting(ids[g])) continue;
            const x = g % header.renderWidth, y = Math.floor(g / header.renderWidth);
            assert(rect !== null && x >= rect.x && y >= rect.y && x < rect.x + rect.width && y < rect.y + rect.height,
              `${label}: emitting texel (${x},${y}) outside the emitter rect ${JSON.stringify(rect)}`);
            coveredTexels++;
          }
          if (name === 'none' || name === 'emission-0') assert(rect === null, `${label}: no emitter expected, rect ${JSON.stringify(rect)}`);
          frames++;
        }
      } finally { restricted.dispose(); reference.dispose(); }
    }
  } finally {
    const error = await device.popErrorScope();
    if (error) throw new Error(error.message);
  }
  assert(partialFrames > 0, `sequence never produced a partial frame (${[...partialReasons].join(', ')})`);
  assert(lightOnlyFrames > 0, 'sequence never produced a light-only frame');
  assert(coveredTexels > 0, 'no emitting texel was checked');
  return { frames, exactChecks, partialFrames, lightOnlyFrames, coveredTexels, comparedBytes,
    policy: 'restricted emissive region vs whole-frame reference: GPU-vs-GPU exact' };
}

// Phase 2-2 composite pass parity (lighting -> AO -> AA -> emissive -> bloom
// -> floor -> presentation in one/two render passes). All readbacks are TEST
// ONLY.
//
// - CPU reference vs GPU canvas: the final image policy
//   (docs/reports/PARITY_POLICY.md). The reference is the CPU chain on the
//   GPU fields: shadePreparedFields -> applyFinish (AO, AA) ->
//   renderEmissiveEffects / the premultiplied floor compositor.
// - GPU vs GPU, exact: the composite's in-shader lighting vs the debug
//   lighting compute pass (opaque pixels without finish/effects), the
//   default frame vs the same frame with the debug lighting pass, retained
//   geometry-only terms vs a forced full frame, and present() vs render().
import { FINAL_IMAGE_POLICY, boundaryMaskFromFields, compareExactValues, compareRgba8Image } from './parity-policy.mjs';
import { basePlaneFixture } from './base-plane-parity.mjs';

export async function runCompositeParity(api, device) {
  const assert = (ok, message) => { if (!ok) throw new Error(`composite ${message}`); };
  const canvas = { width: 0, height: 0 };
  let texture;
  const context = { canvas, configure() {}, unconfigure() {}, getCurrentTexture() {
    texture?.destroy(); texture = device.createTexture({ size: [canvas.width, canvas.height], format: 'rgba8unorm', usage: 17 }); return texture;
  } };
  const pipeline = new api.GpuScenePipeline(device, context, 'rgba8unorm');
  // the pre-2-2 separate passes, for the exact fused-vs-separate check
  const legacyFinish = new api.FinishPass(device), legacyEffects = new api.EmissiveEffectsPass(device);
  const legacyUploader = new api.SceneUploader(device);
  async function read(binding, Type) {
    const buffer = device.createBuffer({ size: binding.byteLength, usage: 9 });
    try {
      const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(binding.buffer, 0, buffer, 0, binding.byteLength); device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(1); const result = new Type(buffer.getMappedRange().slice(0)); buffer.unmap(); return result;
    } finally { buffer.destroy(); }
  }
  async function image() {
    const stride = Math.ceil(canvas.width * 4 / 256) * 256;
    const buffer = device.createBuffer({ size: stride * canvas.height, usage: 9 });
    try {
      const encoder = device.createCommandEncoder(); encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, [canvas.width, canvas.height]); device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(1); const mapped = new Uint8Array(buffer.getMappedRange()), result = new Uint8Array(canvas.width * canvas.height * 4);
      for (let y = 0; y < canvas.height; y++) result.set(mapped.subarray(y * stride, y * stride + canvas.width * 4), y * canvas.width * 4);
      buffer.unmap(); return result;
    } finally { buffer.destroy(); }
  }
  async function fields() {
    const s = pipeline.getSnapshot();
    const host = async (binding, format, channels, Type) => { const f = new api.HostBuffer({ width: s.width, height: s.height, format, channels }); f.data.set(await read(binding, Type)); return f; };
    return {
      height: await host(api.normalHeightBindingFromHeightPass(s.heightPass), 'f32', 1, Float32Array),
      objectId: await host(api.presentationObjectIdBindingFromHeightPass(s.heightPass), 'u32', 1, Uint32Array),
      normal: await host(api.lightingNormalBindingFromNormalPass(s.normalPass), 'f32', 3, Float32Array),
      visibility: await host(s.reconstructionPass ? api.lightingVisibilityBindingFromReconstructionPass(s.reconstructionPass) : api.lightingVisibilityBindingFromShadowPass(s.shadowPass), 'f32', 1, Float32Array),
    };
  }
  /** The CPU chain on the GPU fields (premultiplied canvas bytes). */
  function reference(scene, f, compositeOptions, lightingOptions, dpr) {
    const basePlane = compositeOptions.basePlane;
    const color = api.shadePreparedFields(scene, f, { basePlane, pointLight: lightingOptions?.pointLight, dpr }).color;
    const finish = api.sanitizeFinish(compositeOptions.finish);
    const finished = api.finishActive(finish) ? api.applyFinish(color, f.height, finish, dpr) : color;
    const composite = api.sanitizeCompositeOptions(compositeOptions);
    const effects = composite.emissive;
    if (effects !== undefined && api.emissiveEffectsActive(effects)) {
      return api.renderEmissiveEffects(scene, { ...f, color: finished }, effects, composite.shadowColor, composite.shadowAlpha, dpr, basePlane);
    }
    const out = new Uint8Array(f.objectId.data.length * 4);
    for (let g = 0; g < f.objectId.data.length; g++) {
      const owner = f.objectId.data[g];
      const px = owner !== api.NO_OWNER || basePlane !== undefined
        ? [finished.data[g * 4], finished.data[g * 4 + 1], finished.data[g * 4 + 2], 255]
        : api.compositeShadowPremultipliedStrengthBytes(1 - Math.min(1, Math.max(0, f.visibility.data[g])), compositeOptions);
      out.set(px, g * 4);
    }
    return out;
  }
  let fixtures = 0, comparedBytes = 0, maxByteError = 0, boundaryPixels = 0, maxBoundaryFraction = 0, exactChecks = 0;
  const compare = (actual, expected, label, f) => {
    assert(actual.length === expected.length, `${label}: length mismatch`);
    const report = compareRgba8Image(expected, actual, canvas.width, {
      ...FINAL_IMAGE_POLICY, premultiplied: true,
      boundaryMask: boundaryMaskFromFields([f.objectId.data, f.visibility.data], canvas.width, canvas.height),
    });
    maxByteError = Math.max(maxByteError, report.maxChannelDelta);
    boundaryPixels += report.boundaryCount;
    maxBoundaryFraction = Math.max(maxBoundaryFraction, report.boundaryCount / report.total);
    const first = report.samples[0];
    assert(report.ok, `${label}: ${report.failures} pixels outside the final image policy` +
      (first ? `, first (${first.x},${first.y}) CPU ${first.reference} GPU ${first.actual}: ${first.reason}` : ''));
    comparedBytes += actual.length;
  };
  const compareExact = (actual, expected, label) => {
    const result = compareExactValues(expected, actual);
    assert(result.ok, `${label}: ${result.failures} values differ, first ${result.firstIndex} (exact GPU-vs-GPU equality required)`);
    exactChecks++;
  };
  const render = (input) => {
    const stats = pipeline.render(input);
    canvas.width = stats.renderWidth; canvas.height = stats.renderHeight;
    return stats;
  };

  const grainScene = (light) => api.createScene({ width: 48, height: 32, light, environment: { intensity: 0.2 },
    materials: { resin: { baseColor: { r: 0.3, g: 0.35, b: 0.4 }, roughness: 0.4, metallic: 0, grain: { scale: 3, strength: 0.7, seed: 7 } },
      led: { baseColor: { r: 0.02, g: 0.02, b: 0.02 }, roughness: 0.9, metallic: 0, emissive: { r: 3, g: 1, b: 0.2 } } },
    surfaces: [
      { id: 'a', position: { x: 4, y: 4 }, size: { x: 20, y: 18 }, elevation: 6, thickness: 3, bevelWidth: 2, shape: { kind: 'roundedRect', radius: 3 }, profile: { kind: 'smooth' }, material: 'resin', castsShadow: true, receivesShadow: true },
      { id: 'b', position: { x: 30, y: 10 }, size: { x: 10, y: 10 }, elevation: 3, thickness: 1, shape: { kind: 'roundedRect', radius: 0 }, profile: { kind: 'flat' }, material: 'led', castsShadow: true, receivesShadow: true },
    ] });
  const finishes = [undefined, { ambientOcclusion: { radius: 6, intensity: 1 } }, { antialias: true }, { ambientOcclusion: { radius: 6, intensity: 1.5 }, antialias: true }];
  const effectsList = [undefined, { illumination: { radius: 24, intensity: 2 }, quality: 4 }, { bloom: { radius: 6, intensity: 0.5, threshold: 0.5 } },
    { illumination: { radius: 24, intensity: 2 }, bloom: { radius: 6, intensity: 0.5, threshold: 0.5 }, quality: 4 }];
  device.pushErrorScope('validation');
  try {
    const scenes = [
      ['floor', (light) => basePlaneFixture(api, { background: 0.4, emission: 6, soft: true, short: light }), true],
      ['no-floor', (light) => ({ scene: basePlaneFixture(api, { emission: 6, receiver: false, short: light }).scene, basePlane: undefined }), true],
      ['grain', (light) => ({ scene: grainScene({ direction: { x: -0.6, y: light ? -0.2 : -0.8, z: 1 }, intensity: 1.5 }), basePlane: undefined }), false],
    ];
    for (const dpr of [1, 2]) for (const [name, make, physicalFloor] of scenes) for (const pointLight of [undefined, { x: 30, y: 10, z: 40 }]) {
      if (pointLight && !physicalFloor) continue;
      for (const finish of finishes) for (const emissive of effectsList) {
        const { scene, basePlane } = make(false);
        const compositeOptions = { ...(basePlane ? { basePlane } : {}), ...(finish ? { finish } : {}), ...(emissive ? { emissive } : {}), shadowColor: [20, 30, 50], shadowAlpha: 0.4 };
        const lightingOptions = pointLight ? { pointLight } : undefined;
        const shadowOptions = { samples: 8, resolution: 'full' };
        const label = `${name}/dpr${dpr}/${pointLight ? 'point' : 'dir'}/${JSON.stringify(finish ?? null)}/${JSON.stringify(emissive ?? null)}`;
        render({ scene, dpr, compositeOptions, lightingOptions, shadowOptions });
        const f = await fields();
        const actual = await image();
        compare(actual, reference(scene, f, compositeOptions, lightingOptions, dpr), label, f);
        fixtures++;
        // present() replays the same pass(es): exact
        pipeline.present();
        compareExact(await image(), actual, `${label} present()`);
        // the debug lighting compute pass changes nothing on screen, and the
        // composite's in-shader lighting equals the compute lighting exactly
        render({ scene, dpr, compositeOptions, lightingOptions, shadowOptions, debugLightingOutputs: true });
        compareExact(await image(), actual, `${label} debug lighting frame`);
        {
          // The pre-2-2 chain of separate passes on the debug lighting color
          // (FinishPass AO/AA -> EmissiveEffectsPass apply + bloom) must give
          // the fused composite's bytes EXACTLY: the fusion keeps the same
          // arithmetic and the same 8-bit quantization points.
          const s = pipeline.getSnapshot();
          const w = s.width, h = s.height;
          const sanitized = api.sanitizeCompositeOptions(compositeOptions);
          let color = s.lightingPass.color.buffer;
          if (sanitized.finish !== undefined) {
            color = legacyFinish.dispatch(color, s.heightPass.outputs.height.buffer, w, h, s.heightPass.dpr, sanitized.finish, true).buffer;
          }
          const effects = sanitized.emissive;
          if (effects !== undefined && api.emissiveEffectsActive(effects)) {
            const encoded = api.encodeScene(scene, dpr); legacyUploader.upload(encoded);
            const header = api.parseHeader(encoded.bytes);
            const visibility = s.reconstructionPass ? s.reconstructionPass.output.buffer : s.shadowPass.output.buffer;
            const out = legacyEffects.dispatch([color, s.heightPass.outputs.objectId.buffer, s.heightPass.outputs.materialId.buffer, s.heightPass.outputs.height.buffer,
              s.normalPass.output.buffer, legacyUploader.getBindings().materials.buffer, visibility], w, h, header.materialCount, s.heightPass.dpr, header.exposure,
              effects, sanitized.shadowColor, sanitized.shadowAlpha, undefined, sanitized.basePlane);
            compareExact(actual, await read({ buffer: out.buffer, byteLength: w * h * 4 }, Uint8Array), `${label} fused == separate passes`);
          } else {
            const lit = await read({ buffer: color, byteLength: w * h * 4 }, Uint8Array);
            const owners = f.objectId.data;
            const opaque = [], composed = [];
            for (let g = 0; g < owners.length; g++) {
              if (owners[g] === api.NO_OWNER && !basePlane) continue;
              opaque.push(lit[g * 4], lit[g * 4 + 1], lit[g * 4 + 2], 255);
              composed.push(actual[g * 4], actual[g * 4 + 1], actual[g * 4 + 2], actual[g * 4 + 3]);
            }
            compareExact(Uint8Array.from(composed), Uint8Array.from(opaque), `${label} fused == separate passes (opaque pixels)`);
          }
        }
        // retained geometry-only terms (AO factor, emissive light term, bloom
        // horizontal) after a light-only change == a forced full frame
        if (finish || emissive) {
          const moved = make(true).scene;
          render({ scene: moved, dpr, compositeOptions, lightingOptions, shadowOptions });
          const retained = await image();
          render({ scene: moved, dpr, compositeOptions, lightingOptions, shadowOptions, debugForceFull: true });
          compareExact(await image(), retained, `${label} retained vs forced full`);
        }
      }
    }
  } finally { pipeline.dispose(); texture?.destroy(); legacyFinish.dispose(); legacyEffects.dispose(); legacyUploader.dispose(); }
  const error = await device.popErrorScope(); if (error) throw new Error(error.message);
  return { fixtures, comparedBytes, maxByteError, boundaryPixels, maxBoundaryFraction, exactChecks,
    policy: `final image: ${FINAL_IMAGE_POLICY.channelTolerance} step (${FINAL_IMAGE_POLICY.boundaryChannelTolerance} on budgeted boundary pixels), exact 0/255 alpha, valid premultiplied; GPU-vs-GPU exact` };
}

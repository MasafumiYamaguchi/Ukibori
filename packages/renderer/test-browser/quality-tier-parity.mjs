import { compareExactValues, compareInteractiveTier, INTERACTIVE_TIER_POLICY } from './parity-policy.mjs';

/**
 * Phase 3-2 interactive quality tiers on the real adapter
 * (docs/reports/PARITY_POLICY.md v2, "操作中の軽い段"):
 *
 * 1. the FULL tier is the pre-3-2 pipeline: `quality: RENDER_QUALITY_TIERS.full`
 *    presents exactly the canvas of an input without `quality`, and the full
 *    frame after a lighter tier presents exactly a fresh full pipeline's
 *    canvas (GPU vs GPU: exact);
 * 2. each lighter tier is deterministic (the same tier twice: exact) and stays
 *    within its interactive-tier budget against the full tier of the same
 *    frame (visibility and final image budgets, surface coverage exact,
 *    premultiplied validity), measured on hard / soft shadows, DPR 1 / 2,
 *    a windowed `maxDistance`, a transparent and a physical floor, and an
 *    emissive bloom scene.
 *
 * The lighter tiers have no CPU reference: the CPU reference implementation
 * defines the full tier only.
 */
export async function runQualityTierParity(api, device) {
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
          texture = device.createTexture({ size: [canvas.width, canvas.height], format: 'rgba8unorm', usage: 0x10 | 0x01 });
        }
        return texture;
      },
    };
    const pipeline = new api.GpuScenePipeline(device, context, 'rgba8unorm');
    const readBuffer = async (buffer, byteLength) => {
      const staging = device.createBuffer({ size: byteLength, usage: 0x01 | 0x08 });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(1);
        return new Float32Array(staging.getMappedRange().slice(0));
      } finally {
        staging.destroy();
      }
    };
    return {
      pipeline,
      canvas,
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
      async visibility() {
        const snapshot = pipeline.getSnapshot();
        const binding = snapshot.reconstructionPass?.output ?? snapshot.shadowPass.output;
        return readBuffer(binding.buffer, binding.byteLength);
      },
      dispose() {
        pipeline.dispose();
        texture?.destroy();
      },
    };
  };

  const material = { baseColor: { r: 0.8, g: 0.78, b: 0.74 }, roughness: 0.6, metallic: 0 };
  const surface = (id, x, y, w, h, elevation, thickness, extra = {}) => ({
    id, position: { x, y }, size: { x: w, y: h }, elevation, thickness,
    shape: { kind: 'roundedRect', radius: 3 }, profile: { kind: 'bevel' }, bevelWidth: 2, material: 'm',
    castsShadow: true, receivesShadow: true, ...extra,
  });
  const direction = (el, az) => {
    const e = (el * Math.PI) / 180, a = (az * Math.PI) / 180;
    return { x: Math.cos(e) * Math.cos(a), y: Math.cos(e) * Math.sin(a), z: Math.sin(e) };
  };
  const posts = (light, angularRadius) => ({
    width: 180, height: 120,
    surfaces: [
      surface('plinth', 70, 36, 90, 66, 6, 0),
      surface('post-tall', 34, 24, 6, 6, 0, 48, { shape: { kind: 'roundedRect', radius: 999 } }),
      surface('post-on-plinth', 120, 60, 5, 5, 6, 26, { shape: { kind: 'roundedRect', radius: 999 } }),
      surface('low-block', 10, 84, 28, 18, 0, 4),
      surface('no-receive', 80, 80, 16, 12, 6, 2, { receivesShadow: false }),
      surface('thin-wall', 40, 60, 2, 30, 0, 14, { profile: { kind: 'flat' } }),
    ],
    light: { direction: light, intensity: 1, angularRadius },
    materials: { m: material },
  });
  const emissive = (light) => ({
    width: 120, height: 90,
    surfaces: [
      surface('plate', 10, 10, 60, 40, 3, 2),
      { ...surface('led', 80, 20, 14, 14, 5, 0), material: 'led' },
      { ...surface('led2', 30, 60, 50, 8, 2, 0), material: 'led' },
    ],
    light: { direction: light, intensity: 1, angularRadius: 0.05 },
    materials: { m: material, led: { baseColor: { r: 0.1, g: 0.1, b: 0.1 }, roughness: 0.9, metallic: 0, emissive: { r: 4, g: 1.5, b: 0.3 } } },
  });
  const CASES = [
    { id: 'soft4-dpr1', dpr: 1, scene: posts(direction(18, 216), 0.03), options: { shadowOptions: { samples: 4 } } },
    { id: 'soft4-dpr2-low-light', dpr: 2, scene: posts(direction(10, 230), 0.03), options: { shadowOptions: { samples: 4 } } },
    { id: 'hard-dpr2-recon', dpr: 2, scene: posts(direction(15, 45), 0), options: { shadowOptions: { samples: 1, reconstruction: { enabled: true, radius: 2 } } } },
    { id: 'soft4-dpr2-window', dpr: 2, scene: posts(direction(8, 160), 0.03), options: { shadowOptions: { samples: 4, maxDistance: 60 } } },
    { id: 'soft4-dpr1-floor', dpr: 1, scene: posts(direction(20, 300), 0.04), options: { shadowOptions: { samples: 4 }, compositeOptions: { basePlane: { baseColor: { r: 0.8, g: 0.78, b: 0.72 } } } } },
    { id: 'bloom-dpr2', dpr: 2, scene: emissive(direction(30, 200)), options: { shadowOptions: { samples: 4 }, compositeOptions: { emissive: { illumination: { radius: 14, intensity: 2 }, bloom: { radius: 8, threshold: 0.5 } }, finish: { ambientOcclusion: { radius: 5, intensity: 1 }, antialias: true } } } },
    { id: 'bloom-dpr1', dpr: 1, scene: emissive(direction(30, 200)), options: { shadowOptions: { samples: 4 }, compositeOptions: { emissive: { illumination: { radius: 14, intensity: 2 }, bloom: { radius: 8, threshold: 0.5 } } } } },
  ];

  const exact = (label, a, b) => {
    const r = compareExactValues(a, b);
    if (!r.ok) throw new Error(`quality-tier parity: ${label}: ${r.failures} values differ (first ${r.firstIndex})`);
  };
  device.pushErrorScope('validation');
  const rows = [];
  let exactChecks = 0;
  const failures = [];
  const worst = { medium: {}, low: {} };
  try {
    for (const c of CASES) {
      const scene = api.createScene(c.scene);
      const input = { ...c.options, scene: scene, dpr: c.dpr, geometryGeneration: 1 };
      // 1. full tier == no quality; and the reference images
      const plain = makeTarget(), toggled = makeTarget();
      try {
        plain.pipeline.render(input);
        const fullImage = await plain.image();
        const fullVisibility = await plain.visibility();
        toggled.pipeline.render({ ...input, quality: api.RENDER_QUALITY_TIERS.full });
        exact(`${c.id} full tier vs no quality`, await toggled.image(), fullImage);
        exactChecks++;
        const width = plain.canvas.width;
        for (const tier of ['medium', 'low']) {
          const stats = toggled.pipeline.render({ ...input, quality: api.RENDER_QUALITY_TIERS[tier] });
          if (stats.quality.shadowScale !== api.RENDER_QUALITY_TIERS[tier].shadowScale) throw new Error(`quality-tier parity: ${c.id} ${tier}: quality not applied`);
          const image = await toggled.image();
          const visibility = await toggled.visibility();
          // determinism: a fresh pipeline at the same tier
          const again = makeTarget();
          try {
            again.pipeline.render({ ...input, quality: api.RENDER_QUALITY_TIERS[tier] });
            exact(`${c.id} ${tier} twice`, await again.image(), image);
            exactChecks++;
          } finally {
            again.dispose();
          }
          const report = compareInteractiveTier({ fullImage, image, fullVisibility, visibility, width }, INTERACTIVE_TIER_POLICY[tier]);
          rows.push({ id: c.id, tier, ...report.measured, ok: report.ok });
          for (const key of ['visibilityMean', 'visibilityOverFraction', 'imageMean', 'imageOverFraction', 'imageMax', 'coverageMismatches']) {
            worst[tier][key] = Math.max(worst[tier][key] ?? 0, report.measured[key]);
          }
          if (!report.ok) failures.push(`${c.id} ${tier}: ${report.problems.join('; ')}`);
        }
        // back to full: exactly the plain pipeline's frame
        toggled.pipeline.render(input);
        exact(`${c.id} full after lighter tiers`, await toggled.image(), fullImage);
        exactChecks++;
      } finally {
        plain.dispose();
        toggled.dispose();
      }
    }
  } finally {
    const error = await device.popErrorScope();
    if (error) throw new Error(`quality-tier parity: ${error.message}`);
  }
  if (failures.length > 0) {
    throw new Error(`quality-tier parity: outside the interactive-tier rule: ${failures.join(' | ')} :: measured ${JSON.stringify(rows)}`);
  }
  return { cases: CASES.length, exactChecks, worst, rows, policy: INTERACTIVE_TIER_POLICY };
}

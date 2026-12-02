import { describe, expect, it } from "vitest";
import { HostBuffer } from "./buffer";
import { computeVisibility, prepareShadowContext } from "./shadow";
import {
  ALLOWED_SHADOW_SAMPLES,
  DEFAULT_SHADOW_SAMPLES,
  SHADOW_MAX_SAMPLES,
  SHADOW_SWEEP_ELEVATIONS,
  computeShadowSweepDirections,
  sanitizeAngularRadius,
  sanitizeShadowSamples,
} from "./shadow-sampling";
import { createScene } from "./scene";
import type { Scene } from "./scene";
import { encodeScene, parseHeader } from "./gpu/encode";
import { validateEncodedScene } from "./gpu/validate";
import {
  heightInputsMatchScene,
  registerHeightInputProvenance,
} from "./gpu/height-inputs";

/**
 * #41 area-light soft-shadow tests.
 *
 * Fixture: a FLAT receiver plane (z = 0 everywhere) plus a synthetic caster
 * field with a raised slab. The slab height IS the caster/receiver
 * separation, so raising it widens the penumbra ring around the cast
 * shadow.
 */

const LIGHT_FROM_RIGHT = { x: 0.70710678, y: 0, z: 0.70710678 }; // 45 degrees, +x

function flatReceivers(size = 16): HostBuffer {
  // HostBuffer zero-fills by construction; the receiver plane stays z = 0.
  return new HostBuffer({ width: size, height: size, channels: 1, format: "f32" });
}

function slabCaster(size = 16, x0 = 8, x1 = 13, y0 = 6, y1 = 9, top = 6): HostBuffer {
  const buf = new HostBuffer({ width: size, height: size, channels: 1, format: "f32" });
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      buf.set(x, y, 0, x >= x0 && x <= x1 && y >= y0 && y <= y1 ? top : 0);
    }
  }
  return buf;
}

/** A single casting slab surface for scene-level tests. */
function slabSurface(overrides: Record<string, unknown> = {}) {
  return {
    id: "slab",
    position: { x: 8, y: 2 },
    size: { x: 6, y: 2 },
    elevation: 6,
    shape: { kind: "roundedRect", radius: 0 } as const,
    profile: { kind: "flat" } as const,
    material: "silicone",
    castsShadow: true,
    receivesShadow: true,
    ...overrides,
  };
}

function sceneWithLight(
  direction: { x: number; y: number; z: number },
  angularRadius?: number,
): Scene {
  return createScene({
    width: 16,
    height: 16,
    light: { direction, intensity: 1, angularRadius },
  });
}

function toArray(vis: HostBuffer): number[] {
  const out: number[] = [];
  for (let y = 0; y < vis.spec.height; y++) {
    for (let x = 0; x < vis.spec.width; x++) {
      out.push(vis.get(x, y, 0));
    }
  }
  return out;
}

function countPartial(vis: HostBuffer): number {
  return toArray(vis).filter((v) => v > 0 && v < 1).length;
}

describe("shadow-sampling — deterministic cone construction", () => {
  it("sanitizes sample counts to the documented candidates", () => {
    expect(sanitizeShadowSamples(undefined)).toBe(DEFAULT_SHADOW_SAMPLES);
    expect(sanitizeShadowSamples(Number.NaN)).toBe(DEFAULT_SHADOW_SAMPLES);
    expect(sanitizeShadowSamples(3)).toBe(DEFAULT_SHADOW_SAMPLES);
    expect(sanitizeShadowSamples(5.5)).toBe(DEFAULT_SHADOW_SAMPLES);
    expect(sanitizeShadowSamples(32)).toBe(DEFAULT_SHADOW_SAMPLES);
    expect(sanitizeShadowSamples(-8)).toBe(DEFAULT_SHADOW_SAMPLES);
    for (const allowed of ALLOWED_SHADOW_SAMPLES) {
      expect(sanitizeShadowSamples(allowed)).toBe(allowed);
    }
    expect(ALLOWED_SHADOW_SAMPLES).toContain(DEFAULT_SHADOW_SAMPLES);
    expect(Math.max(...ALLOWED_SHADOW_SAMPLES)).toBe(SHADOW_MAX_SAMPLES);
  });

  it("sanitizes the angular radius to a finite non-negative f32", () => {
    expect(sanitizeAngularRadius(undefined)).toBe(0);
    expect(sanitizeAngularRadius(Number.NaN)).toBe(0);
    expect(sanitizeAngularRadius(-1)).toBe(0);
    expect(sanitizeAngularRadius(Infinity)).toBe(0);
    expect(sanitizeAngularRadius(0)).toBe(0);
    expect(sanitizeAngularRadius(0.15)).toBe(Math.fround(0.15));
  });

  it("samples the disk with `samples` azimuth sweeps x SHADOW_SWEEP_ELEVATIONS slopes", () => {
    const L = { x: 0.6, y: -0.8 * 0.95, z: 0.3 };
    const n = Math.hypot(L.x, L.y, L.z);
    const light = { x: L.x / n, y: L.y / n, z: L.z / n };
    const hxy = Math.hypot(light.x, light.y);
    const centerSlope = light.z / hxy;
    for (const samples of [4, 8, 16]) {
      const dirs = computeShadowSweepDirections(light, 0.05, samples);
      expect(dirs).toHaveLength(samples);
      const azimuths = dirs.map((d) => Math.atan2(d.dirY, d.dirX));
      const center = Math.atan2(light.y, light.x);
      for (const d of dirs) {
        expect(Math.hypot(d.dirX, d.dirY)).toBeCloseTo(1, 12);
        expect(d.slopes).toHaveLength(SHADOW_SWEEP_ELEVATIONS);
        // slopes increase with the elevation index (the coverage interpolation relies on it)
        for (let e = 1; e < d.slopes.length; e++) expect(d.slopes[e]).toBeGreaterThan(d.slopes[e - 1]);
      }
      // the strips are symmetric about the light azimuth and inside the cone
      const offsets = azimuths.map((a) => a - center).sort((p, q) => p - q);
      for (let i = 0; i < samples; i++) {
        expect(offsets[i]).toBeCloseTo(-offsets[samples - 1 - i], 9);
        expect(Math.abs(offsets[i])).toBeLessThan(0.05 / hxy + 1e-9);
      }
      // the middle elevations bracket the center slope
      const mid = dirs[Math.floor(samples / 2)];
      expect(Math.min(...mid.slopes)).toBeLessThan(centerSlope);
      expect(Math.max(...mid.slopes)).toBeGreaterThan(centerSlope);
    }
    // deterministic
    expect(computeShadowSweepDirections(light, 0.05, 8)).toEqual(computeShadowSweepDirections(light, 0.05, 8));
  });

  it("collapses to one sweep along the light on the hard path", () => {
    for (const [radius, samples] of [[0, 8], [0.1, 1]] as const) {
      const dirs = computeShadowSweepDirections(LIGHT_FROM_RIGHT, radius, samples);
      expect(dirs).toHaveLength(1);
      expect(dirs[0].dirX).toBeCloseTo(1, 12);
      expect(dirs[0].dirY).toBe(0);
      expect(dirs[0].slopes).toHaveLength(1);
      expect(dirs[0].slopes[0]).toBeCloseTo(1, 6);
    }
    // a vertical light has no horizontal direction: one lit sample
    const vertical = computeShadowSweepDirections({ x: 0, y: 0, z: 1 }, 0, 1);
    expect(vertical).toHaveLength(1);
    expect(vertical[0].horizontal).toBe(0);
  });

  it("derives production sweeps from the canonical f32 light direction (#5)", () => {
    // The x component carries sub-f32 precision, so the raw f64 direction
    // and the encoded header's f32 direction genuinely differ.
    const scene = createScene({
      width: 16,
      height: 16,
      light: {
        direction: { x: 0.30000000000000004, y: 0.1, z: Math.sqrt(1 - 0.1) },
        intensity: 1,
        angularRadius: Math.fround(0.15),
      },
    });
    const ctx = prepareShadowContext(scene, flatReceivers(), { samples: 8 });
    const header = parseHeader(encodeScene(scene, 1).bytes);
    const expected = computeShadowSweepDirections(header.lightDirection, Math.fround(0.15), 8);
    expect(ctx.plan.sweeps).toHaveLength(expected.length);
    expect(ctx.lx).toBe(header.lightDirection.x);
    expect(ctx.ly).toBe(header.lightDirection.y);
    expect(ctx.lz).toBe(header.lightDirection.z);
  });

  it("sanitizes hostile angular radii so createScene -> encode -> validate always holds (#6)", () => {
    const hostile = [
      Number.NaN,
      Infinity,
      -Infinity,
      -1,
      -1e-9,
      1e300,
      Number.MAX_VALUE, // finite in f64, overflows to Infinity in f32
    ];
    for (const raw of hostile) {
      const scene = createScene({
        width: 16,
        height: 16,
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: raw },
      });
      expect(scene.light.angularRadius).toBe(0);
      const validation = validateEncodedScene(encodeScene(scene, 1).bytes);
      expect(validation.ok).toBe(true);
    }
    // a large-but-f32-representable value survives verbatim (f32 max ~3.4e38)
    const large = createScene({
      width: 16,
      height: 16,
      light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: 3e38 },
    });
    expect(large.light.angularRadius).toBe(Math.fround(3e38));
    expect(validateEncodedScene(encodeScene(large, 1).bytes).ok).toBe(true);
    // a valid value survives the f32 round-trip
    const ok = createScene({
      width: 16,
      height: 16,
      light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: 0.2 },
    });
    expect(ok.light.angularRadius).toBe(Math.fround(0.2));
    expect(validateEncodedScene(encodeScene(ok, 1).bytes).ok).toBe(true);
  });

  it("authorizes retained height fields across an angular-radius-only change (#4)", () => {
    const hardBytes = encodeScene(
      createScene({
        width: 16,
        height: 16,
        surfaces: [slabSurface()],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1 },
      }),
      1,
    ).bytes;
    const softBytes = encodeScene(
      createScene({
        width: 16,
        height: 16,
        surfaces: [slabSurface()],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: Math.fround(0.2) },
      }),
      1,
    ).bytes;
    const validation = validateEncodedScene(hardBytes);
    expect(validation.ok).toBe(true);
    const provenance = { sceneBytes: hardBytes };
    registerHeightInputProvenance(provenance);
    // the ONLY differing byte is the header's angular radius: the retained
    // height/caster/objectId fields are authorized for the soft upload
    expect(heightInputsMatchScene(provenance, softBytes)).toBe(true);
    // a geometry change is never authorized
    const movedBytes = encodeScene(
      createScene({
        width: 16,
        height: 16,
        surfaces: [slabSurface({ position: { x: 9, y: 2 } })],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: Math.fround(0.2) },
      }),
      1,
    ).bytes;
    expect(heightInputsMatchScene(provenance, movedBytes)).toBe(false);
  });
});

describe("hard-shadow compatibility (#17 semantics unchanged)", () => {
  it("keeps the hard path byte-identical regardless of the sample count", () => {
    const receivers = flatReceivers();
    const caster = slabCaster();
    const scene = sceneWithLight(LIGHT_FROM_RIGHT); // angularRadius absent -> 0
    const legacy = computeVisibility(scene, receivers, { casterHeight: caster });
    for (const samples of [undefined, 1, 4, 8, 16] as const) {
      const withSamples = computeVisibility(scene, receivers, {
        casterHeight: caster,
        samples,
      });
      expect(toArray(withSamples)).toEqual(toArray(legacy));
    }
    // every texel is exactly lit or occluded
    for (const v of toArray(legacy)) {
      expect(v === 0 || v === 1).toBe(true);
    }
  });

  it("selects the hard path whenever the prepared context has no light size", () => {
    const ctx = prepareShadowContext(sceneWithLight(LIGHT_FROM_RIGHT), flatReceivers(), {
      samples: 16,
    });
    expect(ctx.angularRadius).toBe(0);
    expect(ctx.samples).toBe(1);
    expect(ctx.plan.sweeps).toHaveLength(1);
    expect(ctx.plan.elevations).toBe(1);
    expect(ctx.plan.totalSamples).toBe(1);
    // an explicit positive radius arms the disk sampling
    const soft = prepareShadowContext(
      sceneWithLight(LIGHT_FROM_RIGHT, 0.15),
      flatReceivers(),
      { samples: 8 },
    );
    expect(soft.angularRadius).toBe(Math.fround(0.15));
    expect(soft.samples).toBe(8);
    expect(soft.plan.sweeps).toHaveLength(8);
    expect(soft.plan.totalSamples).toBe(8 * SHADOW_SWEEP_ELEVATIONS);
  });
});

describe("#41 soft visibility on the slab fixture", () => {
  it("produces continuous values in [0, 1] with a real penumbra ring", () => {
    const receivers = flatReceivers();
    const caster = slabCaster();
    const vis = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, {
      casterHeight: caster,
      samples: 8,
    });
    const values = toArray(vis);
    for (const v of values) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    // a genuine penumbra: strictly intermediate texels exist
    expect(countPartial(vis)).toBeGreaterThan(0);
    // fully occluded core pixels still exist near the caster
    expect(Math.min(...values)).toBe(0);
    // far-lit regions stay exactly lit
    expect(values).toContain(1);
  });

  it("widens the penumbra as the caster/receiver separation grows", () => {
    const receivers = flatReceivers();
    const low = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.25), receivers, {
      casterHeight: slabCaster(16, 8, 13, 6, 9, 4),
      samples: 8,
    });
    const high = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.25), receivers, {
      casterHeight: slabCaster(16, 8, 13, 6, 9, 10),
      samples: 8,
    });
    expect(countPartial(high)).toBeGreaterThan(countPartial(low));
  });

  it("is deterministic: identical inputs produce identical buffers", () => {
    const receivers = flatReceivers();
    const options = {
      casterHeight: slabCaster(),
      samples: 8 as const,
    };
    const a = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, options);
    const b = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, options);
    expect(toArray(b)).toEqual(toArray(a));
  });

  it("converges toward the hard result as the radius shrinks", () => {
    const receivers = flatReceivers();
    const caster = slabCaster();
    const sceneHard = sceneWithLight(LIGHT_FROM_RIGHT, 0);
    const hard = toArray(computeVisibility(sceneHard, receivers, { casterHeight: caster }));
    const tiny = toArray(
      computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, Math.fround(0.01)), receivers, {
        casterHeight: caster,
        samples: 8,
      }),
    );
    let differing = 0;
    for (let i = 0; i < hard.length; i++) {
      if (Math.abs(hard[i] - tiny[i]) > 1e-6) {
        differing += 1;
      }
    }
    // only the penumbra band may differ — most of the plane is identical
    expect(differing).toBeLessThan(hard.length / 4);
  });
});

describe("sweep soft visibility values", () => {
  it("is a continuous coverage fraction: penumbra texels take more than samples+1 levels", () => {
    const receivers = flatReceivers(48);
    const caster = slabCaster(48, 30, 40, 18, 30, 8);
    const vis = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, {
      casterHeight: caster,
      samples: 4,
    });
    const levels = new Set(toArray(vis));
    // the elevation coverage is interpolated, so the penumbra is not limited
    // to the 4 x 4 + 1 sample-count levels
    expect(levels.size).toBeGreaterThan(4 * SHADOW_SWEEP_ELEVATIONS + 1);
  });
});

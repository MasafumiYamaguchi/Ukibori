import { describe, expect, it } from "vitest";
import { HostBuffer } from "./buffer";
import { computeDecimatedVisibility, computeVisibility, prepareShadowContext } from "./shadow";
import {
  ALLOWED_SHADOW_SAMPLES,
  DEFAULT_SHADOW_RESOLUTION,
  DEFAULT_SHADOW_SAMPLES,
  KERNEL_VARIANT_ROTATION,
  SHADOW_KERNEL_VARIANTS,
  SHADOW_MAX_SAMPLES,
  computeSoftSampleDirectionVariants,
  computeSoftSampleDirections,
  sanitizeAngularRadius,
  decimatedExtent,
  sanitizeShadowResolution,
  sanitizeShadowSamples,
  shadowDecimation,
  softKernelVariant,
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

  it("computes deterministic unit-length directions shared by both backends", () => {
    const dirs = computeSoftSampleDirections(LIGHT_FROM_RIGHT, Math.fround(0.15), 8);
    expect(dirs).toHaveLength(8 * 3);
    for (let i = 0; i < 8; i++) {
      const len = Math.hypot(dirs[i * 3], dirs[i * 3 + 1], dirs[i * 3 + 2]);
      // f32 rounding of each component keeps the norm within ~1e-6 of 1.
      expect(Math.abs(len - 1)).toBeLessThan(1e-6);
    }
    const again = computeSoftSampleDirections(LIGHT_FROM_RIGHT, Math.fround(0.15), 8);
    expect(Array.from(dirs)).toEqual(Array.from(again));
  });

  it("collapses to the light direction itself when the radius is zero", () => {
    const dirs = computeSoftSampleDirections(LIGHT_FROM_RIGHT, 0, 4);
    for (let i = 0; i < 4; i++) {
      expect(dirs[i * 3]).toBe(Math.fround(LIGHT_FROM_RIGHT.x));
      expect(dirs[i * 3 + 1]).toBe(Math.fround(LIGHT_FROM_RIGHT.y));
      expect(dirs[i * 3 + 2]).toBe(Math.fround(LIGHT_FROM_RIGHT.z));
    }
  });

  it("derives production cone directions from the canonical f32 light direction (#5)", () => {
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
    // The GPU consumes the ENCODED header's fround'ed components; the
    // production CPU path must derive its cone from the SAME values.
    const header = parseHeader(encodeScene(scene, 1).bytes);
    const expected = computeSoftSampleDirections(
      header.lightDirection,
      Math.fround(0.15),
      8,
    );
    expect(Array.from(ctx.sampleDirs!)).toEqual(Array.from(expected));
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

  it("selects the hard path whenever the prepared context has no cone", () => {
    const ctx = prepareShadowContext(sceneWithLight(LIGHT_FROM_RIGHT), flatReceivers(), {
      samples: 16,
    });
    expect(ctx.angularRadius).toBe(0);
    expect(ctx.sampleDirs).toBeNull();
    expect(ctx.samples).toBe(1);
    // an explicit positive radius arms the cone
    const soft = prepareShadowContext(
      sceneWithLight(LIGHT_FROM_RIGHT, 0.15),
      flatReceivers(),
      { samples: 8 },
    );
    expect(soft.angularRadius).toBe(Math.fround(0.15));
    expect(soft.samples).toBe(8);
    expect(soft.sampleDirs).not.toBeNull();
    expect(soft.sampleDirs).toHaveLength(8 * 3);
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

describe("#43 kernel-variant decorrelation", () => {
  it("rotates the Vogel pattern into SHADOW_KERNEL_VARIANTS distinct f32 variants", () => {
    const dirs0 = computeSoftSampleDirections(LIGHT_FROM_RIGHT, Math.fround(0.15), 8, 0);
    expect(KERNEL_VARIANT_ROTATION).toBeCloseTo((Math.PI * 2) / SHADOW_KERNEL_VARIANTS, 12);
    const variants = computeSoftSampleDirectionVariants(LIGHT_FROM_RIGHT, Math.fround(0.15), 8);
    expect(variants).toHaveLength(SHADOW_KERNEL_VARIANTS);
    for (let v = 0; v < SHADOW_KERNEL_VARIANTS; v++) {
      expect(variants[v]).toHaveLength(8 * 3);
      // variant 0 reproduces the unrotated #41 pattern bit-for-bit
      if (v === 0) {
        expect(Array.from(variants[0])).toEqual(Array.from(dirs0));
      }
      // all variants are unit-length f32 directions
      for (let i = 0; i < 8; i++) {
        const len = Math.hypot(variants[v][i * 3], variants[v][i * 3 + 1], variants[v][i * 3 + 2]);
        expect(Math.abs(len - 1)).toBeLessThan(1e-6);
      }
      // consecutive variants differ in at least one direction component
      if (v > 0) {
        let differs = false;
        for (let i = 0; i < 8 * 3 && !differs; i++) {
          differs = variants[v][i] !== variants[v - 1][i];
        }
        expect(differs).toBe(true);
      }
    }
  });

  it("hashes render texels to a deterministic, well-mixed variant", () => {
    // deterministic: same (x, y) -> same variant
    expect(softKernelVariant(3, 7)).toBe(softKernelVariant(3, 7));
    // the hash covers every variant and neighboring texels do not all share
    // one orientation
    const seen = new Set<number>();
    let neighborsShare = 0;
    const samples = 200;
    for (let i = 0; i < samples; i++) {
      const x = (i * 7) % 40;
      const y = (i * 13) % 40;
      seen.add(softKernelVariant(x, y));
      if (softKernelVariant(x, y) === softKernelVariant(x + 1, y)) {
        neighborsShare += 1;
      }
    }
    expect(seen.size).toBeGreaterThanOrEqual(SHADOW_KERNEL_VARIANTS - 1);
    // a 1-in-8 chance per neighbor pair: 200 pairs sharing > 60 would be a
    // 60+ sigma deviation from uniformity
    expect(neighborsShare).toBeLessThan(200 * 0.3);
  });

  it("keeps raw visibility a valid k/n dyadic fraction on the soft path", () => {
    const receivers = flatReceivers();
    const caster = slabCaster();
    for (const samples of [4, 8, 16]) {
      const vis = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, {
        casterHeight: caster,
        samples,
      });
      for (const v of toArray(vis)) {
        const fraction = v * samples;
        expect(Number.isInteger(fraction)).toBe(true);
        expect(fraction).toBeGreaterThanOrEqual(0);
        expect(fraction).toBeLessThanOrEqual(samples);
      }
    }
  });

  it("is deterministic across repeated identical dispatches (no frame-dependent seed)", () => {
    const receivers = flatReceivers();
    const options = { casterHeight: slabCaster(), samples: 8 as const };
    const a = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, options);
    const b = computeVisibility(sceneWithLight(LIGHT_FROM_RIGHT, 0.2), receivers, options);
    expect(toArray(b)).toEqual(toArray(a));
  });

  it("exposes the per-texel variant through the prepared context", () => {
    const receivers = flatReceivers();
    const scene = sceneWithLight(LIGHT_FROM_RIGHT, 0.2);
    const ctx = prepareShadowContext(scene, receivers, { samples: 8 });
    expect(ctx.sampleDirVariants).not.toBeNull();
    expect(ctx.sampleDirVariants).toHaveLength(SHADOW_KERNEL_VARIANTS);
    expect(ctx.sampleDirs).toBe(ctx.sampleDirVariants![0]);
    // hard paths never build variants
    const hard = prepareShadowContext(sceneWithLight(LIGHT_FROM_RIGHT, 0), receivers, { samples: 8 });
    expect(hard.sampleDirVariants).toBeNull();
  });
});

describe("half-resolution soft raster (decimated march)", () => {
  it("sanitizes the resolution and selects decimation 2 only on the soft path", () => {
    expect(DEFAULT_SHADOW_SAMPLES).toBe(4);
    expect(DEFAULT_SHADOW_RESOLUTION).toBe("half");
    expect(sanitizeShadowResolution(undefined)).toBe("half");
    expect(sanitizeShadowResolution("full")).toBe("full");
    expect(sanitizeShadowResolution("FULL")).toBe("half");
    expect(sanitizeShadowResolution(2)).toBe("half");
    expect(shadowDecimation(0.1, 4, "half")).toBe(2);
    expect(shadowDecimation(0.1, 4, "full")).toBe(1);
    expect(shadowDecimation(0, 4, "half")).toBe(1);
    expect(shadowDecimation(0.1, 1, "half")).toBe(1);
    expect(decimatedExtent(9, 2)).toBe(5);
    expect(decimatedExtent(8, 2)).toBe(4);
    expect(decimatedExtent(1, 2)).toBe(1);
    expect(decimatedExtent(7, 1)).toBe(7);
  });

  it("equals the full-resolution value at every even render texel (DPR, odd extents, caster field, receivers)", () => {
    for (const [size, dpr] of [[16, 1], [15, 1], [17, 1.5], [13, 2]] as const) {
      const height = flatReceivers(size);
      const caster = slabCaster(size, 5, 10, 4, 8, 5);
      // a non-receiving surface owner on a few texels exercises the
      // receivesShadow rule at representative texels
      const objectId = new HostBuffer({ width: size, height: size, channels: 1, format: "u32" });
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          objectId.set(x, y, 0, x < 3 && y < 3 ? 1 : 0xffffffff);
        }
      }
      const scene = createScene({
        width: size,
        height: size,
        surfaces: [slabSurface(), slabSurface({ id: "deaf", receivesShadow: false })],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: 0.15 },
      });
      for (const samples of [4, 8]) {
        const options = { samples, dpr, casterHeight: caster, objectId };
        const full = computeVisibility(scene, height, options);
        const low = computeDecimatedVisibility(scene, height, options, 2);
        expect(low.spec.width).toBe(Math.ceil(size / 2));
        expect(low.spec.height).toBe(Math.ceil(size / 2));
        for (let ly = 0; ly < low.spec.height; ly++) {
          for (let lx = 0; lx < low.spec.width; lx++) {
            expect(low.get(lx, ly, 0)).toBe(full.get(2 * lx, 2 * ly, 0));
          }
        }
        expect(Array.from(computeDecimatedVisibility(scene, height, options, 1).data)).toEqual(
          Array.from(full.data),
        );
      }
    }
  });

  it("rejects a non-positive or fractional decimation", () => {
    const scene = createScene({ width: 4, height: 4, surfaces: [], light: { direction: LIGHT_FROM_RIGHT, intensity: 1 } });
    for (const d of [0, -1, 1.5]) {
      expect(() => computeDecimatedVisibility(scene, flatReceivers(4), {}, d)).toThrow(/decimation/);
    }
  });
});

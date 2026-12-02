import { describe, expect, it } from "vitest";
import { HostBuffer } from "./buffer";
import { composeCasterHeightField, composeSdfHeightField } from "./geometry";
import { computeVisibility, prepareShadowContext, sweepCoverage } from "./shadow";
import {
  SHADOW_SLOPE_ONE,
  SHADOW_SWEEP_ELEVATIONS,
  planShadowSweeps,
  computeShadowSweepDirections,
  sweepLineFraction,
  sweepLineOffset,
} from "./shadow-sampling";
import type { ShadowSweepPlan } from "./shadow-sampling";
import { createScene } from "./scene";
import type { Scene } from "./scene";
import { sampledShadowHaloUnion } from "./gpu/tiles";

/**
 * Phase 3-1 sweep shadow tests: the running-maximum sweep (`computeVisibility`)
 * against a brute-force per-receiver evaluation of the same discrete
 * definition, the maxDistance window boundary, light rotations, DPR, mask
 * casters, the floor, hard/soft and the partial-planner halo.
 */

function field(width: number, height: number, fn: (x: number, y: number) => number): HostBuffer {
  const buf = new HostBuffer({ width, height, channels: 1, format: "f32" });
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) buf.set(x, y, 0, fn(x, y));
  return buf;
}

function sceneWith(width: number, height: number, direction: { x: number; y: number; z: number }, angularRadius = 0): Scene {
  const n = Math.hypot(direction.x, direction.y, direction.z);
  return createScene({
    width,
    height,
    light: { direction: { x: direction.x / n, y: direction.y / n, z: direction.z / n }, intensity: 1, angularRadius },
  });
}

/** Deterministic pseudo-random height field: sparse posts of varied heights on a floor. */
function postsField(width: number, height: number, seed: number): HostBuffer {
  let s = seed >>> 0;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
  const values = new Float32Array(width * height);
  for (let k = 0; k < 6; k++) {
    const cx = Math.floor(rand() * width);
    const cy = Math.floor(rand() * height);
    const r = 1 + Math.floor(rand() * 3);
    const h = 2 + rand() * 20;
    for (let y = Math.max(0, cy - r); y <= Math.min(height - 1, cy + r); y++) {
      for (let x = Math.max(0, cx - r); x <= Math.min(width - 1, cx + r); x++) {
        values[y * width + x] = Math.max(values[y * width + x], Math.fround(h));
      }
    }
  }
  return field(width, height, (x, y) => values[y * width + x]);
}

/**
 * Brute force of the discrete sweep definition for one receiver texel: walk
 * the receiver's own line upstream and evaluate the margins of every
 * elevation directly (no running maximum), then the coverage.
 */
function bruteForce(scene: Scene, height: HostBuffer, caster: HostBuffer, options: { dpr?: number; maxDistance?: number; samples?: number; bias?: number }): Float64Array {
  const ctx = prepareShadowContext(scene, height, { ...options, casterHeight: caster });
  const { width, height: h } = height.spec;
  const visible = new Float64Array(width * h).fill(ctx.plan.litSamples * 255);
  for (const sweep of ctx.plan.sweeps) {
    accumulate(sweep, ctx.bias, height, caster, visible);
  }
  for (let g = 0; g < visible.length; g++) visible[g] = Math.fround(visible[g] / (ctx.plan.totalSamples * 255));
  return visible;
}

function accumulate(sweep: ShadowSweepPlan, bias: number, height: HostBuffer, caster: HostBuffer, visible: Float64Array): void {
  const { width, height: h } = height.spec;
  const majorExtent = sweep.xMajor ? width : h;
  const minorExtent = sweep.xMajor ? h : width;
  const at = (buf: HostBuffer, a: number, r: number) => (sweep.xMajor ? buf.get(a, r, 0) : buf.get(r, a, 0));
  const E = sweep.slopeSteps.length;
  for (let a = 0; a < majorExtent; a++) {
    const j = sweep.up ? majorExtent - 1 - a : a;
    for (let r = 0; r < minorExtent; r++) {
      const l = r - sweepLineOffset(sweep.slopeFixed, a);
      const threshold = at(height, a, r) + bias;
      const margins = new Float64Array(E).fill(-Infinity);
      for (let jj = 0; jj < j; jj++) {
        if (sweep.window !== 0 && j - jj > sweep.window) continue;
        const aa = sweep.up ? majorExtent - 1 - jj : jj;
        const rr = l + sweepLineOffset(sweep.slopeFixed, aa);
        const fy = Math.fround(rr - 0.5 + sweepLineFraction(sweep.slopeFixed, aa));
        if (!(fy >= 0 && fy <= minorExtent - 1)) continue;
        const y0 = Math.floor(fy);
        const y1 = Math.min(y0 + 1, minorExtent - 1);
        const c0 = at(caster, aa, y0);
        const c1 = at(caster, aa, y1);
        const sample = c0 + (c1 - c0) * (fy - y0);
        for (let e = 0; e < E; e++) {
          const p = sample + sweep.slopeSteps[e] * jj;
          if (p > margins[e]) margins[e] = p;
        }
      }
      for (let e = 0; e < E; e++) margins[e] = margins[e] - (threshold + sweep.slopeSteps[e] * j);
      const g = sweep.xMajor ? r * width + a : a * width + r;
      visible[g] += E * (255 - sweepCoverage(margins));
    }
  }
}

function toArray(buf: HostBuffer): number[] {
  return Array.from(buf.data as Float32Array);
}

function countShadowed(values: ArrayLike<number>): number {
  let n = 0;
  for (let i = 0; i < values.length; i++) if (values[i] < 1) n += 1;
  return n;
}

const DIRECTIONS = [
  { x: 1, y: 0, z: 0.4 }, // axis +x
  { x: -1, y: 0, z: 0.4 }, // axis -x
  { x: 0, y: 1, z: 0.4 }, // axis +y
  { x: 0, y: -1, z: 0.4 }, // axis -y
  { x: 1, y: 1, z: 0.5 }, // diagonal
  { x: -1, y: 1, z: 0.5 },
  { x: -0.6, y: -0.8, z: 0.32 }, // the sundial rough's light
  { x: 0.9, y: -0.35, z: 0.25 },
  { x: -0.3, y: 0.95, z: 0.6 },
];

describe("sweep visibility equals the brute-force discrete definition", () => {
  for (const [index, direction] of DIRECTIONS.entries()) {
    it(`direction ${JSON.stringify(direction)}: hard, soft, windowed, DPR`, () => {
      const configs = [
        { w: 29, h: 23, dpr: 1, radius: 0, options: {} },
        { w: 29, h: 23, dpr: 1, radius: 0.08, options: { samples: 4 } },
        { w: 31, h: 26, dpr: 1.5, radius: 0.05, options: { samples: 8, maxDistance: 9 } },
        { w: 27, h: 33, dpr: 2, radius: 0, options: { maxDistance: 6 } },
      ];
      for (const c of configs) {
        const height = postsField(c.w, c.h, 17 + index);
        const caster = postsField(c.w, c.h, 17 + index);
        const scene = sceneWith(c.w, c.h, direction, c.radius);
        const sweep = computeVisibility(scene, height, { ...c.options, dpr: c.dpr, casterHeight: caster });
        const brute = bruteForce(scene, height, caster, { ...c.options, dpr: c.dpr });
        expect(toArray(sweep)).toEqual(Array.from(brute));
      }
    });
  }

  it("the hard path is binary and the soft path is a fraction in [0, 1]", () => {
    const height = postsField(32, 24, 5);
    const hard = toArray(computeVisibility(sceneWith(32, 24, { x: -0.6, y: -0.8, z: 0.32 }), height));
    expect(hard.every((v) => v === 0 || v === 1)).toBe(true);
    expect(countShadowed(hard)).toBeGreaterThan(0);
    const soft = toArray(computeVisibility(sceneWith(32, 24, { x: -0.6, y: -0.8, z: 0.32 }, 0.06), height, { samples: 4 }));
    expect(soft.every((v) => v >= 0 && v <= 1)).toBe(true);
    expect(soft.some((v) => v > 0 && v < 1)).toBe(true);
  });
});

describe("maxDistance window", () => {
  // a single tall post at x = 4 on a 40 x 3 floor, light along +x... the
  // receivers are downstream (smaller x is farther from the light at -x)
  const W = 40;
  const post = (x: number, y: number) => (x === 4 ? 30 : 0);
  const light = { x: -1, y: 0, z: 0.2 }; // the light is toward -x: shadows fall toward +x

  it("counts an occluder exactly `window` steps upstream and drops it one step farther", () => {
    const height = field(W, 3, post);
    const scene = sceneWith(W, 3, light);
    // a hard sweep along x at dpr 1: one walk step = 1 scene unit, reach =
    // maxDistance * |xy| (|xy| = 1 / hypot(1, 0.2))
    const xy = 1 / Math.hypot(1, 0.2);
    for (const steps of [3, 7, 12]) {
      const vis = computeVisibility(scene, height, { maxDistance: (steps + 0.5) / xy });
      const ctx = prepareShadowContext(scene, height, { maxDistance: (steps + 0.5) / xy });
      expect(ctx.plan.sweeps[0].window).toBe(steps);
      // receiver at x = 4 + steps sees the post exactly `steps` steps upstream
      expect(vis.get(4 + steps, 1, 0)).toBe(0);
      expect(vis.get(4 + steps + 1, 1, 0)).toBe(1);
    }
  });

  it("treats a window no caster can use as unbounded (same result, unbounded walk)", () => {
    const height = field(W, 3, (x) => (x === 4 ? 2 : 0));
    const scene = sceneWith(W, 3, light);
    // 2 high posts cannot shadow farther than (2 - 0.5) / 0.2 = 7.5 units
    const ctx = prepareShadowContext(scene, height, { maxDistance: 20 });
    expect(ctx.plan.sweeps[0].window).toBe(0);
    const bounded = planShadowSweeps(
      computeShadowSweepDirections({ x: light.x / Math.hypot(1, 0.2), y: 0, z: light.z / Math.hypot(1, 0.2) }, 0, 1),
      W, 3, 1, 20,
    );
    expect(bounded.sweeps[0].window).toBeGreaterThan(0);
    expect(toArray(computeVisibility(scene, height, { maxDistance: 20 }))).toEqual(
      toArray(computeVisibility(scene, height, { maxDistance: 1e6 })),
    );
  });
});

describe("rotations, DPR, floor and mask casters", () => {
  it("rotating the scene and the light by 90 degrees rotates the shadow (up to the line rounding)", () => {
    const N = 33;
    const base = postsField(N, N, 11);
    const rotated = field(N, N, (x, y) => base.get(y, N - 1 - x, 0));
    const light = { x: -0.7, y: -0.3, z: 0.35 };
    const a = computeVisibility(sceneWith(N, N, light), base);
    // rotating the field by (x, y) -> (N - 1 - y, x) rotates directions by +90 degrees
    const b = computeVisibility(sceneWith(N, N, { x: -light.y, y: light.x, z: light.z }), rotated);
    let differ = 0;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        if (a.get(x, y, 0) !== b.get(N - 1 - y, x, 0)) differ += 1;
      }
    }
    // only edge texels may move (nearest-line rounding at most half a texel)
    expect(differ).toBeLessThan(countShadowed(toArray(a)) * 0.2 + 2);
    expect(Math.abs(countShadowed(toArray(a)) - countShadowed(toArray(b)))).toBeLessThan(N);
  });

  it("keeps the shadow length in scene units at DPR 2", () => {
    const light = { x: -1, y: 0, z: 0.25 };
    const dpr1 = computeVisibility(sceneWith(40, 8, light), field(40, 8, (x) => (x >= 2 && x <= 3 ? 5 : 0)));
    const dpr2 = computeVisibility(
      sceneWith(40, 8, light),
      field(80, 16, (x) => (x >= 4 && x <= 7 ? 5 : 0)),
      { dpr: 2 },
    );
    const len1 = countShadowed(Array.from({ length: 40 }, (_, x) => dpr1.get(x, 4, 0)));
    const len2 = countShadowed(Array.from({ length: 80 }, (_, x) => dpr2.get(x, 8, 0)));
    expect(Math.abs(len2 - 2 * len1)).toBeLessThanOrEqual(2);
  });

  it("the floor receives and a mask (glyph) surface casts through the caster field", () => {
    const alpha = new Float32Array(6 * 6).fill(1);
    const scene = createScene({
      width: 30,
      height: 20,
      surfaces: [
        {
          id: "glyph",
          position: { x: 4, y: 7 },
          size: { x: 6, y: 6 },
          elevation: 0,
          thickness: 8,
          shape: { kind: "mask", mask: { width: 6, height: 6, alpha } },
          profile: { kind: "flat" },
          material: "m",
          castsShadow: true,
          receivesShadow: true,
        },
      ],
      light: { direction: { x: -0.9, y: 0, z: 0.44 }, intensity: 1 },
      materials: { m: { baseColor: { r: 0.8, g: 0.8, b: 0.8 }, roughness: 0.5, metallic: 0 } },
    });
    const composed = composeSdfHeightField(scene);
    const vis = computeVisibility(scene, composed.height, {
      objectId: composed.objectId,
      casterHeight: composeCasterHeightField(scene),
    });
    // the floor right of the glyph (downstream of a light at -x) is shadowed
    expect(vis.get(13, 10, 0)).toBe(0);
    // the floor left of it is lit, and so is the floor far beyond the shadow
    expect(vis.get(1, 10, 0)).toBe(1);
    expect(vis.get(29, 10, 0)).toBe(1);
  });
});

describe("partial planner halo covers every sweep", () => {
  it("widens the center halo by every sweep direction plus the discretization margin", () => {
    const light = { x: -0.6, y: -0.8, z: 0.3 };
    const n = Math.hypot(light.x, light.y, light.z);
    const L = { x: light.x / n, y: light.y / n, z: light.z / n };
    const soft = sampledShadowHaloUnion(L, 0.05, 8, 100, 1);
    const hard = sampledShadowHaloUnion(L, 0, 8, 100, 1);
    for (const key of ["left", "right", "top", "bottom"] as const) {
      expect(soft[key]).toBeGreaterThanOrEqual(hard[key]);
      expect(hard[key]).toBeGreaterThanOrEqual(1);
    }
    for (const d of computeShadowSweepDirections(L, 0.05, 8)) {
      expect(soft.left).toBeGreaterThanOrEqual(100 * Math.max(0, d.dirX * d.horizontal) + 1 - 1e-9);
      expect(soft.top).toBeGreaterThanOrEqual(100 * Math.max(0, d.dirY * d.horizontal) + 1 - 1e-9);
    }
  });
});

describe("sweep coverage interpolation", () => {
  it("is 0 / 255 outside the samples and interpolates the zero crossing between them", () => {
    expect(SHADOW_SWEEP_ELEVATIONS).toBe(4);
    expect(sweepCoverage([-4, -5, -6, -7])).toBe(0);
    expect(sweepCoverage([7, 6, 5, 4])).toBe(255);
    // crossing halfway between samples 1 and 2 -> p = 0.5
    expect(sweepCoverage([3, 1, -1, -3])).toBe(Math.floor(0.5 * 255 + 0.5));
    // hard path: strict comparison
    expect(sweepCoverage([0])).toBe(0);
    expect(sweepCoverage([1e-6])).toBe(255);
  });

  it("uses an exact integer line slope", () => {
    const dirs = computeShadowSweepDirections({ x: 0.8, y: 0.5, z: 0.3 }, 0, 1);
    const plan = planShadowSweeps(dirs, 50, 40, 1, 100);
    expect(Number.isInteger(plan.sweeps[0].slopeFixed)).toBe(true);
    expect(Math.abs(plan.sweeps[0].slopeFixed)).toBeLessThanOrEqual(SHADOW_SLOPE_ONE);
    // every texel of every column belongs to exactly one line
    const sweep = plan.sweeps[0];
    for (let a = 0; a < 50; a++) {
      const seen = new Set<number>();
      for (let n = 0; n < sweep.lineCount; n++) {
        const r = sweep.lineMin + n + sweepLineOffset(sweep.slopeFixed, a);
        if (r >= 0 && r < 40) {
          expect(seen.has(r)).toBe(false);
          seen.add(r);
        }
      }
      expect(seen.size).toBe(40);
    }
  });
});

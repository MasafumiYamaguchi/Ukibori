import { describe, expect, it } from "vitest";
import {
  SHADOW_TILE_PAD,
  SHADOW_TILE_SIZE,
  shadowTileCount,
} from "./shadow-pass-wgsl";

// f32 mirror of the shadow march with and without the caster tile skip. Each
// WGSL operation is rounded with Math.fround in the shader's order, so this
// checks the discrete argument behind the skip (monotone base texel,
// monotone rising threshold, widened-tile bound with rounding slack) on many
// random rays. Numeric GPU parity is the real-adapter browser test.

const f32 = Math.fround;

interface Field {
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
  readonly values: Float32Array;
}

interface Ray {
  readonly px: number;
  readonly py: number;
  readonly rz0: number;
  readonly dx: number;
  readonly dy: number;
  readonly dz: number;
  readonly stepSize: number;
  readonly stepCount: number;
  readonly bias: number;
  readonly maxCasterHeight: number;
}

function sampleCasterHeight(field: Field, sx: number, sy: number): number {
  const fx = Math.min(Math.max(f32(f32(sx * field.dpr) - 0.5), 0), field.width - 1);
  const fy = Math.min(Math.max(f32(f32(sy * field.dpr) - 0.5), 0), field.height - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, field.width - 1);
  const y1 = Math.min(y0 + 1, field.height - 1);
  const tx = f32(fx - x0);
  const ty = f32(fy - y0);
  const v = field.values;
  const v00 = v[y0 * field.width + x0];
  const v10 = v[y0 * field.width + x1];
  const v01 = v[y1 * field.width + x0];
  const v11 = v[y1 * field.width + x1];
  const top = f32(v00 + f32(f32(v10 - v00) * tx));
  const bottom = f32(v01 + f32(f32(v11 - v01) * tx));
  return f32(top + f32(f32(bottom - top) * ty));
}

function casterBaseTexel(field: Field, sx: number, sy: number): [number, number] {
  const fx = Math.min(Math.max(f32(f32(sx * field.dpr) - 0.5), 0), field.width - 1);
  const fy = Math.min(Math.max(f32(f32(sy * field.dpr) - 0.5), 0), field.height - 1);
  return [Math.floor(fx), Math.floor(fy)];
}

function buildTileMax(field: Field): Float32Array {
  const tilesX = shadowTileCount(field.width);
  const tilesY = shadowTileCount(field.height);
  const out = new Float32Array(tilesX * tilesY);
  for (let tile = 0; tile < out.length; tile++) {
    const ox = (tile % tilesX) * SHADOW_TILE_SIZE;
    const oy = Math.floor(tile / tilesX) * SHADOW_TILE_SIZE;
    const xLo = Math.max(ox - SHADOW_TILE_PAD, 0);
    const yLo = Math.max(oy - SHADOW_TILE_PAD, 0);
    const xHi = Math.min(ox + SHADOW_TILE_SIZE - 1 + SHADOW_TILE_PAD, field.width - 1);
    const yHi = Math.min(oy + SHADOW_TILE_SIZE - 1 + SHADOW_TILE_PAD, field.height - 1);
    let highest = -3.4028234663852886e38;
    let magnitude = 0;
    for (let y = yLo; y <= yHi; y++) {
      for (let x = xLo; x <= xHi; x++) {
        const value = field.values[y * field.width + x];
        if (value > highest) highest = value;
        if (Math.abs(value) > magnitude) magnitude = Math.abs(value);
      }
    }
    const slack = f32(f32(magnitude * 2 ** -16) + 2 ** -100);
    out[tile] = f32(highest + slack);
  }
  return out;
}

function inBounds(field: Field, sx: number, sy: number): boolean {
  const dpr = field.dpr;
  return !(
    sx < f32(0.5 / dpr) ||
    sx > f32(f32(field.width - 0.5) / dpr) ||
    sy < f32(0.5 / dpr) ||
    sy > f32(f32(field.height - 0.5) / dpr)
  );
}

/** Historical per-step march (no skip). */
function marchHistorical(field: Field, ray: Ray): boolean {
  const bound = f32(ray.maxCasterHeight + ray.bias);
  for (let k = 1; k <= ray.stepCount; k++) {
    const t = f32(f32(k) * ray.stepSize);
    const sx = f32(ray.px + f32(ray.dx * t));
    const sy = f32(ray.py + f32(ray.dy * t));
    if (!inBounds(field, sx, sy)) return false;
    const rayZ = f32(ray.rz0 + f32(ray.dz * t));
    if (rayZ > bound) return false;
    if (sampleCasterHeight(field, sx, sy) > f32(rayZ + ray.bias)) return true;
  }
  return false;
}

/** Mirror of the WGSL tileSkipLastStep. */
function tileSkipLastStep(
  field: Field,
  ray: Ray,
  sx: number,
  sy: number,
  k: number,
  limit: number,
  tile: [number, number],
): number {
  if (k >= limit) return k;
  const ox = tile[0] * SHADOW_TILE_SIZE;
  const oy = tile[1] * SHADOW_TILE_SIZE;
  const perStep = f32(ray.stepSize * field.dpr);
  const fx = f32(f32(sx * field.dpr) - 0.5);
  const fy = f32(f32(sy * field.dpr) - 0.5);
  let exit = limit - k + 1;
  if (ray.dx > 0) exit = Math.min(exit, Math.ceil(f32(f32(ox + SHADOW_TILE_SIZE - fx) / f32(ray.dx * perStep))));
  else if (ray.dx < 0) exit = Math.min(exit, Math.ceil(f32(f32(fx - ox) / f32(-ray.dx * perStep))));
  if (ray.dy > 0) exit = Math.min(exit, Math.ceil(f32(f32(oy + SHADOW_TILE_SIZE - fy) / f32(ray.dy * perStep))));
  else if (ray.dy < 0) exit = Math.min(exit, Math.ceil(f32(f32(fy - oy) / f32(-ray.dy * perStep))));
  if (!(exit >= 2)) return k;
  const candidate = Math.min(k + exit - 1, limit);
  const ct = f32(f32(candidate) * ray.stepSize);
  const [bx, by] = casterBaseTexel(field, f32(ray.px + f32(ray.dx * ct)), f32(ray.py + f32(ray.dy * ct)));
  if (bx + 1 >= ox && bx <= ox + SHADOW_TILE_SIZE && by + 1 >= oy && by <= oy + SHADOW_TILE_SIZE) {
    return candidate;
  }
  return k;
}

/**
 * Skip march: the historical in-bounds prefix (the WGSL computes it exactly
 * with rayPrefixStepLimit), then the tile skip for rising rays.
 */
function marchWithSkip(field: Field, tiles: Float32Array, ray: Ray): { occluded: boolean; skipped: number } {
  const bound = f32(ray.maxCasterHeight + ray.bias);
  let limit = 0;
  for (let k = 1; k <= ray.stepCount; k++) {
    const t = f32(f32(k) * ray.stepSize);
    if (!inBounds(field, f32(ray.px + f32(ray.dx * t)), f32(ray.py + f32(ray.dy * t)))) break;
    limit = k;
  }
  const tilesX = shadowTileCount(field.width);
  let skipped = 0;
  let k = 1;
  while (k <= limit) {
    const t = f32(f32(k) * ray.stepSize);
    const sx = f32(ray.px + f32(ray.dx * t));
    const sy = f32(ray.py + f32(ray.dy * t));
    const rayZ = f32(ray.rz0 + f32(ray.dz * t));
    if (rayZ > bound) break;
    const threshold = f32(rayZ + ray.bias);
    if (ray.dz >= 0) {
      const [bx, by] = casterBaseTexel(field, sx, sy);
      const tile: [number, number] = [Math.floor(bx / SHADOW_TILE_SIZE), Math.floor(by / SHADOW_TILE_SIZE)];
      if (threshold >= tiles[tile[1] * tilesX + tile[0]]) {
        const last = tileSkipLastStep(field, ray, sx, sy, k, limit, tile);
        // the invariant itself: every skipped step is lit historically
        for (let j = k; j <= last; j++) {
          const tj = f32(f32(j) * ray.stepSize);
          const sample = sampleCasterHeight(field, f32(ray.px + f32(ray.dx * tj)), f32(ray.py + f32(ray.dy * tj)));
          const thresholdJ = f32(f32(ray.rz0 + f32(ray.dz * tj)) + ray.bias);
          if (sample > thresholdJ) {
            throw new Error(`skipped occluding step ${j} (sample ${sample} > ${thresholdJ})`);
          }
        }
        skipped += last - k + 1;
        k = last + 1;
        continue;
      }
    }
    if (sampleCasterHeight(field, sx, sy) > threshold) return { occluded: true, skipped };
    k += 1;
  }
  return { occluded: false, skipped };
}

/** Deterministic xorshift PRNG so failures are reproducible. */
function rng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5;
    state >>>= 0;
    return state / 0x100000000;
  };
}

function postField(rand: () => number, width: number, height: number, dpr: number): Field {
  const values = new Float32Array(width * height);
  // a raised plinth with a step exactly on a tile boundary
  for (let y = 0; y < height; y++) {
    for (let x = SHADOW_TILE_SIZE * 2; x < width; x++) {
      values[y * width + x] = 6;
    }
  }
  // tall thin posts and a few random low blocks
  for (let i = 0; i < 3; i++) {
    const cx = Math.floor(rand() * (width - 4));
    const cy = Math.floor(rand() * (height - 4));
    const h = f32(20 + rand() * 40);
    for (let y = cy; y < cy + 3; y++) for (let x = cx; x < cx + 3; x++) values[y * width + x] = h;
  }
  for (let i = 0; i < 6; i++) {
    const cx = Math.floor(rand() * (width - 8));
    const cy = Math.floor(rand() * (height - 8));
    const h = f32(rand() * 12);
    for (let y = cy; y < cy + 7; y++) for (let x = cx; x < cx + 7; x++) values[y * width + x] = h;
  }
  return { width, height, dpr, values };
}

describe("shadow tile skip — f32 mirror of the WGSL march", () => {
  it("bounds the f32 bilinear sample by the max tap plus the documented slack", () => {
    const rand = rng(7);
    const eps = 2 ** -24;
    for (let i = 0; i < 200000; i++) {
      const scale = 2 ** Math.floor(rand() * 40 - 20);
      const taps = [0, 1, 2, 3].map(() => f32((rand() * 2 - (i % 3 === 0 ? 1 : 0)) * scale));
      // near-equal taps exercise cancellation
      if (i % 5 === 0) taps[1] = f32(taps[0] * (1 + eps * 3));
      const field: Field = { width: 2, height: 2, dpr: 1, values: Float32Array.from(taps) };
      const sx = f32(0.5 + rand());
      const sy = f32(0.5 + rand());
      const sample = sampleCasterHeight(field, sx, sy);
      const highest = Math.max(...taps);
      const magnitude = Math.max(...taps.map(Math.abs));
      // derived bound: V + 10.1 M u, well inside the 2^-16 M slack
      expect(sample).toBeLessThanOrEqual(highest + 10.1 * magnitude * eps);
    }
  });

  it("never skips an occluding step and agrees with the historical march", () => {
    const rand = rng(12345);
    let rays = 0;
    let rising = 0;
    let skippedSteps = 0;
    for (let scene = 0; scene < 12; scene++) {
      const dpr = [0.75, 1, 1.5, 2][scene % 4];
      const width = 61 + Math.floor(rand() * 60); // never a tile multiple by design below
      const height = 47 + Math.floor(rand() * 40);
      const field = postField(rand, width % SHADOW_TILE_SIZE === 0 ? width + 3 : width, height, dpr);
      const tiles = buildTileMax(field);
      let maxCasterHeight = 0;
      for (const value of field.values) maxCasterHeight = Math.max(maxCasterHeight, value);
      for (let r = 0; r < 400; r++) {
        const elevation = ((5 + rand() * 25) * Math.PI) / 180;
        const azimuth = rand() * Math.PI * 2;
        const axis = r % 10 === 0; // axis-aligned rays (dx or dy == 0)
        const dz = f32(r % 7 === 0 ? -Math.sin(elevation) * 0.2 : Math.sin(elevation));
        const xy = Math.sqrt(1 - dz * dz);
        const dx = f32(axis ? (r % 20 === 0 ? xy : 0) : xy * Math.cos(azimuth));
        const dy = f32(axis ? (r % 20 === 0 ? 0 : -xy) : xy * Math.sin(azimuth));
        const tx = Math.floor(rand() * field.width);
        const ty = Math.floor(rand() * field.height);
        const stepSize = f32([0.5, 0.1, 0.3, 0.75][r % 4]);
        const ray: Ray = {
          px: f32(f32(tx + 0.5) / f32(dpr)),
          py: f32(f32(ty + 0.5) / f32(dpr)),
          rz0: field.values[ty * field.width + tx],
          dx,
          dy,
          dz,
          stepSize,
          stepCount: Math.floor(400 / stepSize),
          bias: f32(r % 9 === 0 ? 0 : 0.5),
          maxCasterHeight: f32(maxCasterHeight),
        };
        const expected = marchHistorical(field, ray);
        const actual = marchWithSkip(field, tiles, ray);
        expect(actual.occluded, `scene ${scene} ray ${r}`).toBe(expected);
        rays += 1;
        if (dz >= 0) rising += 1;
        skippedSteps += actual.skipped;
      }
    }
    expect(rays).toBe(4800);
    expect(rising).toBeGreaterThan(4000);
    // the skip must actually fire on these sparse-post fields
    expect(skippedSteps).toBeGreaterThan(rising * 10);
  });
});

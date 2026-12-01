import { describe, expect, it } from "vitest";
import { computeMaskSdf, getMaskSdf, maskFromAscii, sampleMaskSdfAt } from "./mask";

/** read the sdf at an ORIGINAL mask pixel (the grid is padded) */
const at = (sdf: ReturnType<typeof computeMaskSdf>, x: number, y: number): number =>
  sdf.sdf[(y + sdf.pad) * (sdf.width + 2 * sdf.pad) + (x + sdf.pad)];

describe("maskFromAscii", () => {
  it("builds binary alpha from '#' ink", () => {
    const mask = maskFromAscii(["#.", ".#"]);
    expect(mask.width).toBe(2);
    expect(mask.height).toBe(2);
    expect(Array.from(mask.alpha)).toEqual([1, 0, 0, 1]);
  });
});

describe("computeMaskSdf", () => {
  it("is negative inside, positive outside, zero near the boundary", () => {
    // solid 4x4 block with a 2x2 hole: rows "########", "##..####", ...
    const mask = maskFromAscii(["########", "##..####", "##..####", "########"]);
    const sdf = computeMaskSdf(mask);
    // hole pixels adjacent to ink are at +0.5
    expect(at(sdf, 2, 1)).toBeCloseTo(0.5, 6);
    expect(at(sdf, 3, 1)).toBeCloseTo(0.5, 6);
    // ink adjacent to the hole is at -0.5
    expect(at(sdf, 1, 1)).toBeCloseTo(-0.5, 6);
    // a solid block's interior is deeper than the edge: the center of a 4x4
    // solid mask is 1.5 from the raster edge
    const deep = computeMaskSdf(maskFromAscii(["####", "####", "####", "####"]));
    expect(at(deep, 1, 1)).toBeCloseTo(-1.5, 6);
  });

  it("reflects counters (holes) as positive distances in the P bowl", () => {
    const p = maskFromAscii([
      "#####",
      "#...#",
      "#...#",
      "#####",
      "#....",
      "#....",
    ]);
    const sdf = computeMaskSdf(p);
    const holeX = p.alpha.indexOf(0) % p.width;
    const holeY = Math.floor(p.alpha.indexOf(0) / p.width);
    expect(at(sdf, holeX, holeY)).toBeGreaterThan(0);
    // the stem stays inside (negative)
    expect(at(sdf, 0, 5)).toBeLessThan(0);
  });

  it("handles empty and fully-inked masks without non-finite values", () => {
    const empty = computeMaskSdf(maskFromAscii(["....", "...."]));
    for (let y = 0; y < empty.height; y++) {
      for (let x = 0; x < empty.width; x++) {
        const v = at(empty, x, y);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThan(0);
      }
    }
    const solid = computeMaskSdf(maskFromAscii(["###", "###"]));
    for (let y = 0; y < solid.height; y++) {
      for (let x = 0; x < solid.width; x++) {
        const v = at(solid, x, y);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeLessThan(0);
      }
    }
  });

  it("is deterministic and cached per mask object", () => {
    const mask = maskFromAscii(["###", "#.#", "###"]);
    const a = getMaskSdf(mask);
    const b = getMaskSdf(mask);
    expect(a).toBe(b); // same object via the cache
    expect(Array.from(computeMaskSdf(mask).sdf)).toEqual(Array.from(a.sdf));
  });
});

describe("sampleMaskSdfAt", () => {
  it("bilinearly interpolates between mask pixel centers", () => {
    // left column ink, right column empty -> sdf rises across the boundary
    const mask = maskFromAscii(["#.", "#."]);
    const sdf = computeMaskSdf(mask);
    // mask pixel centers at px = 0.5 and 1.5
    expect(sampleMaskSdfAt(sdf, 0.5, 0.5)).toBeLessThan(0);
    expect(sampleMaskSdfAt(sdf, 1.5, 0.5)).toBeGreaterThan(0);
    expect(sampleMaskSdfAt(sdf, 1.0, 0.5)).toBeCloseTo(0, 5);
  });

  it("clamps outside the mask", () => {
    const mask = maskFromAscii(["#."]);
    const sdf = computeMaskSdf(mask);
    expect(Number.isFinite(sampleMaskSdfAt(sdf, -10, 0.5))).toBe(true);
    expect(Number.isFinite(sampleMaskSdfAt(sdf, 50, 0.5))).toBe(true);
  });

  it("reproduces d = 0 exactly at the raster edges (virtual padding preserved)", () => {
    // a 1x1 ink mask must drop to d = 0 at the footprint edge, not stay at
    // d = -0.5 all the way to the edge
    const sdf = computeMaskSdf(maskFromAscii(["#"]));
    expect(sampleMaskSdfAt(sdf, 0.5, 0.5)).toBeCloseTo(-0.5, 6); // ink center
    expect(sampleMaskSdfAt(sdf, 0.0, 0.5)).toBeCloseTo(0, 6); // left raster edge
    expect(sampleMaskSdfAt(sdf, 1.0, 0.5)).toBeCloseTo(0, 6); // right raster edge
    expect(sampleMaskSdfAt(sdf, 0.5, 0.0)).toBeCloseTo(0, 6); // top raster edge
    expect(sampleMaskSdfAt(sdf, 0.5, 1.0)).toBeCloseTo(0, 6); // bottom raster edge
    expect(sampleMaskSdfAt(sdf, 2.0, 0.5)).toBeGreaterThan(0); // beyond the edge
    expect(sampleMaskSdfAt(sdf, -0.5, 0.5)).toBeGreaterThan(0); // into the padding
  });

  it("computes exact distances to the boundary for corner configurations", () => {
    // (1,1) ink with its cardinals ink and its diagonals empty: the nearest
    // boundary feature is the corner at the diagonal cells' intersection ->
    // sqrt(1/2). The old "nearest opposite-center - 0.5" estimate gave
    // sqrt(2) - 0.5 here.
    const mask = maskFromAscii([".#.", "###", ".#."]);
    const sdf = computeMaskSdf(mask);
    expect(at(sdf, 1, 1)).toBeCloseTo(-Math.SQRT1_2, 6);
    // an edge-adjacent ink pixel stays at -0.5
    expect(at(sdf, 1, 0)).toBeCloseTo(-0.5, 6);
  });
});

describe("sub-pixel contour from anti-aliased coverage", () => {
  /** Supersampled coverage of a disc: what a canvas rasterizer would produce. */
  function disc(size: number, cx: number, cy: number, radius: number): { width: number; height: number; alpha: Float32Array } {
    const alpha = new Float32Array(size * size), ss = 8;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      let hit = 0;
      for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) if (Math.hypot(x + (i + 0.5) / ss - cx, y + (j + 0.5) / ss - cy) <= radius) hit++;
      alpha[y * size + x] = hit / (ss * ss);
    }
    return { width: size, height: size, alpha };
  }
  const worstError = (mask: { width: number; height: number; alpha: Float32Array }, cx: number, cy: number, radius: number) => {
    const sdf = computeMaskSdf(mask);
    let worst = 0;
    for (let y = 2; y < mask.height - 2; y += 0.37) for (let x = 2; x < mask.width - 2; x += 0.41) {
      const truth = Math.hypot(x - cx, y - cy) - radius;
      if (Math.abs(truth) < 3) worst = Math.max(worst, Math.abs(sampleMaskSdfAt(sdf, x, y) - truth));
    }
    return worst;
  };

  it("places a circle's outline well inside a pixel, at any sub-pixel offset", () => {
    for (const [cx, cy, radius] of [[16, 16, 9], [15.6, 16.3, 9.4], [16.25, 15.75, 6.7]]) {
      expect(worstError(disc(32, cx, cy, radius), cx, cy, radius)).toBeLessThan(0.2);
    }
  });

  it("is far closer to the true outline than the thresholded raster", () => {
    const cx = 15.6, cy = 16.3, radius = 9.4, soft = disc(32, cx, cy, radius);
    const hard = { ...soft, alpha: soft.alpha.map(a => (a >= 0.5 ? 1 : 0)) };
    expect(worstError(soft, cx, cy, radius) * 2.5).toBeLessThan(worstError(hard, cx, cy, radius));
  });

  it("follows a straight edge at a fractional position exactly", () => {
    // Ink covers x < 3.3: the fourth column is 30% covered.
    const alpha = new Float32Array(8 * 8);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) alpha[y * 8 + x] = x < 3 ? 1 : x === 3 ? 0.3 : 0;
    const sdf = computeMaskSdf({ width: 8, height: 8, alpha });
    // Linear interpolation between the 1.0 and 0.3 columns reaches 0.5 at x = 3.214.
    const edge = 2.5 + 0.5 / 0.7;
    // (Left of x = 1.6 the raster's own left edge is nearer.)
    for (const x of [2.5, 3.5, 4.5, 5.5]) expect(sampleMaskSdfAt(sdf, x, 4)).toBeCloseTo(x - edge, 5);
  });

  it("handles a center at exactly one half and a mask with no contour", () => {
    const half = computeMaskSdf({ width: 3, height: 3, alpha: new Float32Array([0, 0, 0, 0, 0.5, 0, 0, 0, 0]) });
    expect(Array.from(half.sdf).every(Number.isFinite)).toBe(true);
    expect(half.sdf[2 * 5 + 2]).toBeLessThanOrEqual(0);
    const empty = computeMaskSdf({ width: 3, height: 3, alpha: new Float32Array(9) });
    expect(Array.from(empty.sdf).every(d => d > 3)).toBe(true);
  });

  it("stays fast on a large solid shape", () => {
    const size = 400, alpha = new Float32Array(size * size);
    for (let y = 40; y < 360; y++) for (let x = 40; x < 360; x++) alpha[y * size + x] = 1;
    const started = performance.now();
    const sdf = computeMaskSdf({ width: size, height: size, alpha });
    expect(sdf.sdf[(200 + 1) * (size + 2) + 200 + 1]).toBeCloseTo(-159.5, 3);
    expect(performance.now() - started).toBeLessThan(4000);
  });
});


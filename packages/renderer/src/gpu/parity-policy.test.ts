import { describe, expect, it } from "vitest";
import {
  DEFAULT_BOUNDARY_BUDGET,
  FIELD_POLICY,
  FINAL_IMAGE_POLICY,
  LIGHTING_COLOR_POLICY,
  VISIBILITY_POLICY,
  allowedBoundaryCount,
  boundaryMaskFromFields,
  budgetFor,
  compareExactValues,
  compareRgba8Image,
  compareScalarField,
  compareUnitVectorField,
  compareVisibilityField,
  createParityLedger,
  INTERACTIVE_TIER_POLICY,
  PARITY_POLICY_VERSION,
  compareInteractiveTier,
} from "../../test-browser/parity-policy.mjs";

/**
 * Parity policy v1 (docs/reports/PARITY_POLICY.md): the shared CPU-vs-GPU
 * comparison helpers used by every real-WebGPU parity harness. These tests
 * pin the semantics of the helpers themselves (tolerances, boundary
 * budget, strict alpha / premultiplied / domain rules, exact GPU-vs-GPU).
 */

/** A hard visibility field: left half shadowed (0), right half lit (1). */
function halfShadow(width: number, height: number, edge: number): Float32Array {
  const field = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      field[y * width + x] = x < edge ? 0 : 1;
    }
  }
  return field;
}

describe("parity policy — constants", () => {
  it("pins the documented numbers", () => {
    expect(FINAL_IMAGE_POLICY.channelTolerance).toBe(1);
    expect(FINAL_IMAGE_POLICY.boundaryChannelTolerance).toBe(2);
    expect(FINAL_IMAGE_POLICY.exactAlphaValues).toEqual([0, 255]);
    expect(FINAL_IMAGE_POLICY.premultiplied).toBe(true);
    expect(LIGHTING_COLOR_POLICY.exactAlpha).toBe(255);
    expect(VISIBILITY_POLICY.hard.abs).toBe(0);
    expect(VISIBILITY_POLICY.hard.binary).toBe(true);
    expect(VISIBILITY_POLICY.soft.abs).toBe(1 / 64);
    expect(DEFAULT_BOUNDARY_BUDGET).toEqual({ count: 4, fraction: 0.005 });
    expect(FIELD_POLICY.height.abs).toBe(5e-4);
    expect(FIELD_POLICY.casterHeight.abs).toBe(5e-4);
    expect(FIELD_POLICY.maskSdf.abs).toBe(5e-4);
    expect(FIELD_POLICY.normal).toEqual({ component: 1e-3, length: 1e-3 });
    expect(FIELD_POLICY.diffuse).toEqual({ abs: 1e-3, rel: 1e-3 });
    expect(FIELD_POLICY.specular).toEqual({ abs: 1e-3, rel: 1e-3 });
  });
});

describe("parity policy — boundary budget", () => {
  it("expresses the budget as an absolute floor and a fraction of the texels", () => {
    expect(allowedBoundaryCount({ count: 4, fraction: 0.005 }, 100)).toBe(4);
    expect(allowedBoundaryCount({ count: 4, fraction: 0.005 }, 10_000)).toBe(50);
    expect(allowedBoundaryCount({ count: 0, fraction: 0.01 }, 99)).toBe(0);
    expect(allowedBoundaryCount({ count: 7, fraction: 0 }, 1_000_000)).toBe(7);
  });

  it("lets a fixture override the budget per buffer", () => {
    expect(budgetFor({}, "canvas")).toEqual(DEFAULT_BOUNDARY_BUDGET);
    expect(budgetFor({ parityBudget: { canvas: { fraction: 0.02 } } }, "canvas")).toEqual({
      count: 4,
      fraction: 0.02,
    });
    expect(budgetFor({ parityBudget: { canvas: { count: 0 } } }, "visibility")).toEqual(DEFAULT_BOUNDARY_BUDGET);
  });

  it("marks texels whose 3x3 reference neighborhood is not uniform", () => {
    const mask = boundaryMaskFromFields([halfShadow(6, 2, 3)], 6, 2);
    expect(Array.from(mask)).toEqual([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]);
    // several fields are OR-ed (e.g. visibility and ownership)
    const owners = new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7]);
    const both = boundaryMaskFromFields([halfShadow(6, 2, 3), owners], 6, 2);
    expect(both[5]).toBe(1);
  });
});

describe("parity policy — visibility", () => {
  it("accepts hard 0<->1 flips on boundary texels within the budget only", () => {
    const width = 20;
    const height = 20;
    const reference = halfShadow(width, height, 10);
    // the edge moved by one texel on 4 rows: 4 boundary flips (budget 4)
    const shifted = reference.slice();
    for (const y of [0, 1, 2, 3]) shifted[y * width + 10] = 0;
    const ok = compareVisibilityField(reference, shifted, width, { mode: "hard" });
    expect(ok.ok).toBe(true);
    expect(ok.boundaryCount).toBe(4);
    expect(ok.boundaryAllowed).toBe(4);
    expect(ok.maxAbsError).toBe(1);
    // a fifth flip overflows the budget
    shifted[4 * width + 10] = 0;
    const over = compareVisibilityField(reference, shifted, width, { mode: "hard" });
    expect(over.ok).toBe(false);
    expect(over.boundaryOverflow).toBe(1);
    // the fixture can widen the budget explicitly
    expect(
      compareVisibilityField(reference, shifted, width, { mode: "hard", boundaryBudget: { count: 5, fraction: 0 } }).ok,
    ).toBe(true);
  });

  it("rejects a flip away from any reference edge", () => {
    const width = 20;
    const reference = halfShadow(width, 20, 10);
    const actual = reference.slice();
    actual[5 * width + 18] = 0; // deep inside the lit half
    const report = compareVisibilityField(reference, actual, width, { mode: "hard" });
    expect(report.ok).toBe(false);
    expect(report.boundaryCount).toBe(0);
    expect(report.samples[0]!.reason).toContain("off the boundary");
  });

  it("keeps the domain audit strict on both paths", () => {
    const reference = new Float32Array([0.5, 0.5, 0.5, 0.5]);
    const soft = compareVisibilityField(reference, new Float32Array([0.5, Number.NaN, -0.01, 1.01]), 4, {
      mode: "soft",
    });
    expect(soft.domainFailures).toBe(3);
    expect(soft.samples.every((s) => s.classification === "contract")).toBe(true);
    const hard = compareVisibilityField(new Float32Array([1, 1]), new Float32Array([1, 0.75]), 2, { mode: "hard" });
    expect(hard.samples[0]!.reason).toBe("non-binary 0.75");
  });

  it("tolerates soft deviations up to 1/64 everywhere", () => {
    const reference = new Float32Array(16).fill(0.25);
    const within = reference.map((v) => v + VISIBILITY_POLICY.soft.abs);
    expect(compareVisibilityField(reference, within, 4, { mode: "soft" }).ok).toBe(true);
    const above = reference.slice();
    above[5] = 0.25 + 2 * VISIBILITY_POLICY.soft.abs;
    expect(compareVisibilityField(reference, above, 4, { mode: "soft" }).ok).toBe(false);
  });

  it("restricts the comparison to a row range", () => {
    const reference = halfShadow(4, 4, 2);
    const actual = reference.slice();
    actual[0] = 1; // row 0 differs (a boundary-free texel 0 -> would fail)
    expect(compareVisibilityField(reference, actual, 4, { mode: "hard", rows: [1, 3] }).ok).toBe(true);
  });
});

describe("parity policy — RGBA8 images", () => {
  const opaque = (n: number, v: number) => {
    const out = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) out.set([v, v, v, 255], i * 4);
    return out;
  };

  it("allows one step on every channel of every pixel", () => {
    const reference = opaque(100, 100);
    const actual = reference.map((v, i) => (i % 4 === 3 ? v : v + 1));
    const report = compareRgba8Image(reference, actual, 10, { ...FINAL_IMAGE_POLICY, premultiplied: true });
    expect(report.ok).toBe(true);
    expect(report.oneStepPixels).toBe(100);
    expect(report.maxChannelDelta).toBe(1);
  });

  it("allows two steps only on boundary pixels and within the budget", () => {
    const n = 100;
    const reference = opaque(n, 100);
    const actual = reference.slice();
    for (const p of [0, 1, 2, 3]) actual[p * 4] = 102;
    const mask = new Uint8Array(n);
    mask.fill(1, 0, 4);
    const ok = compareRgba8Image(reference, actual, 10, { ...FINAL_IMAGE_POLICY, boundaryMask: mask });
    expect(ok.ok).toBe(true);
    expect(ok.boundaryCount).toBe(4);
    // outside the mask the same 2-step delta fails
    actual[50 * 4] = 102;
    const outside = compareRgba8Image(reference, actual, 10, { ...FINAL_IMAGE_POLICY, boundaryMask: mask });
    expect(outside.ok).toBe(false);
    expect(outside.samples[0]!.reason).toContain("outside the boundary mask");
    // without a mask every pixel is eligible, but the budget (4) still caps it
    const budget = compareRgba8Image(reference, actual, 10, { ...FINAL_IMAGE_POLICY });
    expect(budget.boundaryCount).toBe(5);
    expect(budget.boundaryOverflow).toBe(1);
    expect(budget.ok).toBe(false);
  });

  it("never tolerates three steps", () => {
    const reference = opaque(4, 100);
    const actual = reference.slice();
    actual[1] = 103;
    expect(compareRgba8Image(reference, actual, 2, { ...FINAL_IMAGE_POLICY }).ok).toBe(false);
  });

  it("keeps alpha 0 / 255 exact and premultiplied validity strict", () => {
    const reference = new Uint8Array([10, 10, 10, 255, 0, 0, 0, 0, 20, 20, 20, 100]);
    const opts = { ...FINAL_IMAGE_POLICY, premultiplied: true };
    // fractional alpha follows the channel tolerance
    expect(compareRgba8Image(reference, new Uint8Array([10, 10, 10, 255, 0, 0, 0, 0, 20, 20, 20, 101]), 3, opts).ok).toBe(true);
    // opaque / transparent reference alpha must match exactly
    expect(compareRgba8Image(reference, new Uint8Array([10, 10, 10, 254, 0, 0, 0, 0, 20, 20, 20, 100]), 3, opts).alphaBad).toBe(1);
    expect(compareRgba8Image(reference, new Uint8Array([10, 10, 10, 255, 0, 0, 0, 1, 20, 20, 20, 100]), 3, opts).alphaBad).toBe(1);
    // color above alpha is an invalid premultiplied value
    const bad = compareRgba8Image(reference, new Uint8Array([10, 10, 10, 255, 0, 0, 0, 0, 21, 20, 20, 20]), 3, {
      ...opts,
      channelTolerance: 255,
      boundaryChannelTolerance: 255,
    });
    expect(bad.premultipliedBad).toBe(1);
    expect(bad.ok).toBe(false);
  });

  it("requires alpha 255 on both sides for the lighting color", () => {
    const reference = new Uint8Array([10, 10, 10, 255]);
    expect(compareRgba8Image(reference, new Uint8Array([11, 10, 10, 255]), 1, { ...LIGHTING_COLOR_POLICY }).ok).toBe(true);
    expect(compareRgba8Image(reference, new Uint8Array([10, 10, 10, 254]), 1, { ...LIGHTING_COLOR_POLICY }).alphaBad).toBe(1);
  });
});

describe("parity policy — continuous fields", () => {
  it("bounds scalars by abs + rel * |reference| and requires finite values", () => {
    const report = compareScalarField(
      new Float32Array([0, 1000, 1, 1]),
      new Float32Array([0.0009, 1000.9, Number.POSITIVE_INFINITY, 1.0021]),
      FIELD_POLICY.diffuse,
    );
    expect(report.failures).toBe(2);
    expect(report.samples.map((s) => s.index)).toEqual([2, 3]);
  });

  it("bounds unit vectors by component and length error", () => {
    const reference = new Float32Array([0, 0, 1, 1, 0, 0]);
    const ok = compareUnitVectorField(reference, new Float32Array([0.0009, 0, 1, 1, 0, 0]), FIELD_POLICY.normal);
    expect(ok.ok).toBe(true);
    const bad = compareUnitVectorField(reference, new Float32Array([0.01, 0, 1, 1, 0, 0]), FIELD_POLICY.normal);
    expect(bad.failures).toBe(1);
  });
});

describe("parity policy — exact GPU-vs-GPU comparisons", () => {
  it("compares element-wise with Object.is", () => {
    expect(compareExactValues(new Float32Array([1, Number.NaN]), new Float32Array([1, Number.NaN])).ok).toBe(true);
    expect(compareExactValues(new Float32Array([0]), new Float32Array([-0])).ok).toBe(false);
    const diff = compareExactValues(new Uint8Array([1, 2, 3]), new Uint8Array([1, 2, 4]));
    expect(diff).toMatchObject({ failures: 1, firstIndex: 2, ok: false });
    expect(compareExactValues(new Uint8Array(2), new Uint8Array(3)).ok).toBe(false);
  });
});

describe("parity policy — measured-maximum ledger", () => {
  it("aggregates maxima and boundary fractions per buffer", () => {
    const ledger = createParityLedger();
    ledger.add("visibility", { total: 100, failures: 0, maxAbsError: 0.01, boundaryCount: 2 });
    ledger.add("visibility", { total: 50, failures: 0, maxAbsError: 0.002, boundaryCount: 3 });
    ledger.add("canvas", { total: 10, failures: 0, maxChannelDelta: 1 });
    const rows = ledger.rows();
    expect(rows.visibility).toMatchObject({ comparisons: 2, total: 150, maxAbsError: 0.01, boundaryCount: 5 });
    expect(rows.visibility!.maxBoundaryFraction).toBeCloseTo(0.06);
    expect(rows.canvas!.maxChannelDelta).toBe(1);
  });
});

describe("parity policy v2: interactive quality tiers (phase 3-2)", () => {
  const W = 80, H = 20;
  const image = (fill: (x: number, y: number) => [number, number, number, number]) => {
    const out = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out.set(fill(x, y), (y * W + x) * 4);
    return out;
  };
  const surfaceAndFloor = (shadowEdge: number) => image((x) => (x < 10 ? [200, 190, 180, 255] : x < shadowEdge ? [10, 12, 20, 80] : [0, 0, 0, 0]));

  it("is version 2 with the documented constants", () => {
    expect(PARITY_POLICY_VERSION).toBe(2);
    expect(INTERACTIVE_TIER_POLICY).toEqual({
      medium: { visibilityMean: 0.035, visibilityOver: 0.25, visibilityOverFraction: 0.045, imageMean: 0.75, imageOver: 16, imageOverFraction: 0.04 },
      low: { visibilityMean: 0.075, visibilityOver: 0.25, visibilityOverFraction: 0.12, imageMean: 1.5, imageOver: 16, imageOverFraction: 0.08 },
    });
  });

  it("accepts a shadow edge moved by one texel and rejects a missing shadow", () => {
    const full = halfShadow(W, H, 20);
    const moved = halfShadow(W, H, 21);
    const ok = compareInteractiveTier({ fullImage: surfaceAndFloor(20), image: surfaceAndFloor(21), fullVisibility: full, visibility: moved, width: W });
    expect(ok.ok).toBe(true);
    expect(ok.measured.visibilityOverFraction).toBeCloseTo(1 / W);
    const lit = new Float32Array(W * H).fill(1);
    const bad = compareInteractiveTier({ fullImage: surfaceAndFloor(20), image: surfaceAndFloor(10), fullVisibility: full, visibility: lit, width: W });
    expect(bad.ok).toBe(false);
    expect(bad.problems.join()).toMatch(/visibility mean/);
  });

  it("premultiplied validity is strict; alpha drops of opaque pixels are reported", () => {
    const vis = new Float32Array(W * H).fill(1);
    const holed = surfaceAndFloor(20);
    holed[3] = 200; // one opaque surface pixel loses coverage
    const coverage = compareInteractiveTier({ fullImage: surfaceAndFloor(20), image: holed, fullVisibility: vis, visibility: vis, width: W });
    expect(coverage.ok).toBe(true);
    expect(coverage.measured.coverageMismatches).toBe(1);
    const invalid = surfaceAndFloor(20);
    invalid[(5 * W + 12) * 4] = 200; // r > a on a tinted floor pixel
    const premultiplied = compareInteractiveTier({ fullImage: surfaceAndFloor(20), image: invalid, fullVisibility: vis, visibility: vis, width: W });
    expect(premultiplied.measured.premultipliedViolations).toBe(1);
    expect(premultiplied.ok).toBe(false);
  });
});

// Parity policy (docs/reports/PARITY_POLICY.md): the ONE place that holds
// the CPU-reference-vs-GPU tolerances and the shared comparison helpers.
//
// The CPU reference implementation is the SEMANTIC reference: the GPU must
// compute the same algorithm and the same formulas, but it is NOT required
// to reproduce the CPU's operation order, interpolation code or number
// types. CPU-vs-GPU comparisons therefore gate on the tolerances below and
// always REPORT the measured maximum error and the boundary-texel counts, so
// a drift that stays inside the tolerance is still visible.
//
// Comparisons between two runs of the SAME GPU implementation (fast path vs
// normal path, retained vs fresh, partial vs forced full, restored vs clean)
// are determinism / cache-correctness checks and stay EXACT:
// use `compareExactValues` for them, never the tolerance helpers.
//
// Consumers: test-browser/oracle.mjs and every *-parity.mjs harness module
// (browser + optional native Dawn runners), and the vitest unit tests
// (typed through parity-policy.d.mts).

export const PARITY_POLICY_VERSION = 2;

/**
 * Default boundary budget: how many texels/pixels may use the boundary
 * allowance (a 0<->1 visibility flip, a visibility deviation above the
 * value tolerance, or a 2-step final-image channel) in one compared field.
 *
 * allowed = max(count, floor(fraction * total))
 *
 * `fraction` (0.5 %) scales with the fixture; `count` is the absolute floor
 * that keeps tiny fixtures (< 800 texels, where 0.5 % is below 4) from being
 * forced to zero. A fixture overrides it with `fixture.parityBudget[buffer]`
 * (see `budgetFor`).
 */
export const DEFAULT_BOUNDARY_BUDGET = Object.freeze({ count: 4, fraction: 0.005 });

/** Final image (canvas RGBA8 and the lighting pass's packed RGBA8). */
export const FINAL_IMAGE_POLICY = Object.freeze({
  // every channel of every pixel, in 8-bit steps
  channelTolerance: 1,
  // pixels next to a discrete decision (shadow / ownership edge) may differ
  // by this much, within the boundary budget
  boundaryChannelTolerance: 2,
  boundaryBudget: DEFAULT_BOUNDARY_BUDGET,
  // alpha 0 (fully transparent) and 255 (fully opaque) in the reference are
  // coverage decisions and must match EXACTLY; fractional alpha (translucent
  // shadow tint) is a continuous value and follows the channel tolerance.
  exactAlphaValues: Object.freeze([0, 255]),
  // premultiplied validity (r, g, b <= a) is required for every pixel and
  // never tolerated (spreading this policy into compareRgba8Image enables it)
  premultiplied: true,
});

/**
 * The lighting pass's packed RGBA8: same color tolerance as the final image;
 * the alpha byte is always 255 on both sides (a fixed contract).
 */
export const LIGHTING_COLOR_POLICY = Object.freeze({
  channelTolerance: 1,
  boundaryChannelTolerance: 2,
  boundaryBudget: DEFAULT_BOUNDARY_BUDGET,
  exactAlpha: 255,
});

/**
 * Shadow visibility. A texel whose 3x3 reference neighborhood is not uniform
 * is a BOUNDARY texel; only boundary texels may exceed `abs` (within the
 * budget). Every value must be finite and inside [0, 1]; the raw hard field
 * must additionally be binary.
 */
export const VISIBILITY_POLICY = Object.freeze({
  // raw hard field (angularRadius 0 or samples 1): binary, exact except
  // 0<->1 flips on boundary texels
  hard: Object.freeze({ abs: 0, binary: true, boundaryBudget: DEFAULT_BOUNDARY_BUDGET }),
  // raw soft field (k/n area-light fractions) and every reconstructed /
  // refined / upsampled field: 1/64 is a quarter of the smallest one-ray
  // change (1/SHADOW_MAX_SAMPLES = 1/16), so a whole-ray flip is never hidden
  // inside the tolerance; it must be a counted boundary deviation instead
  soft: Object.freeze({ abs: 1 / 64, binary: false, boundaryBudget: DEFAULT_BOUNDARY_BUDGET }),
});

/**
 * Continuous intermediate fields: absolute (+ optional relative) error
 * bounds. Measured maxima at policy version 1 (Apple M4 Pro, Metal) are in
 * docs/reports/PARITY_POLICY.md.
 */
export const FIELD_POLICY = Object.freeze({
  // logical px. Equal to the razor-edge pre-check perturbation
  // (oracle SHADOW_PERTURBATION, +/-5e-4): every catalog shadow fixture is
  // proven stable under that height drift. Measured 9.5e-7 (caster 0).
  height: Object.freeze({ abs: 5e-4 }),
  casterHeight: Object.freeze({ abs: 5e-4 }),
  // mask signed distance (px) feeding the height profile. Measured 2.3e-5.
  maskSdf: Object.freeze({ abs: 5e-4 }),
  // unit normals: per component and |length - 1|. 1e-3 moves N.L by at most
  // ~1.7e-3, i.e. < 0.5 of an 8-bit step at full intensity, and covers f16
  // storage (2^-11). Measured 4.3e-7 / 8.4e-8.
  normal: Object.freeze({ component: 1e-3, length: 1e-3 }),
  // linear HDR radiance before exposure/tonemapping: |d| <= abs + rel*|ref|.
  // The abs part is the historical bound; the rel part admits reordered f32
  // products on large HDR values. Measured 2.4e-7 / 1.5e-7.
  diffuse: Object.freeze({ abs: 1e-3, rel: 1e-3 }),
  specular: Object.freeze({ abs: 1e-3, rel: 1e-3 }),
});

/** Discrete fields (IDs, coverage, encoded bytes) stay exact. */
export const EXACT_FIELDS = Object.freeze([
  "encodedHeader",
  "coverage",
  "objectId",
  "materialId",
]);

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/** Number of boundary texels/pixels a budget allows out of `total`. */
export function allowedBoundaryCount(budget, total) {
  const b = budget ?? DEFAULT_BOUNDARY_BUDGET;
  const count = Number.isFinite(b.count) ? Math.max(0, Math.floor(b.count)) : 0;
  const fraction = Number.isFinite(b.fraction) ? Math.max(0, b.fraction) : 0;
  return Math.max(count, Math.floor(fraction * total));
}

/** The boundary budget for one fixture/buffer (per-fixture override first). */
export function budgetFor(fixture, buffer, fallback = DEFAULT_BOUNDARY_BUDGET) {
  const override = fixture?.parityBudget?.[buffer];
  return override === undefined ? fallback : { ...fallback, ...override };
}

/**
 * Boundary mask from one or more REFERENCE fields of the same extent: a
 * texel is a boundary texel when any field is not uniform over its clamped
 * (2r+1)x(2r+1) neighborhood (max - min > `threshold`). Pass the discrete
 * decisions the compared field depends on (visibility, objectId, ...).
 */
export function boundaryMaskFromFields(fields, width, height, { radius = 1, threshold = 0 } = {}) {
  const total = width * height;
  const mask = new Uint8Array(total);
  for (const field of fields) {
    if (field === null || field === undefined) {
      continue;
    }
    if (field.length !== total) {
      throw new Error(`boundaryMaskFromFields: field length ${field.length} != ${width}x${height}`);
    }
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(height - 1, y + radius);
      for (let x = 0; x < width; x++) {
        const g = y * width + x;
        if (mask[g] === 1) {
          continue;
        }
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(width - 1, x + radius);
        let lo = Infinity;
        let hi = -Infinity;
        for (let yy = y0; yy <= y1; yy++) {
          for (let xx = x0; xx <= x1; xx++) {
            const v = field[yy * width + xx];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
        if (hi - lo > threshold) {
          mask[g] = 1;
        }
      }
    }
  }
  return mask;
}

function pushSample(samples, limit, entry) {
  if (samples.length < limit) {
    samples.push(entry);
  }
}

/**
 * RGBA8 image comparison (final canvas or lighting color).
 *
 * options:
 *   channelTolerance / boundaryChannelTolerance / boundaryBudget
 *   boundaryMask  Uint8Array (1 = may use the boundary allowance); when
 *                 omitted every pixel is eligible (still budget-limited)
 *   exactAlphaValues  reference alpha values that must match exactly
 *   exactAlpha    an alpha value BOTH sides must have (lighting color: 255)
 *   premultiplied true -> GPU r,g,b <= a is required for every pixel
 *   sampleLimit   number of failing pixels to return (default 8)
 *
 * Returns { total, failures, alphaBad, premultipliedBad, boundaryCount,
 * boundaryAllowed, boundaryOverflow, oneStepPixels, maxDelta[4],
 * maxChannelDelta, ok, samples: [{ index, reference[4], actual[4],
 * delta[4], reason }] }.
 */
export function compareRgba8Image(reference, actual, width, options = {}) {
  if (reference.length !== actual.length) {
    throw new Error(`compareRgba8Image: length ${actual.length} != reference ${reference.length}`);
  }
  const channelTolerance = options.channelTolerance ?? FINAL_IMAGE_POLICY.channelTolerance;
  const boundaryTolerance = options.boundaryChannelTolerance ?? FINAL_IMAGE_POLICY.boundaryChannelTolerance;
  const budget = options.boundaryBudget ?? FINAL_IMAGE_POLICY.boundaryBudget;
  const mask = options.boundaryMask ?? null;
  const exactAlphaValues = options.exactAlphaValues ?? [];
  const exactAlpha = options.exactAlpha;
  const premultiplied = options.premultiplied === true;
  const sampleLimit = options.sampleLimit ?? 8;
  const total = reference.length / 4;
  const allowed = allowedBoundaryCount(budget, total);
  const maxDelta = [0, 0, 0, 0];
  const samples = [];
  let failures = 0;
  let alphaBad = 0;
  let premultipliedBad = 0;
  let boundaryCount = 0;
  let oneStepPixels = 0;
  const boundaryIndices = [];
  for (let g = 0; g < total; g++) {
    const i = g * 4;
    let maxd = 0;
    const delta = [0, 0, 0, 0];
    for (let ch = 0; ch < 4; ch++) {
      const d = Math.abs(actual[i + ch] - reference[i + ch]);
      delta[ch] = d;
      if (d > maxDelta[ch]) maxDelta[ch] = d;
      if (d > maxd) maxd = d;
    }
    const refAlpha = reference[i + 3];
    const gpuAlpha = actual[i + 3];
    let reason = null;
    let alphaFailure = false;
    if (exactAlpha !== undefined && (refAlpha !== exactAlpha || gpuAlpha !== exactAlpha)) {
      alphaFailure = true;
      reason = `alpha must be ${exactAlpha}`;
    } else if (exactAlphaValues.includes(refAlpha) && gpuAlpha !== refAlpha) {
      alphaFailure = true;
      reason = `alpha ${gpuAlpha} != exact reference alpha ${refAlpha}`;
    }
    if (reason === null && premultiplied &&
      (actual[i] > gpuAlpha || actual[i + 1] > gpuAlpha || actual[i + 2] > gpuAlpha)) {
      premultipliedBad += 1;
      reason = "invalid premultiplied value (color > alpha)";
    }
    if (reason === null && maxd > channelTolerance) {
      if (maxd <= boundaryTolerance && (mask === null || mask[g] === 1)) {
        boundaryCount += 1;
        boundaryIndices.push(g);
      } else {
        reason =
          maxd <= boundaryTolerance
            ? `${maxd}-step delta outside the boundary mask`
            : `${maxd}-step delta > ${boundaryTolerance}`;
      }
    } else if (reason === null && maxd > 0) {
      oneStepPixels += 1;
    }
    if (reason !== null) {
      failures += 1;
      if (alphaFailure) alphaBad += 1;
      pushSample(samples, sampleLimit, {
        index: g,
        x: g % width,
        y: Math.floor(g / width),
        reference: Array.from(reference.subarray(i, i + 4)),
        actual: Array.from(actual.subarray(i, i + 4)),
        delta,
        reason,
        alphaMismatch: alphaFailure,
      });
    }
  }
  const boundaryOverflow = Math.max(0, boundaryCount - allowed);
  if (boundaryOverflow > 0) {
    for (const g of boundaryIndices.slice(allowed)) {
      const i = g * 4;
      pushSample(samples, sampleLimit, {
        index: g,
        x: g % width,
        y: Math.floor(g / width),
        reference: Array.from(reference.subarray(i, i + 4)),
        actual: Array.from(actual.subarray(i, i + 4)),
        delta: [0, 1, 2, 3].map((ch) => Math.abs(actual[i + ch] - reference[i + ch])),
        reason: `boundary budget exceeded (${boundaryCount} > ${allowed})`,
        alphaMismatch: false,
      });
    }
  }
  return {
    total,
    failures: failures + boundaryOverflow,
    alphaBad,
    premultipliedBad,
    boundaryCount,
    boundaryAllowed: allowed,
    boundaryOverflow,
    oneStepPixels,
    maxDelta,
    maxChannelDelta: Math.max(...maxDelta),
    ok: failures === 0 && boundaryOverflow === 0,
    samples,
  };
}

/**
 * Visibility field comparison. options: { mode: "hard" | "soft", abs,
 * binary, boundaryBudget, boundaryMask (default: from the reference field),
 * rows: [y0, y1] (inclusive; default all), sampleLimit }.
 *
 * Returns { total, failures, domainFailures, boundaryCount, boundaryAllowed,
 * boundaryOverflow, maxAbsError, maxNonBoundaryError, ok, samples:
 * [{ index, reference, actual, delta, reason, classification }] }.
 */
export function compareVisibilityField(reference, actual, width, options = {}) {
  if (reference.length !== actual.length) {
    throw new Error(`compareVisibilityField: length ${actual.length} != reference ${reference.length}`);
  }
  const policy = options.mode === "hard" ? VISIBILITY_POLICY.hard : VISIBILITY_POLICY.soft;
  const abs = options.abs ?? policy.abs;
  const binary = options.binary ?? policy.binary;
  const budget = options.boundaryBudget ?? policy.boundaryBudget;
  const height = reference.length / width;
  const [y0, y1] = options.rows ?? [0, height - 1];
  const mask =
    options.boundaryMask ?? boundaryMaskFromFields([reference], width, height, { threshold: abs });
  const sampleLimit = options.sampleLimit ?? 8;
  const total = (y1 - y0 + 1) * width;
  const allowed = allowedBoundaryCount(budget, total);
  const samples = [];
  let failures = 0;
  let domainFailures = 0;
  let boundaryCount = 0;
  let maxAbsError = 0;
  let maxNonBoundaryError = 0;
  const boundaryIndices = [];
  for (let g = y0 * width; g < (y1 + 1) * width; g++) {
    const v = actual[g];
    const o = reference[g];
    const d = Math.abs(v - o);
    let reason = null;
    let classification = "precision";
    if (!Number.isFinite(v)) {
      reason = `non-finite ${v}`;
      classification = "contract";
    } else if (v < 0 || v > 1) {
      reason = `out of [0,1]: ${v}`;
      classification = "contract";
    } else if (binary && v !== 0 && v !== 1) {
      reason = `non-binary ${v}`;
      classification = "contract";
    }
    if (reason !== null) {
      domainFailures += 1;
    } else {
      if (d > maxAbsError) maxAbsError = d;
      if (d > abs) {
        if (mask[g] === 1) {
          boundaryCount += 1;
          boundaryIndices.push(g);
        } else {
          if (d > maxNonBoundaryError) maxNonBoundaryError = d;
          reason = `|diff| ${d.toExponential(3)} > ${abs} off the boundary`;
        }
      } else if (d > maxNonBoundaryError) {
        maxNonBoundaryError = d;
      }
    }
    if (reason !== null) {
      failures += 1;
      pushSample(samples, sampleLimit, { index: g, reference: o, actual: v, delta: d, reason, classification });
    }
  }
  const boundaryOverflow = Math.max(0, boundaryCount - allowed);
  if (boundaryOverflow > 0) {
    for (const g of boundaryIndices.slice(allowed)) {
      pushSample(samples, sampleLimit, {
        index: g,
        reference: reference[g],
        actual: actual[g],
        delta: Math.abs(actual[g] - reference[g]),
        reason: `boundary budget exceeded (${boundaryCount} > ${allowed})`,
        classification: "precision",
      });
    }
  }
  return {
    total,
    failures: failures + boundaryOverflow,
    domainFailures,
    boundaryCount,
    boundaryAllowed: allowed,
    boundaryOverflow,
    maxAbsError,
    maxNonBoundaryError,
    ok: failures === 0 && boundaryOverflow === 0,
    samples,
  };
}

/**
 * Continuous scalar field comparison: |actual - reference| <= abs + rel *
 * |reference| and finite. options: { abs, rel, sampleLimit }.
 *
 * Returns { total, failures, maxAbsError, ok, samples }.
 */
export function compareScalarField(reference, actual, options = {}) {
  if (reference.length !== actual.length) {
    throw new Error(`compareScalarField: length ${actual.length} != reference ${reference.length}`);
  }
  const abs = options.abs ?? 0;
  const rel = options.rel ?? 0;
  const sampleLimit = options.sampleLimit ?? 8;
  const samples = [];
  let failures = 0;
  let maxAbsError = 0;
  for (let g = 0; g < reference.length; g++) {
    const o = reference[g];
    const v = actual[g];
    const d = Math.abs(v - o);
    if (Number.isFinite(d) && d > maxAbsError) maxAbsError = d;
    const bound = abs + rel * Math.abs(o);
    if (!Number.isFinite(v) || !(d <= bound)) {
      failures += 1;
      pushSample(samples, sampleLimit, { index: g, reference: o, actual: v, delta: d, bound });
    }
  }
  return { total: reference.length, failures, maxAbsError, ok: failures === 0, samples };
}

/**
 * Unit-vector field comparison (xyz triples): finite components, per
 * component error <= `component`, | |v| - 1 | <= `length`.
 */
export function compareUnitVectorField(reference, actual, options = FIELD_POLICY.normal) {
  if (reference.length !== actual.length) {
    throw new Error(`compareUnitVectorField: length ${actual.length} != reference ${reference.length}`);
  }
  const componentTolerance = options.component;
  const lengthTolerance = options.length;
  const sampleLimit = options.sampleLimit ?? 8;
  const samples = [];
  let failures = 0;
  let maxComponentError = 0;
  let maxLengthError = 0;
  for (let g = 0; g < reference.length / 3; g++) {
    const i = g * 3;
    const x = actual[i];
    const y = actual[i + 1];
    const z = actual[i + 2];
    const lengthError = Math.abs(Math.hypot(x, y, z) - 1);
    const componentError = Math.max(
      Math.abs(x - reference[i]),
      Math.abs(y - reference[i + 1]),
      Math.abs(z - reference[i + 2]),
    );
    if (Number.isFinite(lengthError)) maxLengthError = Math.max(maxLengthError, lengthError);
    if (Number.isFinite(componentError)) maxComponentError = Math.max(maxComponentError, componentError);
    const finite = Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z);
    if (!finite || !(lengthError <= lengthTolerance) || !(componentError <= componentTolerance)) {
      failures += 1;
      pushSample(samples, sampleLimit, {
        index: g,
        reference: [reference[i], reference[i + 1], reference[i + 2]],
        actual: [x, y, z],
        delta: { componentError, lengthError, finite },
      });
    }
  }
  return {
    total: reference.length / 3,
    failures,
    maxComponentError,
    maxLengthError,
    ok: failures === 0,
    samples,
  };
}

/**
 * EXACT element-wise comparison (Object.is, so NaN == NaN and -0 != +0) for
 * GPU-vs-GPU determinism / cache-correctness checks and for discrete CPU
 * fields (IDs, coverage). Returns { total, failures, firstIndex, ok }.
 */
export function compareExactValues(a, b) {
  if (a.length !== b.length) {
    return { total: Math.max(a.length, b.length), failures: Math.max(a.length, b.length), firstIndex: -1, ok: false, lengthMismatch: true };
  }
  let failures = 0;
  let firstIndex = -1;
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) {
      failures += 1;
      if (firstIndex < 0) firstIndex = i;
    }
  }
  return { total: a.length, failures, firstIndex, ok: failures === 0 };
}

/**
 * Running maxima across many comparisons of one harness, for the
 * "measured max error" report every parity test emits.
 */
export function createParityLedger() {
  const rows = new Map();
  return {
    /** record one comparison report under `key` */
    add(key, report) {
      const row = rows.get(key) ?? {
        comparisons: 0,
        total: 0,
        failures: 0,
        maxAbsError: 0,
        maxChannelDelta: 0,
        boundaryCount: 0,
        maxBoundaryFraction: 0,
      };
      row.comparisons += 1;
      row.total += report.total ?? 0;
      row.failures += report.failures ?? 0;
      row.maxAbsError = Math.max(row.maxAbsError, report.maxAbsError ?? report.maxComponentError ?? 0);
      row.maxChannelDelta = Math.max(row.maxChannelDelta, report.maxChannelDelta ?? 0);
      row.boundaryCount += report.boundaryCount ?? 0;
      if ((report.total ?? 0) > 0) {
        row.maxBoundaryFraction = Math.max(row.maxBoundaryFraction, (report.boundaryCount ?? 0) / report.total);
      }
      rows.set(key, row);
    },
    rows() {
      return Object.fromEntries(rows);
    },
  };
}

/**
 * v2 (phase 3-2): the interactive quality tiers. A lighter tier (decimated
 * shadow sweep, strided bloom gather) has NO CPU reference; it is compared
 * with the FULL tier of the same frame on the same GPU, with a budget per
 * tier. The full tier itself stays exact against the pre-3-2 pipeline
 * (`compareExactValues`).
 *
 * - visibility: mean |full - tier| <= `visibilityMean`, and at most
 *   `visibilityOverFraction` of the texels differ by more than
 *   `visibilityOver` (the shadow edge moves by up to about one decimated
 *   texel and the penumbra is smoothed; away from edges the field is equal);
 * - final image (premultiplied RGBA8): mean channel difference <=
 *   `imageMean` levels and at most `imageOverFraction` of the pixels with a
 *   channel more than `imageOver` levels off;
 * - r, g, b <= a everywhere (premultiplied validity). Opaque full-tier
 *   pixels whose alpha drops by more than `imageOver` levels are REPORTED
 *   (`coverageMismatches`) but count only through `imageOverFraction`:
 *   surfaces are opaque in every tier, but on a transparent floor the
 *   strided bloom changes the alpha of saturated glow pixels (a step in the
 *   emitter is a Riemann sum at the stride, not band-limited).
 *
 * Measured on the fixtures of `quality-tier-parity.mjs` (dense tall-post
 * scenes, 180 x 120 logical px: the edge share is far larger than in a page):
 * medium <= 0.024 / 3.1 % / 0.42 levels / 2.5 %, low <= 0.052 / 8.4 % /
 * 0.88 levels / 5.7 %.
 */
export const INTERACTIVE_TIER_POLICY = Object.freeze({
  medium: Object.freeze({
    visibilityMean: 0.035,
    visibilityOver: 0.25,
    visibilityOverFraction: 0.045,
    imageMean: 0.75,
    imageOver: 16,
    imageOverFraction: 0.04,
  }),
  low: Object.freeze({
    visibilityMean: 0.075,
    visibilityOver: 0.25,
    visibilityOverFraction: 0.12,
    imageMean: 1.5,
    imageOver: 16,
    imageOverFraction: 0.08,
  }),
});

/**
 * Compare a lighter tier's frame with the full tier's frame (same scene, same
 * GPU). `fullVisibility` / `visibility` are the f32 visibility fields the
 * composite consumed; `fullImage` / `image` the premultiplied RGBA8 canvases.
 */
export function compareInteractiveTier({ fullImage, image, fullVisibility, visibility, width }, policy = INTERACTIVE_TIER_POLICY.medium) {
  const problems = [];
  let visSum = 0, visOver = 0, visMax = 0;
  for (let i = 0; i < fullVisibility.length; i++) {
    const d = Math.abs(fullVisibility[i] - visibility[i]);
    if (!Number.isFinite(visibility[i]) || visibility[i] < 0 || visibility[i] > 1) problems.push(`visibility[${i}] = ${visibility[i]} outside [0, 1]`);
    visSum += d;
    if (d > policy.visibilityOver) visOver++;
    if (d > visMax) visMax = d;
  }
  let imgSum = 0, imgOver = 0, imgMax = 0, coverage = 0, premultiplied = 0;
  const pixels = fullImage.length / 4;
  for (let p = 0; p < pixels; p++) {
    let over = false;
    for (let c = 0; c < 4; c++) {
      const d = Math.abs(fullImage[p * 4 + c] - image[p * 4 + c]);
      imgSum += d;
      if (d > imgMax) imgMax = d;
      if (d > policy.imageOver) over = true;
    }
    if (over) imgOver++;
    const a = image[p * 4 + 3];
    if (fullImage[p * 4 + 3] === 255 && a < 255 - policy.imageOver) coverage++;
    if (image[p * 4] > a || image[p * 4 + 1] > a || image[p * 4 + 2] > a) premultiplied++;
  }
  const measured = {
    visibilityMean: visSum / Math.max(1, fullVisibility.length),
    visibilityMax: visMax,
    visibilityOverFraction: visOver / Math.max(1, fullVisibility.length),
    imageMean: imgSum / Math.max(1, fullImage.length),
    imageMax: imgMax,
    imageOverFraction: imgOver / Math.max(1, pixels),
    coverageMismatches: coverage,
    premultipliedViolations: premultiplied,
    width,
  };
  if (measured.visibilityMean > policy.visibilityMean) problems.push(`visibility mean ${measured.visibilityMean.toFixed(4)} > ${policy.visibilityMean}`);
  if (measured.visibilityOverFraction > policy.visibilityOverFraction) problems.push(`visibility > ${policy.visibilityOver} on ${(measured.visibilityOverFraction * 100).toFixed(2)}% > ${policy.visibilityOverFraction * 100}%`);
  if (measured.imageMean > policy.imageMean) problems.push(`image mean ${measured.imageMean.toFixed(3)} levels > ${policy.imageMean}`);
  if (measured.imageOverFraction > policy.imageOverFraction) problems.push(`image > ${policy.imageOver} levels on ${(measured.imageOverFraction * 100).toFixed(2)}% > ${policy.imageOverFraction * 100}%`);
  if (premultiplied > 0) problems.push(`${premultiplied} premultiplied violations`);
  return { ok: problems.length === 0, problems: problems.slice(0, 8), measured };
}

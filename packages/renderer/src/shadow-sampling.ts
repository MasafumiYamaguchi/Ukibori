/**
 * Phase 3-1 shadow sampling core: the light-disk sample set and the sweep
 * geometry shared by the CPU reference (`shadow.ts`) and the GPU shadow pass
 * (`gpu/shadow-pass.ts`).
 *
 * ## Sweep model (see `shadow.ts` for the visibility definition)
 *
 * Cast shadows are decided by SWEEPS along the light's horizontal direction:
 * one sweep walks every texel once along lines parallel to one horizontal
 * light direction ("azimuth") and keeps, per line, the running maximum of
 * `H(u) + k * dist(u)` for every light slope `k` it evaluates. The work is
 * proportional to texels x azimuths and does not depend on how far the
 * shadows reach.
 *
 * ## Light-disk samples
 *
 * A light with `angularRadius > 0` and sanitized `samples > 1` is a disk of
 * that angular radius around the center direction `L`. It is sampled on a
 * stratified (azimuth, elevation) grid:
 *
 * - `U` is the horizontal unit vector perpendicular to `L` and `V = L x U`
 *   the unit vector in L's vertical plane (pointing up), so `L + a U` keeps
 *   L's elevation and `L + b V` keeps L's azimuth;
 * - the unit disk is cut into `samples` vertical strips of EQUAL AREA along
 *   `U`; strip `i` is represented by `a_i`, the abscissa that halves its
 *   area, and is swept once along the horizontal direction of `L + r a_i U`
 *   (`r` = angular radius);
 * - inside the strip, `SHADOW_SWEEP_ELEVATIONS` elevations evenly split the
 *   chord `|b| <= sqrt(1 - a_i^2)`: `b_ij = c_i (2 (j + 0.5) / E - 1)`; sample
 *   `ij` is the direction `D_ij = normalize(L + r (a_i U + b_ij V))` and the
 *   sweep evaluates its slope `k_ij = D_ij.z / |D_ij.xy|`.
 *
 * Every sample has the same weight (equal-area strips x equal chord
 * segments). Within a strip the occluded fraction is interpolated between
 * the elevation samples (`sweepCoverage` in `shadow.ts`), and visibility is
 * the lit fraction averaged over the strips.
 * The azimuth of `D_ij` differs from the strip's sweep azimuth only to second
 * order (`a * b * r^2`), which is the approximation this model makes.
 *
 * `samples` keeps its public meaning: the number of light directions the
 * disk is sampled with ACROSS the light (azimuth sweeps); each sweep also
 * resolves `SHADOW_SWEEP_ELEVATIONS` directions ALONG the light for free.
 * `angularRadius <= 0` or `samples <= 1` is the hard path: one sweep along L
 * with L's own slope, visibility exactly 0 or 1.
 *
 * ## Determinism
 *
 * All directions, slopes and sweep geometry are computed on the HOST in f64
 * and rounded to f32 ONCE (`planShadowSweeps`); the CPU reference and the
 * GPU uniform consume the identical f32 values.
 */

/** Hard upper bound of the sanitized sample count (azimuth sweeps). */
export const SHADOW_MAX_SAMPLES = 16;

/** The documented candidate counts. */
export const ALLOWED_SHADOW_SAMPLES: readonly number[] = [1, 4, 8, 16];

/**
 * Default sample count (azimuth sweeps) when `ShadowOptions.samples` is
 * absent/invalid. Chosen by measurement in phase 3-1
 * (docs/reports/FRAME_BENCH.md): 8 sweeps x 4 elevations = 32 directions.
 */
export const DEFAULT_SHADOW_SAMPLES = 4;

/**
 * Elevations each soft sweep evaluates along the light (one running maximum
 * each, sharing the sweep's height reads). Must be <= 8 (the GPU packs the
 * per-elevation occlusion bits of one sweep into one byte).
 */
export const SHADOW_SWEEP_ELEVATIONS = 4;

/**
 * Deprecated (phase 3-1): the shadow raster is always the render extent; the
 * half-resolution soft raster no longer exists. Kept so `ShadowOptions`
 * stays source compatible.
 */
export type ShadowResolution = "half" | "full";

interface XYZ {
  x: number;
  y: number;
  z: number;
}

/**
 * Sanitize the requested sample count: only the documented candidate values
 * ({1, 4, 8, 16}) are accepted verbatim; every other input falls back to the
 * default.
 */
export function sanitizeShadowSamples(samples: number | undefined): number {
  if (
    typeof samples === "number" &&
    Number.isFinite(samples) &&
    (ALLOWED_SHADOW_SAMPLES as readonly number[]).includes(samples)
  ) {
    return samples;
  }
  return DEFAULT_SHADOW_SAMPLES;
}

/**
 * Sanitize the light angular radius (radians): finite >= 0 after f32 packing,
 * else 0 (the hard-shadow default).
 */
export function sanitizeAngularRadius(angularRadius: number | undefined): number {
  if (typeof angularRadius !== "number" || !Number.isFinite(angularRadius)) {
    return 0;
  }
  const rounded = Math.fround(angularRadius);
  return Number.isFinite(rounded) && rounded > 0 ? rounded : 0;
}

/** Stable orthonormal tangent basis `(u, v)` orthogonal to the unit light direction. */
export function orthoBasis(l: XYZ): { u: XYZ; v: XYZ } {
  const ax = Math.abs(l.x);
  const ay = Math.abs(l.y);
  const az = Math.abs(l.z);
  let hx = 0;
  let hy = 0;
  let hz = 0;
  if (ax <= ay && ax <= az) {
    hx = 1;
  } else if (ay <= az) {
    hy = 1;
  } else {
    hz = 1;
  }
  let ux = hy * l.z - hz * l.y;
  let uy = hz * l.x - hx * l.z;
  let uz = hx * l.y - hy * l.x;
  const ulen = Math.hypot(ux, uy, uz);
  ux /= ulen;
  uy /= ulen;
  uz /= ulen;
  return {
    u: { x: ux, y: uy, z: uz },
    v: {
      x: l.y * uz - l.z * uy,
      y: l.z * ux - l.x * uz,
      z: l.x * uy - l.y * ux,
    },
  };
}

/** Horizontal lengths below this are treated as a vertical direction (no horizontal travel). */
export const SHADOW_MIN_HORIZONTAL = 1e-6;

/** One light-disk strip: its sweep direction and the slopes it evaluates (unrounded). */
export interface ShadowSweepDirection {
  /** unit horizontal direction TOWARD the light (0, 0 = vertical: always lit) */
  readonly dirX: number;
  readonly dirY: number;
  /** horizontal length of the strip's mid direction (maxDistance -> horizontal reach) */
  readonly horizontal: number;
  /** light slopes `z / |xy|` of the strip's elevation samples */
  readonly slopes: readonly number[];
}

/** Area fraction of the unit disk with abscissa < a (a in [-1, 1]). */
function diskAreaBelow(a: number): number {
  return (a * Math.sqrt(Math.max(0, 1 - a * a)) + Math.asin(a)) / Math.PI + 0.5;
}

/** The abscissa whose area fraction is `q` (bisection; deterministic f64). */
function diskQuantile(q: number): number {
  let lo = -1;
  let hi = 1;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (diskAreaBelow(mid) < q) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

function directionOf(x: number, y: number, z: number): ShadowSweepDirection | null {
  const len = Math.hypot(x, y, z);
  if (!(len > 0)) return null;
  const nx = x / len;
  const ny = y / len;
  const nz = z / len;
  const h = Math.hypot(nx, ny);
  if (!(h > SHADOW_MIN_HORIZONTAL)) {
    return { dirX: 0, dirY: 0, horizontal: 0, slopes: [nz >= 0 ? Infinity : -Infinity] };
  }
  return { dirX: nx / h, dirY: ny / h, horizontal: h, slopes: [nz / h] };
}

/**
 * The light-disk sample set (f64, unrounded): one entry per sweep. The hard
 * path (`angularRadius <= 0` or `samples <= 1`) is one sweep along `light`
 * with one slope. Callers pass the CANONICAL f32 light direction (the value
 * the encoded scene header carries) and sanitized radius / samples.
 */
export function computeShadowSweepDirections(
  light: XYZ,
  angularRadius: number,
  samples: number,
): ShadowSweepDirection[] {
  const len = Math.hypot(light.x, light.y, light.z);
  const L = len > 0 ? { x: light.x / len, y: light.y / len, z: light.z / len } : { x: 0, y: 0, z: 1 };
  if (!(angularRadius > 0) || samples <= 1) {
    const d = directionOf(L.x, L.y, L.z);
    return d === null ? [] : [d];
  }
  const n = Math.max(1, Math.min(SHADOW_MAX_SAMPLES, Math.floor(samples)));
  const E = SHADOW_SWEEP_ELEVATIONS;
  const h = Math.hypot(L.x, L.y);
  let U: XYZ;
  let V: XYZ;
  if (h > SHADOW_MIN_HORIZONTAL) {
    U = { x: -L.y / h, y: L.x / h, z: 0 };
    V = { x: L.y * U.z - L.z * U.y, y: L.z * U.x - L.x * U.z, z: L.x * U.y - L.y * U.x };
  } else {
    const basis = orthoBasis(L);
    U = basis.u;
    V = basis.v;
  }
  const out: ShadowSweepDirection[] = [];
  for (let i = 0; i < n; i++) {
    const a = diskQuantile((i + 0.5) / n);
    const chord = Math.sqrt(Math.max(0, 1 - a * a));
    const mx = L.x + angularRadius * a * U.x;
    const my = L.y + angularRadius * a * U.y;
    const mz = L.z + angularRadius * a * U.z;
    const mid = directionOf(mx, my, mz);
    if (mid === null) continue;
    if (mid.horizontal <= 0) {
      out.push({ ...mid, slopes: new Array<number>(E).fill(mid.slopes[0]) });
      continue;
    }
    const slopes: number[] = [];
    for (let j = 0; j < E; j++) {
      const b = chord * ((2 * (j + 0.5)) / E - 1);
      const dx = mx + angularRadius * b * V.x;
      const dy = my + angularRadius * b * V.y;
      const dz = mz + angularRadius * b * V.z;
      const dh = Math.hypot(dx, dy);
      slopes.push(dh > SHADOW_MIN_HORIZONTAL * Math.hypot(dx, dy, dz) ? dz / dh : dz >= 0 ? Infinity : -Infinity);
    }
    out.push({ ...mid, slopes });
  }
  return out;
}

/**
 * Fixed-point scale of the line slope: `minorPerMajor = slopeFixed /
 * SHADOW_SLOPE_ONE`. Integer line geometry makes the receiver/line mapping
 * exact and identical on every backend and in every kernel (no f32
 * rounding or fused multiply-add can move a texel to another line). The
 * azimuth is quantized by at most 1 / 32768 in slope (about 3e-5 rad).
 */
export const SHADOW_SLOPE_SHIFT = 14;
export const SHADOW_SLOPE_ONE = 1 << SHADOW_SLOPE_SHIFT;

/** Largest render extent along one axis the integer line geometry supports. */
export const SHADOW_MAX_EXTENT = 65535;

/**
 * One planned sweep in RENDER texels: everything both backends need, f32
 * rounded once. The sweep walks the MAJOR axis (x when |dirX| >= |dirY|)
 * from the light side (`up`: the light is toward +major, so the walk runs
 * from the last major texel down to 0). Walk step `j` visits major texel
 * `a = up ? majorExtent - 1 - j : j`. With `num = slopeFixed * a +
 * SHADOW_SLOPE_ONE / 2`, line `l` crosses major texel `a` at the minor
 * receiver texel `r = l + (num >> SHADOW_SLOPE_SHIFT)` (the nearest line to
 * the texel center) and its occluder sample sits at the minor interpolation
 * coordinate `f32(r - 0.5) + frac` with `frac = (num & (ONE - 1)) / ONE`
 * (exact in f32), bilinear along the minor axis, valid inside
 * `[0, minorExtent - 1]`.
 */
export interface ShadowSweepPlan {
  readonly xMajor: boolean;
  readonly up: boolean;
  /** integer slope: minor texels per major texel times SHADOW_SLOPE_ONE (|value| <= ONE) */
  readonly slopeFixed: number;
  /** `slopeFixed / SHADOW_SLOPE_ONE` */
  readonly minorPerMajor: number;
  /** f32 `slope * step` per elevation sample (scene units of height per walk step) */
  readonly slopeSteps: readonly number[];
  /** occluders at most this many walk steps upstream count; 0 = unbounded */
  readonly window: number;
  /** first line index and number of lines */
  readonly lineMin: number;
  readonly lineCount: number;
}

export interface ShadowSweepFramePlan {
  readonly sweeps: readonly ShadowSweepPlan[];
  /** lit samples of inactive (vertical) sweeps, added to every texel's count */
  readonly litSamples: number;
  /** total samples (the visibility denominator) */
  readonly totalSamples: number;
  /** elevations per sweep (1 on the hard path) */
  readonly elevations: number;
}

/** Receiver minor offset `num >> SHIFT` of line 0 at major texel `a` (exact integer math). */
export function sweepLineOffset(slopeFixed: number, a: number): number {
  return Math.floor((slopeFixed * a + SHADOW_SLOPE_ONE / 2) / SHADOW_SLOPE_ONE);
}

/** Fraction `(num & (ONE - 1)) / ONE` of line 0 at major texel `a` (exact). */
export function sweepLineFraction(slopeFixed: number, a: number): number {
  const num = slopeFixed * a + SHADOW_SLOPE_ONE / 2;
  return (num - Math.floor(num / SHADOW_SLOPE_ONE) * SHADOW_SLOPE_ONE) / SHADOW_SLOPE_ONE;
}

/**
 * Plan every sweep of one frame for a `width x height` render extent at
 * `dpr`. `maxDistance` (scene units, along the 3D light direction like the
 * historical ray march) becomes the per-sweep horizontal reach
 * `maxDistance * |mid direction xy|` and then a window in walk steps
 * (`floor(reach / step)`, 0 = unbounded when it covers the whole walk, or
 * when `occluderBound` proves no caster can reach past it: an upper bound of
 * the caster heights that does not exceed `bias + minSlope * reach`, given
 * non-negative receiver heights). Either way the result is the same; the
 * bound only selects the cheaper walk.
 */
export function planShadowSweeps(
  directions: readonly ShadowSweepDirection[],
  width: number,
  height: number,
  dpr: number,
  maxDistance: number,
  occluderBound?: { readonly maxCasterHeight: number; readonly bias: number },
): ShadowSweepFramePlan {
  if (width > SHADOW_MAX_EXTENT || height > SHADOW_MAX_EXTENT) {
    throw new Error(`render extent ${width}x${height} exceeds the shadow sweep limit ${SHADOW_MAX_EXTENT}`);
  }
  const elevations = directions.reduce((m, d) => Math.max(m, d.slopes.length), 1);
  const sweeps: ShadowSweepPlan[] = [];
  let litSamples = 0;
  let totalSamples = 0;
  for (const d of directions) {
    totalSamples += d.slopes.length;
    if (d.horizontal <= 0) {
      litSamples += d.slopes.length;
      continue;
    }
    const xMajor = Math.abs(d.dirX) >= Math.abs(d.dirY);
    const major = xMajor ? d.dirX : d.dirY;
    const minor = xMajor ? d.dirY : d.dirX;
    const majorExtent = xMajor ? width : height;
    const minorExtent = xMajor ? height : width;
    const slopeFixed = Math.max(
      -SHADOW_SLOPE_ONE,
      Math.min(SHADOW_SLOPE_ONE, Math.round((minor / major) * SHADOW_SLOPE_ONE)),
    ) || 0; // no negative zero
    const minorPerMajor = slopeFixed / SHADOW_SLOPE_ONE;
    const step = Math.hypot(1, minorPerMajor) / dpr; // scene units per walk step
    const reach = maxDistance * d.horizontal;
    const windowSteps = Math.floor(reach / step);
    // The window can only exclude an occluder farther than `reach`, which
    // needs Hc > h + bias + k * s > bias + k * reach (receiver heights are
    // >= 0). When no caster is that tall for any slope of the sweep, the
    // unbounded walk is exactly equivalent (and much cheaper on the GPU).
    const minSlope = Math.min(...d.slopes);
    const irrelevant =
      occluderBound !== undefined &&
      minSlope > 0 &&
      occluderBound.maxCasterHeight <= occluderBound.bias + minSlope * reach;
    // The longest in-field upstream distance of a line, in walk steps: the
    // major extent, or less when the line crosses the minor extent first.
    const maxSpan =
      slopeFixed === 0
        ? majorExtent - 1
        : Math.min(majorExtent - 1, Math.ceil((minorExtent + 1) / Math.abs(minorPerMajor)));
    const window = windowSteps >= maxSpan || irrelevant ? 0 : Math.max(1, windowSteps);
    const slopeSteps = d.slopes.map((k) => Math.fround(Number.isFinite(k) ? k * step : k > 0 ? 3.0e38 : -3.0e38));
    const offA = sweepLineOffset(slopeFixed, 0);
    const offB = sweepLineOffset(slopeFixed, majorExtent - 1);
    const lineMin = 0 - Math.max(offA, offB);
    const lineMax = minorExtent - 1 - Math.min(offA, offB);
    sweeps.push({
      xMajor,
      up: major > 0,
      slopeFixed,
      minorPerMajor,
      slopeSteps,
      window,
      lineMin,
      lineCount: lineMax - lineMin + 1,
    });
  }
  return { sweeps, litSamples, totalSamples: Math.max(1, totalSamples), elevations };
}

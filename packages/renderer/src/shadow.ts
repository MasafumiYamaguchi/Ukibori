import { HostBuffer } from "./buffer";
import { clamp } from "./math";
import { NO_OWNER } from "./compose";
import { VISIBILITY_SPEC } from "./types";
import type { Scene } from "./scene";
import type { ShadowReconstructionOptions } from "./shadow-reconstruct";
import {
  computeShadowSweepDirections,
  planShadowSweeps,
  sanitizeAngularRadius,
  sanitizeShadowSamples,
  sweepLineFraction,
  sweepLineOffset,
} from "./shadow-sampling";
import type { ShadowResolution, ShadowSweepFramePlan, ShadowSweepPlan } from "./shadow-sampling";

/**
 * Cast shadows by height-field SWEEPS (phase 3-1) — the CPU reference of the
 * GPU shadow pass (`gpu/shadow-pass.ts`).
 *
 * ## Meaning
 *
 * For a light direction with horizontal unit direction `d` (toward the
 * light) and slope `k = z / |xy|`, a receiver `p` with height `h(p)` is
 * occluded when some point `u = p + s d` upstream (`0 < s <= reach`, `reach =
 * maxDistance * |xy|`) of the CASTER height field satisfies
 *
 *     Hc(u) > h(p) + bias + k * s                (strict)
 *
 * — the historical ray-march test (`sample > rayZ + bias` with `rayZ = h +
 * Lz t`, `s = |L.xy| t`), but evaluated for every receiver at once: along a
 * line parallel to `d`, walked from the light side with walk index `j`
 * (horizontal step `step`), the test is `max_{j' < j, j - j' <= window}
 * (Hc_j' + k step j') > h_j + bias + k step j`, so one running (windowed)
 * maximum per line decides every receiver on it. Work is texels x sweeps,
 * independent of the shadow length.
 *
 * ## Discretization (fixed here, shared with the GPU through
 * `planShadowSweeps` in `shadow-sampling.ts`)
 *
 * - The walk advances ONE render texel along the major axis (x when
 *   `|d.x| >= |d.y|`); lines are 1 texel apart along the minor axis, so at
 *   every major texel each minor texel belongs to exactly one line: the
 *   line whose minor coordinate is within half a texel (nearest line). The
 *   receiver's own height is its texel's value of the FULL height field.
 *   The line slope is a fixed-point integer (`SHADOW_SLOPE_ONE`), so the
 *   receiver-to-line mapping is exact integer arithmetic on every backend.
 * - The occluder sample of a line at a major texel is the caster field at
 *   the texel center along the major axis and linearly interpolated along
 *   the minor axis (bilinear sampling with one exact axis); samples outside
 *   `[0, minorExtent - 1]` do not exist (the historical march stopped at the
 *   pixel-center rectangle).
 * - The horizontal step is `hypot(1, minorPerMajor) / dpr` scene units, so
 *   `bias`, `maxDistance` and heights stay in scene units at any DPR.
 * - `maxDistance` becomes a window in walk steps (`floor(reach / step)`);
 *   when the window covers the whole walk it is unbounded.
 *
 * ## Hard / soft
 *
 * Hard (`angularRadius <= 0` or `samples <= 1`): one sweep along the light
 * with its slope; visibility is exactly 0 or 1. Soft: the light disk is
 * sampled with `samples` azimuth sweeps x `SHADOW_SWEEP_ELEVATIONS` slopes
 * each (see `shadow-sampling.ts`). Per sweep, the occluded fraction of the
 * strip's elevation range is the zero crossing of the per-elevation margins
 * interpolated across the elevation samples (`sweepCoverage`, quantized to
 * 1/255), so the penumbra along the light is continuous instead of
 * `SHADOW_SWEEP_ELEVATIONS` steps; visibility is the lit fraction averaged
 * over the sweeps.
 *
 * ## Receivers
 *
 * With an `objectId` buffer, a texel owned by a surface with
 * `receivesShadow = false` keeps visibility 1. The base plane (`NO_OWNER`,
 * height 0) receives. A vertical light (no horizontal travel) casts no
 * shadow.
 *
 * ## Parity
 *
 * The GPU computes the same sweeps in f32 (docs/reports/PARITY_POLICY.md):
 * this reference accumulates in f64 with the identical f32 plan values, so
 * the two agree except where a value sits on a comparison boundary.
 */

export interface ShadowOptions {
  /**
   * Deprecated (phase 3-1): accepted and ignored. The sweep always advances
   * one render texel per step; there is no ray-march step any more.
   */
  stepSize?: number;
  /**
   * Maximum shadow reach along the light direction in scene units (default:
   * sceneDiagonal / |L.xy|, i.e. unbounded). An occluder farther than
   * `maxDistance * |L.xy|` horizontally does not shadow a receiver.
   */
  maxDistance?: number;
  /** self-shadow acne bias in scene units (default 0.5, must be >= 0) */
  bias?: number;
  /**
   * Area-light sample count for SOFT cast shadows: one of {1, 4, 8, 16}, the
   * number of sweeps across the light disk (each also evaluates
   * `SHADOW_SWEEP_ELEVATIONS` elevations along the light). Only effective
   * when the scene light carries `angularRadius > 0`; 1 selects the hard
   * path. Invalid values fall back to `DEFAULT_SHADOW_SAMPLES` (4).
   */
  samples?: number;
  /**
   * Display-field post-process of the visibility (see `shadow-reconstruct.ts`).
   * Since phase 3-1 only the HARD path uses it (ring edge refinement); soft
   * sweeps are noise-free, so the soft bilateral filter no longer runs and
   * the option is accepted and ignored there.
   */
  reconstruction?: ShadowReconstructionOptions;
  /**
   * Deprecated (phase 3-1): accepted and ignored. The visibility field is
   * always computed at the render resolution.
   */
  resolution?: ShadowResolution;
}

/** Shadow-pass options including the ownership/caster buffers (#18 castsShadow/receivesShadow). */
export interface VisibilityOptions extends ShadowOptions {
  /**
   * Ownership buffer (u32, NO_OWNER = base plane) from the FULL composed
   * scene. When provided, a pixel owned by a surface with
   * `receivesShadow = false` keeps visibility 1.
   */
  objectId?: HostBuffer;
  /**
   * Caster-only height field (#18): composed from surfaces with
   * `castsShadow = true` only. Occlusion samples this field. Defaults to
   * `height` when omitted (all surfaces cast).
   */
  casterHeight?: HostBuffer;
  /**
   * Render extent DPR (#27): render texel (tx, ty) sits at logical scene
   * position ((tx + 0.5) / dpr, (ty + 0.5) / dpr); bias / maxDistance /
   * heights stay in scene units. Default 1.
   */
  dpr?: number;
}

export interface ShadowRayResult {
  occluded: boolean;
  /** 3D distance along the light of the last evaluated sample */
  t: number;
  sampleX: number;
  sampleY: number;
  /** caster height at the blocking sample (or the last evaluated sample) */
  blockingHeight: number;
  /** threshold height (receiver + slope * horizontal distance) at that sample, without bias */
  rayZ: number;
}

export interface ShadowMarchSample {
  t: number;
  sampleX: number;
  sampleY: number;
  /** caster height at the sample */
  height: number;
  /** receiver height + slope * horizontal distance at the sample (without bias) */
  rayZ: number;
  /** true for the blocking sample (the trace stops there) */
  occluded: boolean;
}

/** Frame-wide shadow state, prepared once per `computeVisibility` call. */
export interface ShadowContext {
  readonly bias: number;
  readonly maxDistance: number;
  readonly lx: number;
  readonly ly: number;
  readonly lz: number;
  /** render extent DPR */
  readonly dpr: number;
  /** field used for occlusion sampling (caster-only field, or the full height) */
  readonly sampleHeight: HostBuffer;
  /** ownership buffer for receivesShadow (null = everything receives) */
  readonly objectId: HostBuffer | null;
  /** sanitized sample count (azimuth sweeps; 1 on the hard path) */
  readonly samples: number;
  /** f32 light angular radius in radians (0 = hard path) */
  readonly angularRadius: number;
  /** the planned sweeps (identical values to the GPU uniform) */
  readonly plan: ShadowSweepFramePlan;
}

const DEFAULT_BIAS = 0.5;
const DEFAULT_DPR = 1;

/** Default `maxDistance`: the logical scene diagonal over |L.xy| (unbounded in practice). */
export function defaultShadowMaxDistance(
  renderWidth: number,
  renderHeight: number,
  dpr: number,
  lightXYLength: number,
): number {
  const diagonal = Math.hypot(renderWidth / dpr, renderHeight / dpr);
  return Math.fround(lightXYLength > 1e-6 ? diagonal / lightXYLength : diagonal);
}

export function prepareShadowContext(
  scene: Scene,
  height: HostBuffer,
  options: VisibilityOptions = {},
): ShadowContext {
  const { width, height: h } = height.spec;
  const bias = sanitizeF32NonNegative(options.bias, DEFAULT_BIAS);
  const dpr = sanitizeF32StrictPositive(options.dpr, DEFAULT_DPR);
  // The canonical f32 light direction (what the encoded header carries).
  const lx = Math.fround(scene.light.direction.x);
  const ly = Math.fround(scene.light.direction.y);
  const lz = Math.fround(scene.light.direction.z);
  const maxDistance = sanitizeF32StrictPositive(
    options.maxDistance,
    defaultShadowMaxDistance(width, h, dpr, Math.hypot(lx, ly)),
  );
  const angularRadius = sanitizeAngularRadius(
    typeof scene.light.angularRadius === "number" ? scene.light.angularRadius : undefined,
  );
  const samples = sanitizeShadowSamples(options.samples);
  const soft = angularRadius > 0 && samples > 1;
  const directions = computeShadowSweepDirections(
    { x: lx, y: ly, z: lz },
    soft ? angularRadius : 0,
    soft ? samples : 1,
  );
  return {
    bias,
    maxDistance,
    lx,
    ly,
    lz,
    dpr,
    sampleHeight: options.casterHeight ?? height,
    objectId: options.objectId ?? null,
    samples: soft ? samples : 1,
    angularRadius,
    plan: planShadowSweeps(directions, width, h, dpr, maxDistance, {
      maxCasterHeight: fieldMax(options.casterHeight ?? height),
      bias,
    }),
  };
}

function fieldMax(field: HostBuffer): number {
  let max = -Infinity;
  for (let y = 0; y < field.spec.height; y++) {
    for (let x = 0; x < field.spec.width; x++) {
      const v = field.get(x, y, 0);
      if (v > max) max = v;
    }
  }
  return Number.isFinite(max) ? max : Infinity;
}

/**
 * Bilinear sample of the height field at a CONTINUOUS DPR-1 scene position
 * (texel-center convention, edges replicated).
 */
export function sampleHeightAt(height: HostBuffer, x: number, y: number): number {
  return bilinearHeightAt(height, x - 0.5, y - 0.5);
}

function bilinearHeightAt(height: HostBuffer, fx: number, fy: number): number {
  const { width, height: h } = height.spec;
  const cx = clamp(fx, 0, width - 1);
  const cy = clamp(fy, 0, h - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(x0 + 1, width - 1);
  const y1 = Math.min(y0 + 1, h - 1);
  const tx = cx - x0;
  const ty = cy - y0;
  const v00 = height.get(x0, y0, 0);
  const v10 = height.get(x1, y0, 0);
  const v01 = height.get(x0, y1, 0);
  const v11 = height.get(x1, y1, 0);
  const top = v00 + (v10 - v00) * tx;
  const bottom = v01 + (v11 - v01) * tx;
  return top + (bottom - top) * ty;
}

/**
 * Occluded fraction of a strip's elevation range from the per-elevation
 * margins `m_e = runningMax_e - threshold_e` (occluded where `m_e > 0`;
 * decreasing in `e` because the slopes increase), quantized to 0..255: the
 * zero crossing of the piecewise-linear interpolation through
 * `(p_e = (e + 0.5) / E, m_e)`, extended linearly past both end samples and
 * clamped to [0, 1]. With one elevation (the hard path) it is exactly 0 or
 * 255 from the strict comparison. Mirrors `quantizedCoverage` in the WGSL.
 */
export function sweepCoverage(margins: ArrayLike<number>): number {
  const E = margins.length;
  let p: number;
  if (E === 1) {
    p = margins[0] > 0 ? 1 : 0;
  } else if (margins[E - 1] > 0) {
    const d = margins[E - 2] - margins[E - 1];
    p = d > 0 ? (E - 0.5) / E + (margins[E - 1] / d) / E : 1;
  } else if (!(margins[0] > 0)) {
    const d = margins[0] - margins[1];
    p = d > 0 ? 0.5 / E + (margins[0] / d) / E : 0;
  } else {
    let e = 0;
    while (e + 1 < E && margins[e + 1] > 0) e += 1;
    p = (e + 0.5) / E + (margins[e] / (margins[e] - margins[e + 1])) / E;
  }
  const clamped = Math.min(1, Math.max(0, Number.isNaN(p) ? 0 : p));
  return Math.floor(clamped * 255 + 0.5);
}

/**
 * One sweep: the quantized occluded coverage (0..255) of every receiver
 * texel, written into `coverage` (row-major render texels). A finite window
 * uses the same van Herk / Gil-Werman split as the GPU: forward maxima reset
 * at every block start and backward suffix maxima per block; the receiver's
 * coverage is the larger of the two parts.
 */
function sweepInto(
  sweep: ShadowSweepPlan,
  bias: number,
  receiverHeight: Float32Array,
  caster: Float32Array,
  width: number,
  height: number,
  coverage: Uint8Array,
): void {
  const majorExtent = sweep.xMajor ? width : height;
  const minorExtent = sweep.xMajor ? height : width;
  const E = sweep.slopeSteps.length;
  const kd = sweep.slopeSteps;
  const window = sweep.window;
  // per walk step: receiver minor offset of line 0 and the sample fraction
  // (exact integer line geometry, see `planShadowSweeps`)
  const baseFloor = new Int32Array(majorExtent);
  const baseFrac = new Float64Array(majorExtent);
  const majorAt = new Int32Array(majorExtent);
  for (let j = 0; j < majorExtent; j++) {
    const a = sweep.up ? majorExtent - 1 - j : j;
    majorAt[j] = a;
    baseFloor[j] = sweepLineOffset(sweep.slopeFixed, a);
    baseFrac[j] = sweepLineFraction(sweep.slopeFixed, a);
  }
  const index = sweep.xMajor
    ? (a: number, r: number) => r * width + a
    : (a: number, r: number) => a * width + r;
  const NEG = -Infinity;
  const samples = new Float64Array(majorExtent);
  const receivers = new Int32Array(majorExtent);
  const running = new Float64Array(E);
  const margins = new Float64Array(E);
  const coverageAt = (j: number, t: number, maxima: Float64Array): number => {
    const threshold = receiverHeight[t] + bias;
    for (let e = 0; e < E; e++) margins[e] = maxima[e] - (threshold + kd[e] * j);
    return sweepCoverage(margins);
  };
  for (let n = 0; n < sweep.lineCount; n++) {
    const l = sweep.lineMin + n;
    // the line's samples and receivers
    for (let j = 0; j < majorExtent; j++) {
      const a = majorAt[j];
      const r = l + baseFloor[j];
      receivers[j] = r >= 0 && r < minorExtent ? index(a, r) : -1;
      const fy = Math.fround(r - 0.5 + baseFrac[j]);
      if (fy >= 0 && fy <= minorExtent - 1) {
        const y0 = Math.floor(fy);
        const y1 = Math.min(y0 + 1, minorExtent - 1);
        const c0 = caster[index(a, y0)];
        const c1 = caster[index(a, y1)];
        samples[j] = c0 + (c1 - c0) * (fy - y0);
      } else {
        samples[j] = NEG;
      }
    }
    // forward walk (block resets when windowed)
    running.fill(NEG);
    for (let j = 0; j < majorExtent; j++) {
      const t = receivers[j];
      if (t >= 0) coverage[t] = coverageAt(j, t, running);
      if (window !== 0 && j % window === 0) running.fill(NEG);
      if (samples[j] !== NEG) {
        for (let e = 0; e < E; e++) {
          const p = samples[j] + kd[e] * j;
          if (p > running[e]) running[e] = p;
        }
      }
    }
    if (window === 0) continue;
    // backward suffix maxima per block, resolving the receiver `window`
    // steps downstream
    for (let blockStart = 0; blockStart < majorExtent; blockStart += window) {
      running.fill(NEG);
      for (let j = Math.min(blockStart + window - 1, majorExtent - 1); j >= blockStart; j--) {
        if (samples[j] !== NEG) {
          for (let e = 0; e < E; e++) {
            const p = samples[j] + kd[e] * j;
            if (p > running[e]) running[e] = p;
          }
        }
        const i = j + window;
        if (i < majorExtent && receivers[i] >= 0) {
          const t = receivers[i];
          coverage[t] = Math.max(coverage[t], coverageAt(i, t, running));
        }
      }
    }
  }
}

/**
 * Cast-shadow visibility for every render texel in `[0, 1]`: `1` = fully lit,
 * `0` = fully occluded, and on the soft path the lit fraction of the light
 * samples. See the module doc for the sweep definition.
 */
export function computeVisibility(
  scene: Scene,
  height: HostBuffer,
  options: VisibilityOptions = {},
): HostBuffer {
  const ctx = prepareShadowContext(scene, height, options);
  const { width, height: h } = height.spec;
  const total = width * h;
  const receiver = new Float32Array(total);
  const caster = new Float32Array(total);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < width; x++) {
      receiver[y * width + x] = height.get(x, y, 0);
      caster[y * width + x] = ctx.sampleHeight.get(x, y, 0);
    }
  }
  // visible samples x 255 per texel
  const visible = new Float64Array(total).fill(ctx.plan.litSamples * 255);
  const coverage = new Uint8Array(total);
  for (const sweep of ctx.plan.sweeps) {
    sweepInto(sweep, ctx.bias, receiver, caster, width, h, coverage);
    const E = sweep.slopeSteps.length;
    for (let g = 0; g < total; g++) visible[g] += E * (255 - coverage[g]);
  }
  const out = new HostBuffer(VISIBILITY_SPEC(width, h));
  const denominator = ctx.plan.totalSamples;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < width; x++) {
      let receives = true;
      if (ctx.objectId !== null) {
        const owner = ctx.objectId.get(x, y, 0);
        receives = owner === NO_OWNER ? true : (scene.surfaces[owner]?.receivesShadow ?? true);
      }
      const g = y * width + x;
      out.set(x, y, 0, receives ? Math.fround(visible[g] / (denominator * 255)) : 1);
    }
  }
  return out;
}

/**
 * Debug trace of ONE receiver along the center light direction with the
 * sweep's meaning: upstream samples every walk step (`step` scene units
 * horizontally) up to the horizontal reach, each compared with
 * `h + bias + k * s`. Not used by `computeVisibility` (which decides every
 * receiver at once); meant for visualization and tests.
 */
export function marchShadowRay(
  scene: Scene,
  height: HostBuffer,
  px: number,
  py: number,
  options: VisibilityOptions = {},
): ShadowMarchSample[] {
  const ctx = prepareShadowContext(scene, height, { ...options, samples: 1 });
  const samples: ShadowMarchSample[] = [];
  const hxy = Math.hypot(ctx.lx, ctx.ly);
  if (!(hxy > 1e-6)) return samples;
  const len = Math.hypot(ctx.lx, ctx.ly, ctx.lz);
  const dx = ctx.lx / hxy;
  const dy = ctx.ly / hxy;
  const k = ctx.lz / hxy;
  const step = Math.hypot(1, Math.min(Math.abs(dx), Math.abs(dy)) / Math.max(Math.abs(dx), Math.abs(dy))) / ctx.dpr;
  const reach = ctx.maxDistance * (hxy / len);
  const { width, height: h } = height.spec;
  const fx0 = px * ctx.dpr - 0.5;
  const fy0 = py * ctx.dpr - 0.5;
  const receiverZ = bilinearHeightAt(height, fx0, fy0);
  for (let n = 1; n * step <= reach; n++) {
    const s = n * step;
    const sx = px + dx * s;
    const sy = py + dy * s;
    const fx = sx * ctx.dpr - 0.5;
    const fy = sy * ctx.dpr - 0.5;
    if (fx < 0 || fx > width - 1 || fy < 0 || fy > h - 1) break;
    const sample = bilinearHeightAt(ctx.sampleHeight, fx, fy);
    const rayZ = receiverZ + k * s;
    const occluded = sample > rayZ + ctx.bias;
    samples.push({ t: s * (len / hxy), sampleX: sx, sampleY: sy, height: sample, rayZ, occluded });
    if (occluded) break;
  }
  return samples;
}

/** Summary of `marchShadowRay` (the blocking or last evaluated sample). */
export function traceShadowRay(
  scene: Scene,
  height: HostBuffer,
  px: number,
  py: number,
  options: VisibilityOptions = {},
): ShadowRayResult {
  const samples = marchShadowRay(scene, height, px, py, options);
  const last = samples[samples.length - 1];
  if (last === undefined) {
    const z = sampleHeightAt(height, px * (options.dpr ?? 1), py * (options.dpr ?? 1));
    return { occluded: false, t: 0, sampleX: px, sampleY: py, blockingHeight: z, rayZ: z };
  }
  return {
    occluded: last.occluded,
    t: last.t,
    sampleX: last.sampleX,
    sampleY: last.sampleY,
    blockingHeight: last.height,
    rayZ: last.rayZ,
  };
}

/**
 * f32-packed strict-positive sanitizer: accepts only values whose f32
 * rounding is finite and strictly positive.
 */
function sanitizeF32StrictPositive(v: number | undefined, fallback: number): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    return fallback;
  }
  const rounded = Math.fround(v);
  return Number.isFinite(rounded) && rounded > 0 ? rounded : fallback;
}

/** f32-packed non-negative sanitizer. */
function sanitizeF32NonNegative(v: number | undefined, fallback: number): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    return fallback;
  }
  const rounded = Math.fround(v);
  return Number.isFinite(rounded) && rounded >= 0 ? rounded : fallback;
}

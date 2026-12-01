/**
 * Finishing passes on the lit color buffer: ambient occlusion from the
 * height field, then edge anti-aliasing. Both are off by default and both
 * run on the opaque sRGB color the lighting pass produced, before emissive
 * effects and presentation, so downstream compositing is unchanged.
 *
 * - Ambient occlusion darkens texels that nearby relief rises above: the
 *   foot of a wall, the corners of a recess. It is a horizon estimate over 12
 *   directions x 8 steps, faded linearly with distance, and scales the whole lit color (direct light and
 *   emission included), so it is a contact-shading approximation rather than
 *   an ambient-only term.
 * - Anti-aliasing is an edge-directed filter over luma contrast. A single
 *   height per texel cannot hold a partially covered edge, so steep steps and
 *   ownership changes alias; this blends along them after the fact.
 *
 * Occlusion depends on the height field alone, never on light or material,
 * so its per-texel factor is kept and reused until the relief changes; a
 * frame that only moves the light multiplies by the retained factor.
 *
 * GPU twin: gpu/finish-wgsl.ts. Arithmetic is kept in f32 so the two agree
 * to within a byte.
 */
import { HostBuffer } from "./buffer";

export interface FinishOptions {
  /** `radius` in scene units (default 12), `intensity` in [0, 4] (default 1). */
  readonly ambientOcclusion?: { readonly radius?: number; readonly intensity?: number };
  readonly antialias?: boolean;
}

export interface EffectiveFinish {
  readonly aoRadius: number;
  readonly aoIntensity: number;
  readonly antialias: boolean;
}

export const FINISH_AO_DIRECTIONS = 12;
export const FINISH_AO_STEPS = 8;
export const DEFAULT_AO_RADIUS = 12;
export const DEFAULT_AO_INTENSITY = 1;

const f = Math.fround;

export function sanitizeFinish(options: FinishOptions | undefined): EffectiveFinish {
  const ao = options?.ambientOcclusion;
  const number = (value: number | undefined, fallback: number, max: number) =>
    f(typeof value === "number" && Number.isFinite(value) ? Math.min(max, Math.max(0, value)) : fallback);
  const aoRadius = ao ? number(ao.radius, DEFAULT_AO_RADIUS, 256) : 0;
  const aoIntensity = ao ? number(ao.intensity, DEFAULT_AO_INTENSITY, 4) : 0;
  const active = aoRadius > 0 && aoIntensity > 0;
  return { aoRadius: active ? aoRadius : 0, aoIntensity: active ? aoIntensity : 0, antialias: options?.antialias === true };
}

/** Scale the scene-unit radius into a device-pixel scene (the DOM layer's space). */
export function scaleFinish(options: FinishOptions | undefined, dpr: number): FinishOptions | undefined {
  const ao = options?.ambientOcclusion;
  if (!options || !ao) return options;
  return { ...options, ambientOcclusion: { ...ao, radius: (typeof ao.radius === "number" && Number.isFinite(ao.radius) ? ao.radius : DEFAULT_AO_RADIUS) * dpr } };
}

export function finishActive(finish: EffectiveFinish | undefined): finish is EffectiveFinish {
  return finish !== undefined && (finish.aoIntensity > 0 || finish.antialias);
}

/** Evenly spaced unit directions, offset half a step, f32-rounded (mirrored as WGSL constants). */
export const FINISH_AO_DIRECTION_TABLE: readonly (readonly [number, number])[] = Array.from({ length: FINISH_AO_DIRECTIONS }, (_, i) => {
  const a = (i + 0.5) * 2 * Math.PI / FINISH_AO_DIRECTIONS;
  return [f(Math.cos(a)), f(Math.sin(a))] as const;
});

const decode = (byte: number) => {
  const c = f(byte / 255);
  return c <= 0.04045 ? f(c / 12.92) : f(Math.pow(f(f(c + 0.055) / 1.055), 2.4));
};
const encode = (linear: number) => {
  const c = Math.min(1, Math.max(0, linear));
  const e = c <= 0.0031308 ? f(c * 12.92) : f(f(1.055 * f(Math.pow(c, 1 / 2.4))) - 0.055);
  return Math.floor(f(f(e * 255) + 0.5));
};

/** Occlusion factor in [0, 1] (1 = open) for one texel. `radius` is in texels. */
export function ambientOcclusionAt(height: Float32Array, width: number, rows: number, x: number, y: number, radius: number, intensity: number, dpr: number): number {
  const h0 = height[y * width + x];
  let occlusion = 0;
  for (const [dx, dy] of FINISH_AO_DIRECTION_TABLE) {
    let horizon = 0;
    for (let s = 1; s <= FINISH_AO_STEPS; s++) {
      const reach = f(f(radius * s) / FINISH_AO_STEPS);
      const sx = Math.min(width - 1, Math.max(0, Math.floor(f(f(f(x) + 0.5) + f(dx * reach)))));
      const sy = Math.min(rows - 1, Math.max(0, Math.floor(f(f(f(y) + 0.5) + f(dy * reach)))));
      // Heights are scene units; the run is texels / dpr scene units.
      const slope = f(f(f(height[sy * width + sx] - h0) * dpr) / reach);
      // Nearer relief counts fully; the farthest step fades to 1 / STEPS.
      horizon = Math.max(horizon, f(slope * f(f(FINISH_AO_STEPS + 1 - s) / FINISH_AO_STEPS)));
    }
    occlusion = f(occlusion + f(horizon / f(Math.sqrt(f(1 + f(horizon * horizon))))));
  }
  return Math.min(1, Math.max(0, f(1 - f(f(intensity * occlusion) / FINISH_AO_DIRECTIONS))));
}

/** Occlusion factor per texel for a height field. */
export function ambientOcclusionField(height: Float32Array, width: number, rows: number, finish: EffectiveFinish, dpr: number): Float32Array {
  const field = new Float32Array(width * rows);
  const radius = f(finish.aoRadius * dpr);
  for (let y = 0; y < rows; y++) for (let x = 0; x < width; x++)
    field[y * width + x] = ambientOcclusionAt(height, width, rows, x, y, radius, finish.aoIntensity, dpr);
  return field;
}

/**
 * Retains the occlusion field between calls. It is reused while the height
 * field, extent and occlusion settings are unchanged.
 */
export interface FinishCache {
  height?: Float32Array;
  field?: Float32Array;
  key?: string;
  /** Times the field was recomputed (observability). */
  recomputes: number;
}
export function createFinishCache(): FinishCache {
  return { recomputes: 0 };
}

function occlusionField(height: Float32Array, width: number, rows: number, finish: EffectiveFinish, dpr: number, cache: FinishCache | undefined): Float32Array {
  if (!cache) return ambientOcclusionField(height, width, rows, finish, dpr);
  const key = `${width}x${rows}@${dpr}:${finish.aoRadius}:${finish.aoIntensity}`;
  const kept = cache.height;
  let same = cache.field !== undefined && cache.key === key && kept !== undefined && kept.length === height.length;
  if (same) for (let i = 0; i < height.length; i++) if (kept![i] !== height[i]) { same = false; break; }
  if (!same) {
    cache.field = ambientOcclusionField(height, width, rows, finish, dpr);
    cache.height = height.slice();
    cache.key = key;
    cache.recomputes++;
  }
  return cache.field!;
}

function applyAmbientOcclusion(color: Uint8Array, field: Float32Array): Uint8Array {
  const out = new Uint8Array(color.length);
  for (let g = 0, i = 0; g < field.length; g++, i += 4) {
    const ao = field[g];
    for (let c = 0; c < 3; c++) out[i + c] = ao === 1 ? color[i + c] : encode(f(decode(color[i + c]) * ao));
    out[i + 3] = color[i + 3];
  }
  return out;
}

const LUMA = [f(0.299), f(0.587), f(0.114)] as const;
const AA_EDGE_MIN = f(1 / 32);
const AA_EDGE_RELATIVE = f(1 / 8);
const AA_REDUCE_MIN = f(1 / 128);
const AA_SPAN = 8;

function applyAntialias(color: Uint8Array, width: number, rows: number): Uint8Array {
  const out = new Uint8Array(color.length);
  const texel = (x: number, y: number, c: number) =>
    color[(Math.min(rows - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))) * 4 + c];
  const luma = (r: number, g: number, b: number) => f(f(f(f(r * LUMA[0]) + f(g * LUMA[1])) + f(b * LUMA[2])) / 255);
  const lumaAt = (x: number, y: number) => luma(texel(x, y, 0), texel(x, y, 1), texel(x, y, 2));
  /** Bilinear tap at continuous texel-center coordinates, clamped. */
  const tap = (px: number, py: number, into: number[]) => {
    const cx = Math.min(width - 1, Math.max(0, px)), cy = Math.min(rows - 1, Math.max(0, py));
    const x0 = Math.floor(cx), y0 = Math.floor(cy), tx = f(cx - x0), ty = f(cy - y0);
    for (let c = 0; c < 3; c++) {
      const top = f(texel(x0, y0, c) + f(f(texel(x0 + 1, y0, c) - texel(x0, y0, c)) * tx));
      const bottom = f(texel(x0, y0 + 1, c) + f(f(texel(x0 + 1, y0 + 1, c) - texel(x0, y0 + 1, c)) * tx));
      into[c] = f(top + f(f(bottom - top) * ty));
    }
  };
  const a = [0, 0, 0], b = [0, 0, 0], c0 = [0, 0, 0], c1 = [0, 0, 0];
  for (let y = 0; y < rows; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4;
    const nw = lumaAt(x - 1, y - 1), ne = lumaAt(x + 1, y - 1), sw = lumaAt(x - 1, y + 1), se = lumaAt(x + 1, y + 1), m = lumaAt(x, y);
    const lo = Math.min(m, nw, ne, sw, se), hi = Math.max(m, nw, ne, sw, se);
    out[i + 3] = color[i + 3];
    if (f(hi - lo) < Math.max(AA_EDGE_MIN, f(hi * AA_EDGE_RELATIVE))) {
      for (let c = 0; c < 3; c++) out[i + c] = color[i + c];
      continue;
    }
    let dx = f(f(sw + se) - f(nw + ne)), dy = f(f(nw + sw) - f(ne + se));
    const reduce = Math.max(f(f(f(f(nw + ne) + f(sw + se)) * 0.25) * AA_EDGE_RELATIVE), AA_REDUCE_MIN);
    const scale = f(1 / f(Math.min(Math.abs(dx), Math.abs(dy)) + reduce));
    dx = Math.min(AA_SPAN, Math.max(-AA_SPAN, f(dx * scale)));
    dy = Math.min(AA_SPAN, Math.max(-AA_SPAN, f(dy * scale)));
    const px = f(x), py = f(y);
    tap(f(px + f(dx * f(1 / 3 - 0.5))), f(py + f(dy * f(1 / 3 - 0.5))), a);
    tap(f(px + f(dx * f(2 / 3 - 0.5))), f(py + f(dy * f(2 / 3 - 0.5))), b);
    tap(f(px + f(dx * -0.5)), f(py + f(dy * -0.5)), c0);
    tap(f(px + f(dx * 0.5)), f(py + f(dy * 0.5)), c1);
    const inner = [0, 1, 2].map(c => f(f(a[c] + b[c]) * 0.5));
    const outer = [0, 1, 2].map(c => f(f(inner[c] * 0.5) + f(f(c0[c] + c1[c]) * 0.25)));
    const lumaOuter = luma(outer[0], outer[1], outer[2]);
    const chosen = lumaOuter < lo || lumaOuter > hi ? inner : outer;
    for (let c = 0; c < 3; c++) out[i + c] = Math.min(255, Math.max(0, Math.floor(f(chosen[c] + 0.5))));
  }
  return out;
}

/**
 * Apply the active finishing passes to an RGBA8 color buffer. Returns the
 * input buffer unchanged when nothing is active. Pass a `cache` to reuse the
 * occlusion field across calls with an unchanged height field.
 */
export function applyFinish(color: HostBuffer, height: HostBuffer, finish: EffectiveFinish, dpr = 1, cache?: FinishCache): HostBuffer {
  if (!finishActive(finish)) return color;
  const { width, height: rows } = color.spec;
  let data = color.data as Uint8Array;
  if (finish.aoIntensity > 0) data = applyAmbientOcclusion(data, occlusionField(height.data as Float32Array, width, rows, finish, f(dpr), cache));
  if (finish.antialias) data = applyAntialias(data, width, rows);
  const out = new HostBuffer(color.spec);
  (out.data as Uint8Array).set(data);
  return out;
}

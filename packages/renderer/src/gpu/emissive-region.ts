import { MATERIAL_OFFSET_EMISSIVE, MATERIAL_STRIDE, SURFACE_OFFSET_MATERIAL_INDEX, SURFACE_STRIDE, sceneSectionLayout } from "./layout";
import type { EncodedHeader } from "./layout";
import { surfaceTexelFootprint } from "./tiles";
import type { TileRect } from "./tiles";

/**
 * Conservative texel regions of the emissive kernels.
 *
 * Every emissive kernel (the illumination light term, the bloom horizontal
 * pass and the bloom vertical gather) produces EXACTLY zero away from the
 * emitting texels: a texel emits only when its material id names a material
 * whose emission is non-zero, and each kernel only accumulates such texels
 * inside its finite support. The functions below bound those supports so
 * the kernels can skip the rest of the frame (writing the exact zero there)
 * without changing a single output bit.
 *
 * ## Emitter rect
 *
 * `emitterTexelRect` is the union of the conservative texel footprints
 * (`surfaceTexelFootprint`, the SAME footprint the #32 partial planner culls
 * height-stage candidates with) of every surface whose material record has a
 * non-zero (or NaN) emission channel. The height pass assigns a texel's
 * material id only from a surface whose ABI bounds contain the texel center,
 * so every texel whose material id carries emission lies inside this rect —
 * for masks, svg paths and text (all bounded mask surfaces), on partial
 * frames (the retained field outside the band equals the full-frame field)
 * and at every DPR. It is computed from the EXACT encoded bytes the frame
 * uploaded (including in-place material patches), so it always describes
 * the material table the GPU reads.
 */

/** Exclusive-end texel rect `[x0, x1) x [y0, y1)` packed for the shaders. */
export type PackedRect = readonly [number, number, number, number];

/** f32 product exactly as the shaders form `radius * dpr`. */
function f32Product(a: number, b: number): number {
  return Math.fround(Math.fround(a) * Math.fround(b));
}

/** True when a material record's emission can make a texel emit. */
function emits(view: DataView, offset: number): boolean {
  for (let c = 0; c < 3; c++) {
    // `!(v === 0)` also keeps NaN (conservative).
    if (!(view.getFloat32(offset + MATERIAL_OFFSET_EMISSIVE + c * 4, true) === 0)) return true;
  }
  return false;
}

/**
 * Conservative texel rect of every emitting texel of an encoded scene, or
 * `null` when no surface can emit (see the module docs).
 */
export function emitterTexelRect(bytes: Uint8Array, header: EncodedHeader): TileRect | null {
  const layout = sceneSectionLayout(header);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const emitting: boolean[] = [];
  for (let m = 0; m < header.materialCount; m++) emitting.push(emits(view, layout.materialsOffset + m * MATERIAL_STRIDE));
  if (!emitting.includes(true)) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < header.surfaceCount; i++) {
    const offset = layout.surfacesOffset + i * SURFACE_STRIDE;
    const material = view.getUint32(offset + SURFACE_OFFSET_MATERIAL_INDEX, true);
    // an out-of-range index composes to NO_OWNER (never emits)
    if (material >= header.materialCount || !emitting[material]) continue;
    const footprint = surfaceTexelFootprint(bytes.subarray(offset, offset + SURFACE_STRIDE), header.dpr, header.renderWidth, header.renderHeight);
    if (footprint === null) continue;
    x0 = Math.min(x0, footprint.x);
    y0 = Math.min(y0, footprint.y);
    x1 = Math.max(x1, footprint.x + footprint.width);
    y1 = Math.max(y1, footprint.y + footprint.height);
  }
  return x1 > x0 && y1 > y0 ? { x: x0, y: y0, width: x1 - x0, height: y1 - y0 } : null;
}

/** Grow a rect per axis and clip it to the extent (`null` stays `null`). */
export function expandRect(rect: TileRect | null, dx: number, dy: number, width: number, height: number): TileRect | null {
  if (rect === null) return null;
  const x0 = Math.max(0, rect.x - dx), y0 = Math.max(0, rect.y - dy);
  const x1 = Math.min(width, rect.x + rect.width + dx), y1 = Math.min(height, rect.y + rect.height + dy);
  return x1 > x0 && y1 > y0 ? { x: x0, y: y0, width: x1 - x0, height: y1 - y0 } : null;
}

/** Bounding box of two rects (either may be `null` = empty). */
export function unionRect(a: TileRect | null, b: TileRect | null): TileRect | null {
  if (a === null) return b;
  if (b === null) return a;
  const x0 = Math.min(a.x, b.x), y0 = Math.min(a.y, b.y);
  return { x: x0, y: y0, width: Math.max(a.x + a.width, b.x + b.width) - x0, height: Math.max(a.y + a.height, b.y + b.height) - y0 };
}

export function rectEquals(a: TileRect | null, b: TileRect | null): boolean {
  if (a === null || b === null) return a === b;
  return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;
}

export function packRect(rect: TileRect | null): PackedRect {
  return rect === null ? [0, 0, 0, 0] : [rect.x, rect.y, rect.x + rect.width, rect.y + rect.height];
}

export function rectKey(rect: TileRect | null | undefined): string {
  return rect === undefined ? "full" : rect === null ? "none" : `${rect.x},${rect.y},${rect.width}x${rect.height}`;
}

/**
 * Texel margin of the illumination light term around the emitter rect.
 *
 * The kernel (emissive-effects-wgsl.ts) accumulates a sample texel `s` for
 * the texel `xy` only when `r2 = |uv|^2 <= 1` with `uv = (s - xy) / Rd` and
 * `Rd = f32(lightRadius * dpr)`. The sample grid alone bounds
 * `|s - xy| <= Rd + gridStep + 1` per axis (`s = floor((floor(xy / gridStep)
 * + k) * gridStep + 0.5)`, `|k| <= q`, `gridStep = Rd / q`), but the radius
 * test is tighter: a per-axis offset `d = |s.x - xy.x|` (an integer) survives
 * only if `f32(d / Rd) <= 1`, and a few-ULP division can round `d / Rd` down
 * to 1 only when `d <= Rd * (1 + 2^-20)`, i.e. `d <= ceil(Rd)` for any
 * radius below 2^20 texels. So a texel farther than `ceil(Rd)` from every
 * emitter receives exactly zero light; one extra texel of slack is added.
 */
export function lightTermMargin(lightRadius: number, dpr: number): number {
  return Math.ceil(f32Product(lightRadius, dpr)) + 1;
}

/**
 * Tap count of the bloom Gaussian (`i32(ceil(f32(bloomRadius * dpr)))` in
 * both the horizontal and the vertical kernel) plus one texel of slack.
 */
export function bloomTapMargin(bloomRadius: number, dpr: number): number {
  return Math.ceil(f32Product(bloomRadius, dpr)) + 1;
}

/**
 * Region the light-term kernel computes: the emitter rect grown by
 * `lightTermMargin`. `null` when the term is identically zero (no emitter, or
 * the illumination gate `lightIntensity > 0 && lightRadius > 0` is closed).
 */
export function lightTermRect(emitter: TileRect | null, lightRadius: number, lightIntensity: number, dpr: number, width: number, height: number): TileRect | null {
  if (!(Math.fround(lightIntensity) > 0 && Math.fround(lightRadius) > 0)) return null;
  const margin = lightTermMargin(lightRadius, dpr);
  return expandRect(emitter, margin, margin, width, height);
}

/**
 * Region the bloom horizontal kernel computes: the emitter ROWS, the emitter
 * columns grown by the tap count (the horizontal gather reads its own row
 * only).
 */
export function bloomHorizontalRect(emitter: TileRect | null, bloomRadius: number, dpr: number, width: number, height: number): TileRect | null {
  return expandRect(emitter, bloomTapMargin(bloomRadius, dpr), 0, width, height);
}

/**
 * Region where the bloom vertical gather can read a non-zero horizontal
 * value: the horizontal rect grown by the tap count along y (the vertical
 * gather reads its own column only). Outside it the gather sum is exactly 0.
 */
export function bloomVerticalRect(horizontal: TileRect | null, bloomRadius: number, dpr: number, width: number, height: number): TileRect | null {
  return expandRect(horizontal, 0, bloomTapMargin(bloomRadius, dpr), width, height);
}

/**
 * Bookkeeping of a RETAINED output buffer whose texels outside a known rect
 * are exactly zero. A restricted kernel run must dispatch over the union of
 * the previously non-zero rect and the new compute rect so the remnants of
 * the previous run are cleared to zero.
 */
export class ZeroOutsideRegion {
  /** the buffer's texels of `width x height` are zero outside `rect`; null = unknown */
  private state: { width: number; height: number; rect: TileRect | null } | null = null;

  /** Region to dispatch for a run computing `compute` (`null` = nothing to do). */
  dispatchRegion(width: number, height: number, compute: TileRect | null): TileRect | null {
    const state = this.state;
    if (state === null || state.width !== width || state.height !== height) return { x: 0, y: 0, width, height };
    return unionRect(state.rect, compute);
  }

  /** The run computing `compute` over its dispatch region was encoded. */
  commit(width: number, height: number, compute: TileRect | null): void {
    this.state = { width, height, rect: compute };
  }

  /** A freshly allocated (zero-filled) buffer. */
  zeroFilled(width: number, height: number): void {
    this.state = { width, height, rect: null };
  }

  /** Contents unknown (a failed frame may have dropped encoded work). */
  invalidate(): void {
    this.state = null;
  }
}

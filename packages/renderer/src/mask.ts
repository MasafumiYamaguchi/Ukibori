import { clamp } from "./math";
import type { MaskSource } from "./scene";

/**
 * #19 mask geometry: alpha mask -> signed distance field.
 *
 * The silhouette is the 0.5 iso-contour of the mask's coverage, recovered as
 * a polyline by marching squares over the pixel centers, and the field is the
 * distance in MASK PIXEL units from each center to that polyline:
 *
 * - the grid is padded with one ring of virtual transparent pixels so ink
 *   touching the raster edge has a proper outer boundary; the padded grid is
 *   kept in the result and the continuous sampler interpolates within it
 * - between two neighboring centers on opposite sides of 0.5, the contour
 *   crosses where linear interpolation of their coverage reaches 0.5. An
 *   anti-aliased raster therefore places the outline at sub-pixel positions
 *   instead of on pixel boundaries; a binary raster crosses at the midpoint
 * - each 2x2 block of centers joins its crossings with straight segments.
 *   The two-diagonal case is resolved by the mean coverage of the four
 *   centers (>= 0.5 keeps the ink connected)
 * - a block whose four centers are all fully covered or fully empty carries
 *   no sub-pixel information, so a corner there stays square: its crossings
 *   are joined through the block center instead of diagonally. A binary
 *   raster therefore keeps its exact pixel-staircase outline
 * - a center is inside when its own coverage is >= 0.5 (>= 128 for Uint8)
 *
 * Arithmetic that decides the geometry is rounded to f32 so the GPU scan
 * (gpu/height-pass-wgsl.ts) builds the same segments.
 *
 * Sign convention matches the rounded-rect SDF: negative inside, positive
 * outside.
 *
 * A single mask object's SDF is computed once (WeakMap cache) and shared by
 * every geometry evaluation. MaskSource inputs are treated as IMMUTABLE:
 * do not mutate `alpha` after the mask is used, or the cached SDF will be
 * stale. Rasterization (canvas text, icons, etc.) stays outside the
 * renderer: this module only consumes `MaskSource`.
 */

export interface MaskSdf {
  width: number;
  height: number;
  /** virtual transparent margin (the grid is `width + 2*pad` wide) */
  pad: number;
  /** signed distance per PADDED-grid pixel, row-major, in mask-pixel units */
  sdf: Float32Array;
}

/** Virtual transparent margin around the mask for the outside boundary. */
const PAD = 1;

const maskSdfCache = new WeakMap<MaskSource, MaskSdf>();

/**
 * Signed distance field for a mask (cached per mask object). For masks with
 * no ink the field is far-positive everywhere (no coverage); fully-inked
 * masks get distances to the virtual padding (bounded, negative).
 */
export function getMaskSdf(mask: MaskSource): MaskSdf {
  let sdf = maskSdfCache.get(mask);
  if (sdf === undefined) {
    sdf = computeMaskSdf(mask);
    maskSdfCache.set(mask, sdf);
  }
  return sdf;
}

const f32 = Math.fround;
/** Half the diagonal of a unit block: how far a segment can be from its block center. */
const BLOCK_REACH = Math.SQRT1_2;

/** Most segments one block can hold: two joins, each bent through the center. */
export const BLOCK_SEGMENT_CAPACITY = 4;

/** Where coverage crosses 0.5 between two centers with coverage `a` then `b`, in [0, 1]. */
export function contourCrossing(a: number, b: number): number {
  return f32(f32(0.5 - a) / f32(b - a));
}

/**
 * Contour segments of the block whose top-left center is (c, r), written to
 * `out` from `at` as x0, y0, x1, y1 in padded center coordinates (room for
 * BLOCK_SEGMENT_CAPACITY segments). Returns the count.
 */
export function blockSegments(a00: number, a10: number, a01: number, a11: number, c: number, r: number, out: Float32Array, at: number): number {
  const code = (a00 >= 0.5 ? 1 : 0) | (a10 >= 0.5 ? 2 : 0) | (a11 >= 0.5 ? 4 : 0) | (a01 >= 0.5 ? 8 : 0);
  if (code === 0 || code === 15) return 0;
  // Crossings on the block's four sides, evaluated only where one exists.
  const top = (i: number) => { out[i] = f32(c + contourCrossing(a00, a10)); out[i + 1] = r; };
  const bottom = (i: number) => { out[i] = f32(c + contourCrossing(a01, a11)); out[i + 1] = r + 1; };
  const left = (i: number) => { out[i] = c; out[i + 1] = f32(r + contourCrossing(a00, a01)); };
  const right = (i: number) => { out[i] = c + 1; out[i + 1] = f32(r + contourCrossing(a10, a11)); };
  const connected = f32(f32(f32(a00 + a10) + f32(a01 + a11)) * 0.25) >= 0.5;
  const hard = (a00 === 0 || a00 === 1) && (a10 === 0 || a10 === 1) && (a01 === 0 || a01 === 1) && (a11 === 0 || a11 === 1);
  // Join two crossings: straight, or through the block center when the block is hard.
  let n = 0;
  const join = (from: (i: number) => void, to: (i: number) => void) => {
    const i = at + n * 4;
    from(i);
    if (hard) {
      out[i + 2] = c + 0.5; out[i + 3] = r + 0.5;
      out[i + 4] = c + 0.5; out[i + 5] = r + 0.5;
      to(i + 6);
      n += 2;
    } else {
      to(i + 2);
      n += 1;
    }
  };
  switch (code) {
    case 1: case 14: join(left, top); break;
    case 2: case 13: join(top, right); break;
    case 4: case 11: join(right, bottom); break;
    case 8: case 7: join(bottom, left); break;
    case 3: case 12: left(at); right(at + 2); n = 1; break;
    case 6: case 9: top(at); bottom(at + 2); n = 1; break;
    default:
      // Two inked diagonal centers. Connected ink cuts off the two empty
      // corners; otherwise each inked corner is cut off on its own.
      if ((code === 5) !== connected) { join(left, top); join(right, bottom); }
      else { join(top, right); join(bottom, left); }
  }
  return n;
}

/** Squared distance from (px, py) to segment a-b, in f32 steps (GPU twin: segmentDistance2). */
export function segmentDistanceSquared(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const pax = f32(px - ax), pay = f32(py - ay), abx = f32(bx - ax), aby = f32(by - ay);
  const dd = f32(f32(abx * abx) + f32(aby * aby));
  const t = dd > 0 ? Math.min(1, Math.max(0, f32(f32(f32(pax * abx) + f32(pay * aby)) / dd))) : 0;
  const ex = f32(pax - f32(abx * t)), ey = f32(pay - f32(aby * t));
  return f32(f32(ex * ex) + f32(ey * ey));
}

export function computeMaskSdf(mask: MaskSource): MaskSdf {
  const { width, height } = mask;
  const pw = width + 2 * PAD;
  const ph = height + 2 * PAD;
  const coverage = new Float32Array(pw * ph);
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const a = mask.alpha[r * width + c];
      coverage[(r + PAD) * pw + c + PAD] = mask.alpha instanceof Uint8Array ? a / 255 : a;
    }
  }

  // Contour segments, bucketed by block. Blocks span adjacent centers, so
  // there are (pw - 1) x (ph - 1) of them.
  const bw = pw - 1;
  const bh = ph - 1;
  const stride = BLOCK_SEGMENT_CAPACITY * 4;
  const segments = new Float32Array(bw * bh * stride);
  const counts = new Uint8Array(bw * bh);
  // Block centers sit between pixel centers, so the seed transform runs on a
  // 2x grid: centers at odd cells, block centers at even cells.
  const w2 = 2 * pw;
  const h2 = 2 * ph;
  const maxDim2 = Math.max(w2, h2);
  const far = 4 * maxDim2 * maxDim2 + 1;
  const seeds = new Float64Array(w2 * h2).fill(far);
  let any = false;
  for (let r = 0; r < bh; r++) {
    for (let c = 0; c < bw; c++) {
      const i = r * pw + c;
      const n = blockSegments(coverage[i], coverage[i + 1], coverage[i + pw], coverage[i + pw + 1], c, r, segments, (r * bw + c) * stride);
      counts[r * bw + c] = n;
      if (n > 0) {
        seeds[(2 * r + 2) * w2 + 2 * c + 2] = 0;
        any = true;
      }
    }
  }

  const sdf = new Float32Array(pw * ph);
  if (!any) {
    // No contour: nothing is inside, every center is far from coverage.
    sdf.fill(Math.sqrt(far) / 2);
    return { width, height, pad: PAD, sdf };
  }
  const nearestBlock2 = edt2dSquared(seeds, w2, h2);

  for (let r = 0; r < ph; r++) {
    for (let c = 0; c < pw; c++) {
      // Distance to the nearest block that holds a segment bounds the search:
      // the nearest segment is within BLOCK_REACH of that block's center, so
      // only blocks whose centers lie in [nearest, nearest + 2 * BLOCK_REACH]
      // can hold it.
      const nearest = Math.sqrt(nearestBlock2[(2 * r + 1) * w2 + 2 * c + 1]) / 2;
      const outer = nearest + 2 * BLOCK_REACH + 1e-6;
      const inner = Math.max(0, nearest - 1e-6);
      let best = Infinity;
      const rowFrom = Math.max(0, Math.ceil(r - 0.5 - outer));
      const rowTo = Math.min(bh - 1, Math.floor(r - 0.5 + outer));
      for (let br = rowFrom; br <= rowTo; br++) {
        const dy = br + 0.5 - r;
        const reach2 = outer * outer - dy * dy;
        if (reach2 < 0) continue;
        const xMax = Math.sqrt(reach2);
        const hole2 = inner * inner - dy * dy;
        const xMin = hole2 > 0 ? Math.sqrt(hole2) : 0;
        for (let side = 0; side < 2; side++) {
          const from = side === 0 ? Math.ceil(c - 0.5 - xMax) : Math.ceil(c - 0.5 + xMin);
          const to = side === 0 ? Math.floor(c - 0.5 - xMin) : Math.floor(c - 0.5 + xMax);
          for (let bc = Math.max(0, from); bc <= Math.min(bw - 1, to); bc++) {
            const block = br * bw + bc;
            for (let k = 0, base = block * stride; k < counts[block]; k++, base += 4) {
              const d2 = segmentDistanceSquared(c, r, segments[base], segments[base + 1], segments[base + 2], segments[base + 3]);
              if (d2 < best) best = d2;
            }
          }
        }
      }
      const d = f32(Math.sqrt(best));
      sdf[r * pw + c] = coverage[r * pw + c] >= 0.5 ? -d : d;
    }
  }
  return { width, height, pad: PAD, sdf };
}

/**
 * Bilinear sample of the SDF at CONTINUOUS mask-pixel coordinates. The
 * virtual transparent padding is part of the sampled domain, so the raster
 * edge (mask-px 0 / width) interpolates to `d = 0` exactly. Clamped to the
 * padded grid.
 */
export function sampleMaskSdfAt(sdf: MaskSdf, px: number, py: number): number {
  const pw = sdf.width + 2 * sdf.pad;
  const ph = sdf.height + 2 * sdf.pad;
  const fx = clamp(px + sdf.pad - 0.5, 0, pw - 1);
  const fy = clamp(py + sdf.pad - 0.5, 0, ph - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, pw - 1);
  const y1 = Math.min(y0 + 1, ph - 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const v00 = sdf.sdf[y0 * pw + x0];
  const v10 = sdf.sdf[y0 * pw + x1];
  const v01 = sdf.sdf[y1 * pw + x0];
  const v11 = sdf.sdf[y1 * pw + x1];
  const top = v00 + (v10 - v00) * tx;
  const bottom = v01 + (v11 - v01) * tx;
  return top + (bottom - top) * ty;
}

/** Build a binary mask from ASCII art: '#' = ink, any other char = empty. */
export function maskFromAscii(rows: string[]): MaskSource {
  const height = rows.length;
  const width = rows.reduce((max, row) => Math.max(max, row.length), 0);
  const alpha = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = rows[y];
    for (let x = 0; x < width; x++) {
      alpha[y * width + x] = row[x] === "#" ? 1 : 0;
    }
  }
  return { width, height, alpha };
}

/**
 * Exact 2D Euclidean squared-distance transform (Felzenszwalb-Huttenlocher):
 * 1D sweeps along rows, then along columns. `f` holds per-pixel seed values
 * (0 = seed, `far` otherwise) and the result is the squared distance to the
 * nearest seed per pixel.
 */
function edt2dSquared(f: Float64Array, width: number, height: number): Float64Array {
  const out = new Float64Array(width * height);
  const maxDim = Math.max(width, height);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);
  const line = new Float64Array(maxDim);
  const costs = new Float64Array(maxDim);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      line[x] = f[y * width + x];
    }
    edt1d(line, width, v, z, costs);
    for (let x = 0; x < width; x++) {
      out[y * width + x] = line[x];
    }
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      line[y] = out[y * width + x];
    }
    edt1d(line, height, v, z, costs);
    for (let y = 0; y < height; y++) {
      out[y * width + x] = line[y];
    }
  }
  return out;
}

/** Felzenszwalb-Huttenlocher 1D distance transform (lower envelope of parabolas). */
function edt1d(f: Float64Array, n: number, v: Int32Array, z: Float64Array, costs: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = 0;
    while (true) {
      const qv = v[k];
      s = ((f[q] + q * q) - (f[qv] + qv * qv)) / (2 * q - 2 * qv);
      if (s > z[k]) {
        break;
      }
      k--;
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  // Evaluation writes f in place. Preserve each envelope parabola's ORIGINAL
  // cost: a prior output can overwrite f[v[k]] before that parabola is used.
  // This matters in the second 2D pass, where seed costs are not just 0/far.
  for (let i = 0; i <= k; i++) costs[i] = f[v[i]];
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) {
      k++;
    }
    const qv = v[k];
    f[q] = (q - qv) * (q - qv) + costs[k];
  }
}

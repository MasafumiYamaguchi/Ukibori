import { WGSL_SCENE_BASE } from "./wgsl";
import { SHADOW_SLOPE_ONE, SHADOW_SLOPE_SHIFT, SHADOW_SWEEP_ELEVATIONS } from "../shadow-sampling";

/**
 * Phase 3-1 shadow pass WGSL — cast-shadow visibility by height-field SWEEPS.
 *
 * The CPU reference and the meaning are in `shadow.ts`; the sample set and the
 * sweep geometry (lines, walk order, window, f32 slopes, fixed-point line
 * slope) are planned on the host by `planShadowSweeps` (`shadow-sampling.ts`)
 * and packed into the uniform, so both backends walk identical lines. Parity
 * is tolerance based (docs/reports/PARITY_POLICY.md).
 *
 * ## Entry points (one compute pass)
 *
 * 0. `SHADOW_PACK_WGSL` (only when the height fields changed since the last
 *    build) — the (caster, receiver) height pairs in BOTH layouts: row-major
 *    for y-major sweeps and column-major for x-major sweeps, so the lines of
 *    one SIMD group (adjacent minor texels) always read consecutive
 *    addresses, and one vec2 read gives both the caster and the receiver.
 *
 * 1. `SHADOW_SWEEP_WGSL` — one invocation per (sweep, line). The lines of
 *    a workgroup walk in lockstep (coalesced reads) from the light side, one
 *    major texel per step with incremental integer line state. Per step a walk
 *    resolves the receiver texel the line crosses (nearest line along the
 *    minor axis): with the per-elevation margins `m_e = max(Hc_j' +
 *    slopeStep_e * j') - (h + bias + slopeStep_e * j)` over the upstream
 *    steps (occluded where `m_e > 0`, strict), the occluded fraction of the
 *    strip's elevation range is the zero crossing of the margins
 *    interpolated across the elevation samples (`quantizedCoverage`; exactly
 *    0 or 1 on the hard path), quantized to 8 bits. The values of
 *    `STEPS_PER_WORD` steps are packed per u32 in registers and stored to
 *    the sweep's plane in LINE layout: word `planeOffset + (j /
 *    STEPS_PER_WORD) * lineCount + (l - lineMin)`. Every word is written by
 *    exactly one invocation (adjacent lines write adjacent words), so there
 *    are no atomics and nothing to clear: each frame overwrites every word a
 *    texel maps to. Then the line's occluder sample (caster at the major
 *    texel center, linear along the minor axis) joins the running maxima.
 *
 *    The windowed walk (`maxDistance` shorter than the walk) uses the exact
 *    van Herk / Gil-Werman split with blocks of `window` steps: the forward
 *    walk resets the maxima at every block start (covering the part of each
 *    receiver's window inside the block of its previous step), and a
 *    backward walk per block keeps suffix maxima, which cover the rest of
 *    the window of the receiver `window` steps downstream: that invocation
 *    replaces the forward coverage with the larger of the two (the window
 *    maximum is the larger part).
 *
 * 2. `SHADOW_FINALIZE_WGSL` — one invocation per texel: for every sweep it
 *    maps the texel to (line, step) with the same integer line geometry,
 *    reads the coverage q, and writes `(litSamples + sum(elevations * (1 -
 *    q / 255))) / totalSamples` as the f32 visibility (1.0 for a
 *    non-receiving owner or a frame without casters).
 *
 * ## Uniform (`ShadowPassParams`, 1088 bytes)
 *
 * | offset | field | meaning |
 * |---|---|---|
 * | 0 | dpr (f32) | render DPR (informational) |
 * | 4 | bias (f32) | self-shadow bias (scene units) |
 * | 8 | width (u32) | render width |
 * | 12 | height (u32) | render height |
 * | 16 | sweepCount (u32) | active sweeps (<= 16) |
 * | 20 | totalLines (u32) | lines over all sweeps (sweep dispatch size) |
 * | 24 | windowed (u32) | 1 when any sweep has a finite window |
 * | 28 | hasCasters (u32) | 0 = no casting surface: all lit |
 * | 32 | litSamples (u32) | samples of skipped vertical sweeps (always lit) |
 * | 36 | totalSamples (u32) | visibility denominator |
 * | 40 | elevations (u32) | elevations per sweep (1 hard) |
 * | 44 | surfaceCount (u32) | header surface count |
 * | 48..63 | padding | |
 * | 64 + 64 s | sweeps[s] | slopeFixed i32, xMajor u32, up u32, window u32, lineMin i32, lineCount u32, lineOffset u32, planeOffset u32, slopeSteps vec4 x 2 |
 *
 * ## Bindings
 *
 * Sweep: 0 uniform, 1 fields (vec2 f32, read), 2 planes (u32, read_write).
 * Finalize: 0 uniform, 1 planes (u32, read), 2 objectId (u32, read),
 * 3 surfaces (read), 4 outVisibility (f32, read_write). Pack: 0 uniform,
 * 1 inHeight, 2 inCasterHeight (f32, read), 3 fields (vec2 f32,
 * read_write).
 */

/** Sweep entry workgroup size (one invocation per line). */
export const SHADOW_WORKGROUP_SIZE = 64;

/** Finalize entry workgroup size (one invocation per texel, grid stride). */
export const SHADOW_FINALIZE_WORKGROUP_SIZE = 64;

/** Side of the square texel tile of the pack entry (16 x 16 invocations). */
export const SHADOW_TILE = 16;

/** Maximum sweeps per frame (the sanitized sample count's upper bound). */
export const SHADOW_MAX_SWEEPS = 16;

/** Elevation slots per sweep record (two vec4). */
export const SHADOW_MAX_ELEVATIONS = 8;

/** Byte stride of one sweep record. */
export const SHADOW_SWEEP_RECORD_BYTES = 64;

/** ShadowPassParams uniform byte length. */
export const SHADOW_PARAMS_BYTE_LENGTH = 64 + SHADOW_MAX_SWEEPS * SHADOW_SWEEP_RECORD_BYTES;

/** Logical output bytes per render texel: one tightly packed f32 scalar. */
export const SHADOW_OUTPUT_BYTES_PER_TEXEL = 4;

/** Bits stored per walk step: the occluded fraction of the strip's elevations, quantized to 0..255. */
export const SHADOW_STEP_BITS = 8;

/** Walk steps packed into one u32 plane word. */
export const SHADOW_STEPS_PER_WORD = 32 / SHADOW_STEP_BITS;

/** u32 words of one sweep's coverage plane (`ceil(majorExtent / STEPS_PER_WORD) * lineCount`). */
export function shadowPlaneWords(majorExtent: number, lineCount: number): number {
  return Math.ceil(majorExtent / SHADOW_STEPS_PER_WORD) * lineCount;
}

/**
 * Deprecated (phase 3-1): the sweep has no march step count. Kept as an
 * exported constant for source compatibility.
 */
export const MAX_SHADOW_STEP_COUNT = 1 << 24;

/** Elevation vectors per sweep (the running maxima live in one vec4 register). */
const ELEVATION_VECTORS = SHADOW_SWEEP_ELEVATIONS / 4;
if (ELEVATION_VECTORS !== 1) {
  throw new Error(`the shadow kernels assume SHADOW_SWEEP_ELEVATIONS = 4, got ${SHADOW_SWEEP_ELEVATIONS}`);
}
const vecs = (fn: (k: number) => string): string =>
  Array.from({ length: ELEVATION_VECTORS }, (_, k) => fn(k)).join("\n");

const PARAMS_WGSL = /* wgsl */ `
struct SweepParams {
  slopeFixed: i32,
  xMajor: u32,
  up: u32,
  window: u32,
  lineMin: i32,
  lineCount: u32,
  lineOffset: u32,
  planeOffset: u32,
  slopeSteps: array<vec4<f32>, 2>,
}

struct ShadowPassParams {
  dpr: f32,
  bias: f32,
  width: u32,
  height: u32,
  sweepCount: u32,
  totalLines: u32,
  windowed: u32,
  hasCasters: u32,
  litSamples: u32,
  totalSamples: u32,
  elevations: u32,
  surfaceCount: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
  sweeps: array<SweepParams, ${SHADOW_MAX_SWEEPS}>,
}

const SLOPE_SHIFT: u32 = ${SHADOW_SLOPE_SHIFT}u;
const SLOPE_HALF: i32 = ${SHADOW_SLOPE_ONE / 2};
const SLOPE_MASK: i32 = ${SHADOW_SLOPE_ONE - 1};
const SLOPE_ONE_F: f32 = ${SHADOW_SLOPE_ONE}.0;
const STEP_BITS: u32 = ${SHADOW_STEP_BITS}u;
const STEPS_PER_WORD: u32 = ${SHADOW_STEPS_PER_WORD}u;

// Exact integer line geometry (mirrors sweepLineOffset / sweepLineFraction):
// x = receiver minor offset of line 0 at major texel a, y = the numerator of
// the sample fraction (fraction = y / SLOPE_ONE, exact in f32).
fn lineGeometry(slopeFixed: i32, a: u32) -> vec2<i32> {
  let num = slopeFixed * i32(a) + SLOPE_HALF;
  return vec2<i32>(num >> SLOPE_SHIFT, num & SLOPE_MASK);
}
`;

const STEP_STATE = (resolve: boolean): string => `
  // Incremental walk state from step jStart: major texel a, the line
  // numerator, the row base of a in the layout${resolve ? ", the bit-plane word" : ""}.
  let da = select(1, -1, L.up);
  var a = i32(select(jStart, L.majorExtent - 1u - jStart, L.up));
  var num = L.slopeFixed * a + SLOPE_HALF;
  let dnum = L.slopeFixed * da;
  var row = i32(L.base) + a * i32(L.minorExtent);
  let drow = da * i32(L.minorExtent);
  let minorLast = i32(L.minorExtent) - 1;
  let minorLastF = f32(minorLast);
  var jf = f32(jStart);
`;

/** One forward step: receiver resolve (optional), window reset, sample. */
const STEP_BODY = (resolve: boolean, windowed: boolean): string => `
    let r = L.l + (num >> SLOPE_SHIFT);
    let fy = (f32(r) - 0.5) + f32(num & SLOPE_MASK) / SLOPE_ONE_F;
    let fyc = clamp(fy, 0.0, minorLastF);
    let y0f = floor(fyc);
    let y0 = i32(y0f);
    let y1 = min(y0 + 1, minorLast);
    let v0 = fields[u32(row + y0)];
    let v1 = fields[u32(row + y1)];
${resolve ? `    if (r >= 0 && r <= minorLast) {
      // the receiver texel is y0 or y1 (the line is within half a texel)
      let threshold = select(v1.y, v0.y, y0 == r) + params.bias;
      word = word | (quantizedCoverage(run0 - (vec4<f32>(threshold) + kd0 * jf)) << shift);
    }
    if (shift == 32u - STEP_BITS || j == jEnd) {
      planes[L.planeOffset + (j / STEPS_PER_WORD) * L.lineCount + L.n] = word;
      word = 0u;
    }
    shift = (shift + STEP_BITS) & 31u;` : ""}
${windowed ? `    if (untilReset == 0u) {
${vecs((k) => `      run${k} = vec4<f32>(NEG);`)}
      untilReset = L.w;
    }
    untilReset -= 1u;` : ""}
    if (fy >= 0.0 && fy <= minorLastF) {
      let s = v0.x + (v1.x - v0.x) * (fyc - y0f);
${vecs((k) => `      run${k} = max(run${k}, vec4<f32>(s) + kd${k} * jf);`)}
    }
    a += da;
    num += dnum;
    row += drow;
    jf += 1.0;
`;

export const SHADOW_SWEEP_WGSL = /* wgsl */ `
${PARAMS_WGSL}
const NEG: f32 = -3.0e38;

@group(0) @binding(0) var<uniform> params: ShadowPassParams;
// (caster, receiver) height pairs in both layouts: [0, N) row-major
// (y-major sweeps: adjacent lines = adjacent columns), [N, 2N) column-major
// (x-major sweeps: adjacent lines = adjacent rows); N = width * height.
@group(0) @binding(1) var<storage, read> fields: array<vec2<f32>>;
// Per-sweep coverage planes in line layout (8 bits per step).
@group(0) @binding(2) var<storage, read_write> planes: array<u32>;

// Occluded fraction of the strip's elevation range from the per-elevation
// margins m = runningMax - threshold (occluded where > 0; decreasing with the
// elevation index because the slopes increase): the zero crossing of the
// piecewise-linear interpolation through (p_e = (e + 0.5) / 4, m_e),
// extended linearly past both end samples and clamped to [0, 1], quantized
// to 0..255 (mirrors sweepCoverage in shadow.ts). One elevation (the hard
// path): exactly 0 or 255 from the strict comparison.
fn quantizedCoverage(m: vec4<f32>) -> u32 {
  // Fast paths without a division (the common fully lit / fully occluded
  // receivers): the crossing of the extended first segment is <= 0 exactly
  // when 3 m0 <= m1 (for m0 <= 0), and the extended last segment's is >= 1
  // exactly when 3 m3 >= m2 (for m3 > 0).
  if (params.elevations != 1u) {
    if (3.0 * m.x <= m.y && !(m.x > 0.0)) {
      return 0u;
    }
    if (m.w > 0.0 && 3.0 * m.w >= m.z) {
      return 255u;
    }
  }
  var p = 0.0;
  if (params.elevations == 1u) {
    p = select(0.0, 1.0, m.x > 0.0);
  } else if (m.w > 0.0) {
    let d = m.z - m.w;
    p = select(1.0, 0.875 + 0.25 * m.w / d, d > 0.0);
  } else if (!(m.x > 0.0)) {
    let d = m.x - m.y;
    p = select(0.0, 0.125 + 0.25 * m.x / d, d > 0.0);
  } else if (!(m.y > 0.0)) {
    p = 0.125 + 0.25 * m.x / (m.x - m.y);
  } else if (!(m.z > 0.0)) {
    p = 0.375 + 0.25 * m.y / (m.y - m.z);
  } else {
    p = 0.625 + 0.25 * m.z / (m.z - m.w);
  }
  return u32(floor(clamp(p, 0.0, 1.0) * 255.0 + 0.5));
}

struct Line {
  valid: bool,
  si: u32,
  xMajor: bool,
  up: bool,
  slopeFixed: i32,
  lineCount: u32,
  planeOffset: u32,
  w: u32,
  n: u32,
  l: i32,
  majorExtent: u32,
  minorExtent: u32,
  base: u32,
  j0: u32,
  j1: u32,
}

// Line g (over all sweeps): its sweep, geometry and the conservative walk
// range [j0, j1] (the major texels where the line is within two texels of
// the minor extent: every receiver and sample of the line).
fn lineSetup(g: u32) -> Line {
  var L: Line;
  L.valid = false;
  if (g >= params.totalLines) {
    return L;
  }
  var si = 0u;
  for (var k = 1u; k < params.sweepCount; k += 1u) {
    if (g >= params.sweeps[k].lineOffset) {
      si = k;
    }
  }
  L.si = si;
  L.xMajor = params.sweeps[si].xMajor != 0u;
  L.up = params.sweeps[si].up != 0u;
  L.slopeFixed = params.sweeps[si].slopeFixed;
  L.lineCount = params.sweeps[si].lineCount;
  L.planeOffset = params.sweeps[si].planeOffset;
  L.w = params.sweeps[si].window;
  L.n = g - params.sweeps[si].lineOffset;
  L.l = params.sweeps[si].lineMin + i32(L.n);
  L.majorExtent = select(params.height, params.width, L.xMajor);
  L.minorExtent = select(params.width, params.height, L.xMajor);
  L.base = select(0u, params.width * params.height, L.xMajor);
  var aLo = 0.0;
  var aHi = f32(L.majorExtent - 1u);
  if (L.slopeFixed != 0) {
    let m = f32(L.slopeFixed) / SLOPE_ONE_F;
    let p = (-2.0 - f32(L.l)) / m;
    let q = (f32(L.minorExtent) + 1.0 - f32(L.l)) / m;
    aLo = max(aLo, floor(min(p, q)) - 1.0);
    aHi = min(aHi, ceil(max(p, q)) + 1.0);
  } else if (L.l < -1 || L.l > i32(L.minorExtent)) {
    return L;
  }
  if (aLo > aHi) {
    return L;
  }
  L.j0 = u32(aLo);
  L.j1 = u32(aHi);
  if (L.up) {
    L.j0 = L.majorExtent - 1u - u32(aHi);
    L.j1 = L.majorExtent - 1u - u32(aLo);
  }
  L.valid = true;
  return L;
}

// One invocation per line. The forward walk of a workgroup runs in LOCKSTEP
// over the union of its lines' walk ranges (lines of one sweep have
// monotone ranges, so the union comes from the first and last line of the
// workgroup within the sweep): at every iteration the lines of a SIMD group
// are at the same major texel, so their reads hit consecutive addresses.
// Steps outside a line's own range read clamped in-bounds texels, resolve
// nothing that is ever read, and add no sample (the line is outside the
// field there).
@compute @workgroup_size(${SHADOW_WORKGROUP_SIZE})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let L = lineSetup(gid.x);
  if (!L.valid) {
    return;
  }
  let sweepStart = params.sweeps[L.si].lineOffset;
  let sweepEnd = sweepStart + L.lineCount - 1u;
  let firstG = max(gid.x - lid.x, sweepStart);
  let lastG = min(gid.x - lid.x + ${SHADOW_WORKGROUP_SIZE - 1}u, min(sweepEnd, params.totalLines - 1u));
  var unionStart = L.j0;
  var unionEnd = L.j1;
  let F = lineSetup(firstG);
  if (F.valid) {
    unionStart = min(unionStart, F.j0);
    unionEnd = max(unionEnd, F.j1);
  }
  let G = lineSetup(lastG);
  if (G.valid) {
    unionStart = min(unionStart, G.j0);
    unionEnd = max(unionEnd, G.j1);
  }
  let minorLastW = i32(L.minorExtent) - 1;
${vecs((k) => `  let kd${k} = params.sweeps[L.si].slopeSteps[${k}];\n  var run${k} = vec4<f32>(NEG);`)}
  let jStart = unionStart;
  let jEnd = unionEnd;
${STEP_STATE(true)}
  var word = 0u;
  var shift = STEP_BITS * (jStart % STEPS_PER_WORD);
  var untilReset = 0u;
  if (L.w != 0u) {
    untilReset = (L.w - jStart % L.w) % L.w;
  }
  for (var j = jStart; j <= jEnd; j += 1u) {
${STEP_BODY(true, true)}
  }

  let w = L.w;
  if (w == 0u || L.j1 < w) {
    return;
  }
  // Backward walks: suffix maxima per block, resolving the receiver w steps
  // downstream (its forward coverage was written above by this invocation).
  let jLo = max(w, L.j0) - w;
  for (var b = jLo / w; b <= L.j1 / w; b += 1u) {
${vecs((k) => `    run${k} = vec4<f32>(NEG);`)}
    let blockStart = max(b * w, jLo);
    var j = min(b * w + w - 1u, L.j1);
    loop {
      let aj = i32(select(j, L.majorExtent - 1u - j, L.up));
      let numj = L.slopeFixed * aj + SLOPE_HALF;
      let rj = L.l + (numj >> SLOPE_SHIFT);
      let fy = (f32(rj) - 0.5) + f32(numj & SLOPE_MASK) / SLOPE_ONE_F;
      if (fy >= 0.0 && fy <= f32(minorLastW)) {
        let rowj = i32(L.base) + aj * i32(L.minorExtent);
        let y0f = floor(fy);
        let y0 = i32(y0f);
        let y1 = min(y0 + 1, minorLastW);
        let c0 = fields[u32(rowj + y0)].x;
        let c1 = fields[u32(rowj + y1)].x;
        let s = c0 + (c1 - c0) * (fy - y0f);
        let jfb = f32(j);
${vecs((k) => `        run${k} = max(run${k}, vec4<f32>(s) + kd${k} * jfb);`)}
      }
      let i = j + w;
      if (i >= L.j0 && i <= L.j1) {
        let ai = i32(select(i, L.majorExtent - 1u - i, L.up));
        let ri = L.l + ((L.slopeFixed * ai + SLOPE_HALF) >> SLOPE_SHIFT);
        if (ri >= 0 && ri <= minorLastW) {
          let threshold = fields[u32(i32(L.base) + ai * i32(L.minorExtent) + ri)].y + params.bias;
          let fi = f32(i);
          let q = quantizedCoverage(run0 - (vec4<f32>(threshold) + kd0 * fi));
          let at = L.planeOffset + (i / STEPS_PER_WORD) * L.lineCount + L.n;
          let shiftI = STEP_BITS * (i % STEPS_PER_WORD);
          let old = planes[at];
          let forward = (old >> shiftI) & 255u;
          // the window max is the max of both parts: the larger coverage
          planes[at] = (old & ~(255u << shiftI)) | (max(forward, q) << shiftI);
        }
      }
      if (j <= blockStart) {
        break;
      }
      j -= 1u;
    }
  }
}
`;

export const SHADOW_FINALIZE_WGSL = /* wgsl */ `
${WGSL_SCENE_BASE}
${PARAMS_WGSL}
const NO_OWNER: u32 = 0xffffffffu;
// ABI SurfaceRecord flags (offset 28): bit0 castsShadow, bit1 receivesShadow
const FLAG_RECEIVES_SHADOW: u32 = 0x2u;

@group(0) @binding(0) var<uniform> params: ShadowPassParams;
@group(0) @binding(1) var<storage, read> planes: array<u32>;
@group(0) @binding(2) var<storage, read> objectId: array<u32>;
@group(0) @binding(3) var<storage, read> surfaces: array<SurfaceRecord>;
@group(0) @binding(4) var<storage, read_write> outVisibility: array<f32>;

@compute @workgroup_size(${SHADOW_FINALIZE_WORKGROUP_SIZE})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) workgroups: vec3<u32>,
) {
  let texelCount = params.width * params.height;
  let stride = workgroups.x * ${SHADOW_FINALIZE_WORKGROUP_SIZE}u;
  for (var g = gid.x; g < texelCount; g += stride) {
    let x = g % params.width;
    let y = g / params.width;
    // Receiver rules: NO_OWNER (base plane) receives; a valid owner with the
    // receivesShadow bit clear keeps 1.0; an invalid owner receives.
    let owner = objectId[g];
    var receives = true;
    if (owner != NO_OWNER && owner < params.surfaceCount) {
      receives = (surfaces[owner].flags & FLAG_RECEIVES_SHADOW) != 0u;
    }
    var visibility = 1.0;
    if (receives && params.hasCasters != 0u) {
      var visible = params.litSamples * 255u;
      for (var k = 0u; k < params.sweepCount; k += 1u) {
        let sw = params.sweeps[k];
        let xMajor = sw.xMajor != 0u;
        let a = select(y, x, xMajor);
        let r = select(x, y, xMajor);
        let majorExtent = select(params.height, params.width, xMajor);
        let j = select(a, majorExtent - 1u - a, sw.up != 0u);
        let line = u32(i32(r) - lineGeometry(sw.slopeFixed, a).x - sw.lineMin);
        let q = (planes[sw.planeOffset + (j / STEPS_PER_WORD) * sw.lineCount + line]
          >> (STEP_BITS * (j % STEPS_PER_WORD))) & 255u;
        visible += params.elevations * (255u - q);
      }
      visibility = f32(visible) / f32(params.totalSamples * 255u);
    }
    outVisibility[g] = visibility;
  }
}
`;

/**
 * The (caster, receiver) height pairs of the sweep in both layouts (row-major
 * half and column-major half, TILE x TILE shared-memory transpose). Rebuilt
 * only when the height fields change.
 */
export const SHADOW_PACK_WGSL = /* wgsl */ `
${PARAMS_WGSL}
const TILE: u32 = ${SHADOW_TILE}u;

@group(0) @binding(0) var<uniform> params: ShadowPassParams;
@group(0) @binding(1) var<storage, read> inHeight: array<f32>;
@group(0) @binding(2) var<storage, read> inCasterHeight: array<f32>;
@group(0) @binding(3) var<storage, read_write> fields: array<vec2<f32>>;

var<workgroup> tile: array<array<vec2<f32>, TILE>, TILE>;

@compute @workgroup_size(TILE, TILE)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let x0 = wid.x * TILE;
  let y0 = wid.y * TILE;
  let x = x0 + lid.x;
  let y = y0 + lid.y;
  if (x < params.width && y < params.height) {
    let g = y * params.width + x;
    let v = vec2<f32>(inCasterHeight[g], inHeight[g]);
    fields[g] = v;
    tile[lid.y][lid.x] = v;
  }
  workgroupBarrier();
  // (column x0 + lid.y, row y0 + lid.x) lives at N + (x0 + lid.y) * height + y0 + lid.x
  let ox = x0 + lid.y;
  let oy = y0 + lid.x;
  if (ox < params.width && oy < params.height) {
    fields[params.width * params.height + ox * params.height + oy] = tile[lid.x][lid.y];
  }
}
`;

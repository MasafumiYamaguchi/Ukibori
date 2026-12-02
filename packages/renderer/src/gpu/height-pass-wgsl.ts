import { WGSL_SCENE_BASE, WGSL_SCENE_BINDINGS } from "./wgsl";

/**
 * #25 compute-pass WGSL shaders — the first real WebGPU compute pass.
 *
 * Every module declares the FULL frozen #24 scene bindings (group 0,
 * bindings 0–4, verbatim from `WGSL_SCENE_BINDINGS`), and the scene buffers
 * genuinely feed the computation across the pipeline:
 *
 * - sceneHeader (binding 0): read directly for dimensions, counts and DPR
 *   (the SDF pass uses `maskCount`, every compose pass uses
 *   `renderWidth`/`renderHeight`/`surfaceCount`/`materialCount`/`dpr`)
 * - surfaces (binding 1): composed per-texel for geometry, owner and ties
 * - masks (binding 2): the SDF pass reads `width`/`height`/`alphaFormat`/
 *   `pixelOffset` directly from the MaskRecord
 * - maskPixels (binding 3): the GPU mask SDF is generated from the uploaded
 *   alpha (never a CPU-built SDF)
 * - materials (binding 4): the material-id pass reads MaterialRecord
 *   `flags` in a validity-dependent output path (valid scenes are
 *   unchanged: flags are always 0, so materialId == materialIndex)
 *
 * ## Passes
 *
 * The mask-SDF stage (three compute passes of one module: seed rows, seed
 * columns, bounded refine; see `MASK_SDF_WGSL`) writes the padded
 * signed-distance workspace with 5 scene storage bindings + maskMeta +
 * maskWorkspace + maskSeedScratch = 8. The composition stage that
 * `HeightPass` dispatches is TWO compute passes that resolve each texel's
 * owners exactly once (`composePasses = 2`):
 *
 * 1. owners (`COMPOSE_OWNERS_WGSL`): one candidate loop resolves both the
 *    deterministic full owner (the `ownerAt` rules) and the CASTER-ONLY
 *    owner (the `casterOwnerAt` rules: casting raised surfaces plus every
 *    inset modifier, so a non-casting top surface never hides a lower
 *    casting surface) and writes height, objectId and casterHeight
 * 2. attributes (`COMPOSE_ATTRIBUTES_WGSL`): derives coverage and
 *    materialId from that objectId
 *
 * Five outputs cannot share one stage within `maxStorageBuffersPerShaderStage`
 * (spec minimum 8) because the owner search alone reads five storage
 * buffers, so each compose pass binds only the scene buffers it reads:
 * owners = {sceneHeader, surfaces, masks} + maskMeta + maskWorkspace + 3
 * outputs = 8; attributes = {sceneHeader, surfaces, materials} + objectId
 * + 2 outputs = 6 (uniforms do not count). The five historical per-output
 * modules (`COMPOSE_HEIGHT_WGSL` ... `COMPOSE_CASTER_HEIGHT_WGSL`, one
 * owner search each, 5 scene + maskMeta + maskWorkspace + ONE output = 8)
 * stay exported as the bit-exact reference the browser suite
 * `fused-compose-parity.mjs` compares the two passes against.
 *
 * ## Pass bindings (group 1, owned by `HeightPass`)
 *
 * | binding | SDF pass | owners pass       | attributes pass  | per-output reference |
 * |---------|----------|-------------------|------------------|----------------------|
 * | 0       | uniform  | uniform           | uniform          | uniform              |
 * | 1       | maskMeta | maskMeta          | objectId (read)  | maskMeta             |
 * | 2       | workspace (read_write, u32 bits) | workspace (read, f32) | outCoverage | workspace (read) |
 * | 3       | maskSeedScratch | outHeight  | outMaterialId    | its ONE output       |
 * | 4       | —        | outObjectId       | —                | —                    |
 * | 5       | —        | outCasterHeight   | —                | —                    |
 *
 * `maskMeta` holds the per-mask workspace byte offsets (one u32 per mask,
 * plus the #32 candidate bin below); `maskWorkspace` holds the padded SDF
 * grids (the SDF passes write them, the owners pass reads them).
 *
 * ## HeightPassParams — 16 bytes, align 16, little-endian host packing
 *
 * | offset | size | field            | meaning                               |
 * |--------|------|------------------|---------------------------------------|
 * | 0      | 4    | totalMaskCells (u32) | sum over masks of (w+2)*(h+2)
 * |        |      |                  | padded cells (genuinely derived)      |
 * | 4      | 4    | workgroupSize (u32) | documented dispatch workgroup size |
 * | 8      | 4    | yOffset (u32)    | #32 texel-row dispatch offset: the   |
 * |        |      |                  | first global texel of the dispatched  |
 * |        |      |                  | region, `y0 * renderWidth` (0 for a   |
 * |        |      |                  | full frame; the compose passes index  |
 * |        |      |                  | `g = gid.x + yOffset`)               |
 * | 12     | 4    | regionEnd (u32)  | #32 EXCLUSIVE texel end of the        |
 * |        |      |                  | dispatched region (0 = full-frame     |
 * |        |      |                  | sentinel — a band may legitimately    |
 * |        |      |                  | start at y0 = 0, so the region is     |
 * |        |      |                  | signaled by regionEnd alone; the      |
 * |        |      |                  | compose passes guard `regionEnd != 0  |
 * |        |      |                  | && g >= regionEnd`, so dispatch       |
 * |        |      |                  | padding never writes a retained       |
 * |        |      |                  | texel outside the band)               |
 *
 * All other pass inputs come from the scene header itself
 * (`sceneHeader.maskCount` etc.), so no host-copied counts are needed.
 *
 * ## maskMeta — array<u32>, #32 candidate bin + per-mask workspace offsets
 *
 * `maskMeta` is REUSED as the deterministic surface-candidate bin for the
 * #32 partial recompute (no new storage binding, ABI unchanged):
 *
 * | element | meaning                                                   |
 * |---------|-----------------------------------------------------------|
 * | 0       | full-frame sentinel `0xFFFFFFFF`, or the PARTIAL candidate|
 * |         | count (0 = a zero-candidate band: write cleared/background)|
 * | 1..1+count | ORIGINAL surface indices the compose passes iterate    |
 * |         | (partial frames only; elements stay zero on full frames) |
 * | 1+surfaceCount+i | mask i's workspace BYTE offset (the SDF grid base,|
 * |         | shifted after the fixed `1 + surfaceCount` base)         |
 *
 * On full frames the sentinel makes the compose passes iterate every
 * ORIGINAL index `0..surfaceCount-1`; on partial frames they iterate only
 * the candidate ORIGINAL indices, so `objectId`/owner identity is
 * preserved. Mask dimensions, format and `pixelOffset` are read DIRECTLY
 * from the ABI `MaskRecord`; the SDF pass and the compose mask branch both
 * resolve the workspace offset through the shifted base, keeping the
 * lookup deterministic on every path.
 */

/** Dispatch workgroup size for every pass (documented, injected into WGSL). */
export const WORKGROUP_SIZE = 64;

/** HeightPassParams uniform byte length (16 bytes, 16-byte aligned). */
export const HEIGHT_PASS_PARAMS_BYTE_LENGTH = 16;

/** maskMeta stride: one u32 per element (candidate bin + mask offsets). */
export const MASK_META_STRIDE = 4;

/**
 * maskMeta element 0 on a FULL frame: the compose passes then iterate
 * every ORIGINAL surface index (identity). A partial frame writes the
 * candidate count here instead (0 = zero-candidate band; the compose
 * passes write the cleared/background outputs directly).
 */
export const MASK_META_FULL_SENTINEL = 0xffffffff;

/**
 * maskMeta layout: element 0 is the sentinel/count, elements
 * `1..1+surfaceCount` hold the candidate ORIGINAL surface indices, and the
 * per-mask workspace offsets start at `1 + surfaceCount` (mirrored by the
 * host packer and the WGSL `maskMetaOffset` helper).
 */
export const MASK_META_CANDIDATE_BASE = 1;

const PARAMS_UNIFORM = /* wgsl */ `
// #25 pass params (16 bytes, align 16; offsets pinned by height-pass.ts)
struct HeightPassParams {
  totalMaskCells: u32,   //  0 (sum of (mask.width+2)*(mask.height+2) padded cells)
  workgroupSize: u32,    //  4 (documented dispatch workgroup size)
  yOffset: u32,          //  8 (#32 region dispatch texel offset; 0 = full frame)
  regionEnd: u32,        // 12 (#32 exclusive region end; 0 = full frame)
}                        // size 16, align 16

const WORKGROUP_SIZE: u32 = ${WORKGROUP_SIZE}u;

@group(1) @binding(0) var<uniform> params: HeightPassParams;
`;

const MASK_META_BINDING = /* wgsl */ `
// #32 candidate bin + mask workspace offsets (see the module doc): element
// 0 is the full-frame sentinel or the partial candidate count, elements
// 1..1+surfaceCount hold the candidate ORIGINAL surface indices, and mask i
// workspace offsets live at 1 + surfaceCount + i.
@group(1) @binding(1) var<storage, read> maskMeta: array<u32>;
`;

const PARAMS_STRUCT = `${PARAMS_UNIFORM}${MASK_META_BINDING}`;

const CANDIDATE_CORE = /* wgsl */ `
const MASK_META_FULL_SENTINEL: u32 = ${MASK_META_FULL_SENTINEL}u;

// Mask i's workspace byte offset, resolved through the fixed candidate base
// (1 + surfaceCount). Deterministic on full and partial frames.
fn maskMetaOffset(maskIndex: u32) -> u32 {
  return maskMeta[1u + sceneHeader.surfaceCount + maskIndex];
}

// The surface iteration count for the compose loops: the full-frame
// sentinel means every ORIGINAL index (identity); otherwise element 0 is
// the partial candidate count (0 = a zero-candidate band, so the loops
// never run and the cleared/background outputs are written directly).
fn composeSurfaceCount() -> u32 {
  if (maskMeta[0] == MASK_META_FULL_SENTINEL) {
    return sceneHeader.surfaceCount;
  }
  return maskMeta[0];
}

// The ORIGINAL surface index of the k-th iteratee: identity on full frames
// (the sentinel path), the binned ORIGINAL index on partial frames, so the
// objectId/owner written to the outputs is the ABI surface index.
fn composeSurfaceIndex(k: u32) -> u32 {
  if (maskMeta[0] == MASK_META_FULL_SENTINEL) {
    return k;
  }
  return maskMeta[1u + k];
}
`;

/**
 * Largest padded mask extent (`width + 2` or `height + 2`) the GPU mask-SDF
 * stage accepts. The seed passes keep squared distances on the 2x grid as
 * u32: |dx2|, |dy2| < 2 * extent, so a squared distance is below
 * 2 * (2 * 16384)^2 = 2^31, and the widened search bound of the refine pass
 * stays below 2.2e9 — all strictly under the u32 "no contour" sentinel.
 * `HeightPass` rejects larger masks before any device call.
 */
export const MASK_SDF_MAX_PADDED_EXTENT = 16384;

const SDF_GROUP1 = /* wgsl */ `
// The workspace is viewed as raw u32 bits here: the seed passes park 2x-grid
// squared distances in it, and the refine pass overwrites every cell with
// the f32 bit pattern of the signed distance the compose passes read.
@group(1) @binding(2) var<storage, read_write> maskWorkspace: array<u32>;
// Per-(block row, cell column) squared distance to the nearest contour block
// of that row (seed rows pass); laid out like the workspace.
@group(1) @binding(3) var<storage, read_write> maskSeedScratch: array<u32>;

const PAD: u32 = 1u;                          // virtual one-cell transparent padding
const ALPHA_FORMAT_F32: u32 = 0u;
const ALPHA_FORMAT_U8: u32 = 1u;
// Largest finite f32 (used as the "no segment" sentinel in the SDF scan).
const F32_MAX: f32 = 3.4028234663852886e+38;
// "No contour block" sentinel of the u32 seed distances. Every real squared
// distance is < 2^31 (see MASK_SDF_MAX_PADDED_EXTENT on the host).
const NO_SEED: u32 = 0xffffffffu;

fn readAlphaByte(blobSectionOffset: u32, index: u32) -> u32 {
  let byteOffset = blobSectionOffset + index;
  let word = maskPixels[byteOffset >> 2u];
  return (word >> ((byteOffset & 3u) * 8u)) & 0xffu;
}

fn readAlphaF32(blobSectionOffset: u32, index: u32) -> f32 {
  return bitcast<f32>(maskPixels[(blobSectionOffset + index * 4u) >> 2u]);
}

// Absolute ABI byte offset of the mask-pixel section, derived from the
// header counts (ABI mask pixelOffset is absolute; the bound mask-pixel
// section starts at offset zero).
fn maskPixelsSectionBase() -> u32 {
  return 128u + sceneHeader.surfaceCount * 128u
    + sceneHeader.maskCount * 32u
    + sceneHeader.materialCount * 64u;
}

// Coverage in [0, 1] of the padded cell (r, c) of the mask at maskIndex.
// Dimensions, format and blob offset come DIRECTLY from the ABI MaskRecord.
// A cell is ink when its coverage is >= 0.5 (>= 128 for u8 alpha).
fn coverageAt(maskIndex: u32, r: u32, c: u32) -> f32 {
  let mask = masks[maskIndex];
  if (r < PAD || r >= PAD + mask.height || c < PAD || c >= PAD + mask.width) {
    return 0.0; // virtual transparent padding
  }
  let i = (r - PAD) * mask.width + (c - PAD);
  let blob = mask.pixelOffset - maskPixelsSectionBase();
  if (mask.alphaFormat == ALPHA_FORMAT_U8) {
    return f32(readAlphaByte(blob, i)) / 255.0;
  }
  return readAlphaF32(blob, i);
}

// Where coverage crosses 0.5 between two centers (CPU twin: contourCrossing).
fn contourCrossing(a: f32, b: f32) -> f32 {
  return (0.5 - a) / (b - a);
}

// Squared distance from p to segment a-b (CPU twin: segmentDistanceSquared).
fn segmentDistance2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let pa = p - a;
  let ab = b - a;
  let dd = ab.x * ab.x + ab.y * ab.y;
  var t = 0.0;
  if (dd > 0.0) {
    t = clamp((pa.x * ab.x + pa.y * ab.y) / dd, 0.0, 1.0);
  }
  let e = pa - ab * t;
  return e.x * e.x + e.y * e.y;
}

// Distance to the join of two crossings: straight, or bent through the block
// center when the block carries no partial coverage (CPU twin: blockSegments).
fn joinDistance2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, center: vec2<f32>, hard: bool) -> f32 {
  if (hard) {
    return min(segmentDistance2(p, a, center), segmentDistance2(p, center, b));
  }
  return segmentDistance2(p, a, b);
}

fn isHard(a: f32) -> bool {
  return a == 0.0 || a == 1.0;
}

// Marching-squares case of a block from its four corner coverages.
fn blockCode(a00: f32, a10: f32, a11: f32, a01: f32) -> u32 {
  var code = 0u;
  if (a00 >= 0.5) { code |= 1u; }
  if (a10 >= 0.5) { code |= 2u; }
  if (a11 >= 0.5) { code |= 4u; }
  if (a01 >= 0.5) { code |= 8u; }
  return code;
}

// True when the block whose top-left center is (rr, cc) holds a contour
// segment (exactly the blocks blockDistance2 measures).
fn blockHasContour(maskIndex: u32, rr: u32, cc: u32) -> bool {
  let code = blockCode(
    coverageAt(maskIndex, rr, cc),
    coverageAt(maskIndex, rr, cc + 1u),
    coverageAt(maskIndex, rr + 1u, cc + 1u),
    coverageAt(maskIndex, rr + 1u, cc),
  );
  return code != 0u && code != 15u;
}

// Squared distance from center to the contour segments of the block whose
// top-left center is (rr, cc); F32_MAX when the block holds none.
fn blockDistance2(maskIndex: u32, rr: u32, cc: u32, center: vec2<f32>) -> f32 {
  let a00 = coverageAt(maskIndex, rr, cc);
  let a10 = coverageAt(maskIndex, rr, cc + 1u);
  let a01 = coverageAt(maskIndex, rr + 1u, cc);
  let a11 = coverageAt(maskIndex, rr + 1u, cc + 1u);
  let code = blockCode(a00, a10, a11, a01);
  var best = F32_MAX;
  if (code != 0u && code != 15u) {
    let x0 = f32(cc);
    let y0 = f32(rr);
    // Crossings on the four sides; only those the case uses are read.
    let top = vec2<f32>(x0 + contourCrossing(a00, a10), y0);
    let bottom = vec2<f32>(x0 + contourCrossing(a01, a11), y0 + 1.0);
    let left = vec2<f32>(x0, y0 + contourCrossing(a00, a01));
    let right = vec2<f32>(x0 + 1.0, y0 + contourCrossing(a10, a11));
    let mid = vec2<f32>(x0 + 0.5, y0 + 0.5);
    let hard = isHard(a00) && isHard(a10) && isHard(a01) && isHard(a11);
    if (code == 1u || code == 14u) {
      best = min(best, joinDistance2(center, left, top, mid, hard));
    } else if (code == 2u || code == 13u) {
      best = min(best, joinDistance2(center, top, right, mid, hard));
    } else if (code == 4u || code == 11u) {
      best = min(best, joinDistance2(center, right, bottom, mid, hard));
    } else if (code == 8u || code == 7u) {
      best = min(best, joinDistance2(center, bottom, left, mid, hard));
    } else if (code == 3u || code == 12u) {
      best = min(best, segmentDistance2(center, left, right));
    } else if (code == 6u || code == 9u) {
      best = min(best, segmentDistance2(center, top, bottom));
    } else {
      // Two inked diagonal centers: connected ink cuts off the two empty
      // corners, otherwise each inked corner is cut off on its own.
      let connected = ((a00 + a10) + (a01 + a11)) * 0.25 >= 0.5;
      if ((code == 5u) != connected) {
        best = min(best, joinDistance2(center, left, top, mid, hard));
        best = min(best, joinDistance2(center, right, bottom, mid, hard));
      } else {
        best = min(best, joinDistance2(center, top, right, mid, hard));
        best = min(best, joinDistance2(center, bottom, left, mid, hard));
      }
    }
  }
  return best;
}

// One padded cell of one mask, resolved from the global cell index.
struct MaskCell {
  maskIndex: u32,
  r: u32,
  c: u32,
  pw: u32,
  ph: u32,
  base: u32, // workspace element offset of the mask's padded grid
}

// Global cell -> (mask index, cell inside the mask). Padded grids are laid
// out back-to-back in mask order, so the cumulative cell count locates the
// mask (maskCount is bounded and small; a linear scan is exact). Cell
// counts are derived from the ABI MaskRecords.
fn locateCell(g: u32) -> MaskCell {
  var maskIndex = 0u;
  var cellBase = 0u;
  for (var m = 0u; m < sceneHeader.maskCount; m++) {
    let mask = masks[m];
    let cells = (mask.width + 2u) * (mask.height + 2u);
    if (g < cellBase + cells) {
      maskIndex = m;
      break;
    }
    cellBase += cells;
  }
  let mask = masks[maskIndex];
  let pw = mask.width + 2u;
  let ph = mask.height + 2u;
  let cell = g - cellBase;
  return MaskCell(maskIndex, cell / pw, cell % pw, pw, ph, maskMetaOffset(maskIndex) >> 2u);
}

// Exact floor(sqrt(m)) for m < 2^32 - 2^17 (every caller stays below 2.2e9).
fn isqrt(m: u32) -> u32 {
  var s = u32(sqrt(f32(m)));
  while (s * s > m) { s -= 1u; }
  while ((s + 1u) * (s + 1u) <= m) { s += 1u; }
  return s;
}
`;

/**
 * Mask-SDF stage: generates the signed distance field of every mask from
 * the UPLOADED alpha (never from a CPU-built SDF). It mirrors the CPU oracle
 * `computeMaskSdf`:
 *
 * - the silhouette is the 0.5 iso-contour of coverage, recovered as a
 *   polyline by marching squares over the padded cell centers
 * - the raster is padded with one virtual transparent cell so ink touching
 *   the edge has a proper outer boundary (the padded grid is kept in the
 *   result)
 * - between neighboring centers on opposite sides of 0.5 the contour crosses
 *   where linear interpolation of coverage reaches 0.5, so an anti-aliased
 *   raster yields sub-pixel outline positions
 * - a block with no partial coverage keeps a square corner (crossings joined
 *   through the block center), so a binary raster keeps its exact
 *   pixel-staircase outline
 * - each cell takes the minimum distance over the segments of every block
 *   that can hold the nearest one, signed negative inside (`distance < 0`
 *   is coverage)
 *
 * The stage is THREE compute passes over the padded cells (entry points of
 * this one module, dispatched back-to-back in one encoder):
 *
 * 1. `seedRows`: for each (block row br, cell column c) the squared 2x-grid
 *    distance to the nearest contour-holding block of that row, into
 *    `maskSeedScratch` (cell centers sit at odd, block centers at even 2x
 *    coordinates, as in the CPU `seeds` grid)
 * 2. `seedColumns`: for each cell the minimum over block rows of
 *    dy2^2 + seedRows(br, c), i.e. the exact squared 2x-grid distance N to
 *    the nearest contour block center, into the workspace as u32
 * 3. `main`: each cell reads its own N and scans only the blocks whose
 *    centers lie in the ring [sqrt(N), bound] (2x units). The nearest
 *    segment lies within BLOCK_REACH of the nearest contour block's center,
 *    and its own block center within BLOCK_REACH of it, so every block that
 *    can hold the minimum is within sqrt(N) + 4 * BLOCK_REACH; blocks
 *    closer than sqrt(N) hold no contour by definition (an exact integer
 *    test). The bound is WIDENED on the safe side (relative 1/1024 plus
 *    1/8 absolute, 2x units) to cover f32 rounding of the segment
 *    endpoints and distances; scanning extra blocks cannot change the
 *    minimum, so the result equals the exhaustive scan.
 *
 * Reads sceneHeader (maskCount), the ABI MaskRecords (width/height/format/
 * pixelOffset), maskPixels (alpha) and maskMeta (workspace byte offsets);
 * the remaining scene bindings are declared and bound but only the SDF
 * inputs are read here. Storage bindings: 5 scene + maskMeta + workspace +
 * seed scratch = 8.
 */
export const MASK_SDF_WGSL = /* wgsl */ `
${WGSL_SCENE_BASE}
${WGSL_SCENE_BINDINGS}
${PARAMS_STRUCT}
${CANDIDATE_CORE}
${SDF_GROUP1}

// Pass 1: nearest contour block within the same block row.
@compute @workgroup_size(WORKGROUP_SIZE)
fn seedRows(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.totalMaskCells) {
    return; // in-shader bounds guard
  }
  let cell = locateCell(g);
  let br = cell.r;
  if (br + 1u >= cell.ph) {
    return; // the last padded row starts no block
  }
  let bw = cell.pw - 1u;
  let c = cell.c;
  // Block bc sits at dx2 = 2 * (bc - c) + 1: walk outward (right block
  // c + j, left block c - 1 - j, both at |dx2| = 2j + 1) to the first hit.
  var found = NO_SEED;
  for (var j = 0u; j < cell.pw; j++) {
    let hasRight = c + j < bw;
    let hasLeft = j < c;
    if (!hasRight && !hasLeft) {
      break;
    }
    if ((hasRight && blockHasContour(cell.maskIndex, br, c + j)) ||
        (hasLeft && blockHasContour(cell.maskIndex, br, c - 1u - j))) {
      let dx2 = 2u * j + 1u;
      found = dx2 * dx2;
      break;
    }
  }
  maskSeedScratch[cell.base + br * cell.pw + c] = found;
}

// Pass 2: exact squared 2x-grid distance to the nearest contour block.
@compute @workgroup_size(WORKGROUP_SIZE)
fn seedColumns(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.totalMaskCells) {
    return; // in-shader bounds guard
  }
  let cell = locateCell(g);
  let r = cell.r;
  let c = cell.c;
  let bh = cell.ph - 1u;
  // Block row br sits at dy2 = 2 * (br - r) + 1: walk outward (below
  // r + j, above r - 1 - j, both at |dy2| = 2j + 1) until no farther row
  // can improve the minimum.
  var best = NO_SEED;
  for (var j = 0u; j < cell.ph; j++) {
    let dy = 2u * j + 1u;
    let dy2 = dy * dy;
    if (dy2 >= best) {
      break;
    }
    let hasBelow = r + j < bh;
    let hasAbove = j < r;
    if (!hasBelow && !hasAbove) {
      break;
    }
    if (hasBelow) {
      let dx2 = maskSeedScratch[cell.base + (r + j) * cell.pw + c];
      if (dx2 != NO_SEED) { best = min(best, dy2 + dx2); }
    }
    if (hasAbove) {
      let dx2 = maskSeedScratch[cell.base + (r - 1u - j) * cell.pw + c];
      if (dx2 != NO_SEED) { best = min(best, dy2 + dx2); }
    }
  }
  maskWorkspace[cell.base + r * cell.pw + c] = best;
}

// Minimum over the blocks of block row br at |dx2| in [xMin, xMax].
fn scanBlockRow(maskIndex: u32, br: u32, c: u32, bw: u32, xMin: u32, xMax: u32, center: vec2<f32>) -> f32 {
  var best = F32_MAX;
  if (xMax == 0u) {
    return best;
  }
  // |dx2| = 2j + 1 for the right block c + j and the left block c - 1 - j.
  for (var j = xMin / 2u; j <= (xMax - 1u) / 2u; j++) {
    let hasRight = c + j < bw;
    let hasLeft = j < c;
    if (!hasRight && !hasLeft) {
      break;
    }
    if (hasRight) {
      best = min(best, blockDistance2(maskIndex, br, c + j, center));
    }
    if (hasLeft) {
      best = min(best, blockDistance2(maskIndex, br, c - 1u - j, center));
    }
  }
  return best;
}

// Pass 3: signed distance from the ring of blocks that can hold the nearest
// segment (reads and overwrites only its own workspace cell).
@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.totalMaskCells) {
    return; // in-shader bounds guard
  }
  let cell = locateCell(g);
  let maskIndex = cell.maskIndex;
  let r = cell.r;
  let c = cell.c;
  let index = cell.base + r * cell.pw + c;
  let nearest2 = maskWorkspace[index];

  // No contour at all: keep the historical far-positive sentinel.
  var distance = sqrt(F32_MAX) * 0.5;
  if (nearest2 != NO_SEED) {
    let center = vec2<f32>(f32(c), f32(r)); // padded-cell center
    // Outer radius sqrt(N) + 4 * BLOCK_REACH (= 2 * sqrt(2) in 2x units),
    // widened by 1/1024 relative + 1/8 absolute; u32 because N < 2^31.
    let outer = sqrt(f32(nearest2)) * (1.0 + 1.0 / 1024.0) + 2.0 * sqrt(2.0) + 0.125;
    let bound = u32(ceil(outer * outer));
    let bw = cell.pw - 1u;
    let bh = cell.ph - 1u;
    var best = F32_MAX;
    for (var j = 0u; j < cell.ph; j++) {
      let dy = 2u * j + 1u;
      let dy2 = dy * dy;
      if (dy2 > bound) {
        break;
      }
      let hasBelow = r + j < bh;
      let hasAbove = j < r;
      if (!hasBelow && !hasAbove) {
        break;
      }
      let xMax = isqrt(bound - dy2);
      // Blocks with dx2^2 + dy2^2 < N hold no contour: skip |dx2| < xMin.
      var xMin = 0u;
      if (nearest2 > dy2) {
        xMin = isqrt(nearest2 - dy2 - 1u) + 1u;
      }
      if (hasBelow) {
        best = min(best, scanBlockRow(maskIndex, r + j, c, bw, xMin, xMax, center));
      }
      if (hasAbove) {
        best = min(best, scanBlockRow(maskIndex, r - 1u - j, c, bw, xMin, xMax, center));
      }
    }
    if (best < F32_MAX) {
      distance = sqrt(best);
    }
  }
  let inside = coverageAt(maskIndex, r, c) >= 0.5;
  let signedDistance = select(distance, -distance, inside);
  maskWorkspace[index] = bitcast<u32>(signedDistance);
}
`;

/** Entry points of `MASK_SDF_WGSL`, in dispatch order (one compute pass each). */
export const MASK_SDF_ENTRY_POINTS = ["seedRows", "seedColumns", "main"] as const;

// ---------------------------------------------------------------------------
// Composition core plus the five per-output REFERENCE modules (one owner
// search each). Each has 5 scene storage bindings + maskMeta + maskWorkspace
// + exactly ONE output storage = 8 (plus the uniform). `HeightPass` no
// longer dispatches them (see the fused owners/attributes modules below);
// they stay exported as the bit-exact reference for the fused passes.
// ---------------------------------------------------------------------------

const COMPOSE_GROUP1 = /* wgsl */ `
@group(1) @binding(2) var<storage, read> maskWorkspace: array<f32>;
`;

const COMPOSE_CORE = /* wgsl */ `
const SHAPE_ROUNDED_RECT: u32 = 0u;
const SHAPE_MASK: u32 = 1u;
const PROFILE_FLAT: u32 = 0u;
const PROFILE_BEVEL: u32 = 1u;
const NO_OWNER: u32 = 0xffffffffu;
// ABI SurfaceRecord flags (offset 28): bit0 castsShadow, bit1 receivesShadow
const FLAG_CASTS_SHADOW: u32 = 0x1u;
const FLAG_PROFILE_INSET: u32 = 0x4u;
const FLAG_PROFILE_OUT: u32 = 0x8u;
// Most-negative f32: "no geometry" sentinel (CPU uses -Infinity; heights are
// validated >= 0, so the h >= 0 test cleanly separates coverage from
// no-coverage).
const F32_NEG_MAX: f32 = -3.4028234663852886e+38;

struct OwnerResult {
  best: f32,
  owner: u32,
}

// Height of surface i at logical scene position (sx, sy). Returns the
// no-coverage sentinel outside the shape (CPU: -Infinity).
fn shapeHeightAt(i: u32, sx: f32, sy: f32) -> f32 {
  let s = surfaces[i];
  var distance = 0.0;
  if (s.shapeKind == SHAPE_ROUNDED_RECT) {
    let halfW = s.localSize.x * 0.5;
    let halfH = s.localSize.y * 0.5;
    let r = min(s.radius, min(halfW, halfH));
    let pdx = sx - (s.localToSceneRow0.z + halfW);
    let pdy = sy - (s.localToSceneRow1.z + halfH);
    let qx = abs(pdx) - halfW + r;
    let qy = abs(pdy) - halfH + r;
    let outer = length(vec2(max(qx, 0.0), max(qy, 0.0)));
    let inner = min(max(qx, qy), 0.0);
    distance = outer + inner - r;
  } else {
    let maskIndex = s.maskIndex;
    let mask = masks[maskIndex];
    let mw = f32(mask.width);
    let mh = f32(mask.height);
    let px = (sx - s.localToSceneRow0.z) / s.localSize.x * mw;
    let py = (sy - s.localToSceneRow1.z) / s.localSize.y * mh;
    let scale = s.localSize.x / mw;
    let pw = mask.width + 2u;
    let ph = mask.height + 2u;
    let fx = clamp(px + 0.5, 0.0, f32(pw - 1u));
    let fy = clamp(py + 0.5, 0.0, f32(ph - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, pw - 1u);
    let y1 = min(y0 + 1u, ph - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let base = maskMetaOffset(maskIndex) >> 2u;
    let v00 = maskWorkspace[base + y0 * pw + x0];
    let v10 = maskWorkspace[base + y0 * pw + x1];
    let v01 = maskWorkspace[base + y1 * pw + x0];
    let v11 = maskWorkspace[base + y1 * pw + x1];
    let top = v00 + (v10 - v00) * tx;
    let bottom = v01 + (v11 - v01) * tx;
    distance = (top + (bottom - top) * ty) * scale;
  }
  if (distance >= 0.0) {
    return F32_NEG_MAX; // no coverage
  }
  var value = 1.0;
  if (s.profileKind != PROFILE_FLAT && s.bevelWidth > 0.0) {
    let t = clamp(-distance / s.bevelWidth, 0.0, 1.0);
    switch s.profileKind {
      case 1u: {
        // Preserve the original smoothstep evaluation order for old scenes.
        let u = clamp((distance + s.bevelWidth) / s.bevelWidth, 0.0, 1.0);
        value = 1.0 - u * u * (3.0 - 2.0 * u);
      }
      case 2u: { value = t; }
      case 3u: { value = t * t; }
      case 4u: { value = 1.0 - (1.0 - t) * (1.0 - t); }
      case 5u: {
        // Explicit endpoints avoid pow(0,p) backend edge cases.
        if (t == 0.0 || t == 1.0) { value = t; }
        else if ((s.flags & FLAG_PROFILE_OUT) != 0u) {
          value = 1.0 - pow(1.0 - t, s.profileExponent);
        } else { value = pow(t, s.profileExponent); }
      }
      default: {}
    }
  }
  let local = s.thickness * value;
  if ((s.flags & FLAG_PROFILE_INSET) != 0u) {
    return max(0.0, s.elevation - local);
  }
  return s.elevation + local;
}

// Deterministic owner composition, mirroring composeHeightField: larger
// f32 height wins, exact ties go to the later surface (paint order == array
// order); background has height 0 and no owner. Every compose pass calls
// this, so height/coverage/objectId/materialId always agree.
//
// #32: the loop iterates ONLY the binned candidate surfaces (ORIGINAL
// indices) on a partial frame, or every ORIGINAL index on a full frame
// (the maskMeta[0] sentinel path). A zero-candidate band never runs the
// loop and falls through to the background owner below. The owner written
// is the ORIGINAL ABI surface index, so objectId identity is preserved
// exactly.
fn ownerAt(sx: f32, sy: f32) -> OwnerResult {
  var best = 0.0;
  var owner = NO_OWNER;
  let candidateCount = composeSurfaceCount();
  for (var k = 0u; k < candidateCount; k++) {
    let i = composeSurfaceIndex(k);
    let s = surfaces[i];
    // Conservative ABI bounds cull before SDF evaluation.
    if (sx < s.bounds.x || sx > s.bounds.z || sy < s.bounds.y || sy > s.bounds.w) {
      continue;
    }
    let h = shapeHeightAt(i, sx, sy);
    if (h >= 0.0) {
      let inset = (s.flags & FLAG_PROFILE_INSET) != 0u;
      if (select(h >= best, h < best, inset)) {
        best = h;
        owner = i;
      }
    }
  }
  return OwnerResult(best, owner);
}
`;

const COMPOSE_CASTER_CORE = /* wgsl */ `
// CASTER-ONLY owner composition (#27/#61): consider casting raised surfaces
// and ALL inset modifiers, with the same ordered raise/carve
// geometry/tie rules as ownerAt. This is the Hcaster field: a non-casting
// top surface never hides a lower casting surface. Filtering the already
// selected full owner would be incorrect (a texel owned by a non-casting
// top would drop the casting surface below it); the search must be
// independent. Writes 0.0 (base plane) for texels with no casting owner.
fn casterOwnerAt(sx: f32, sy: f32) -> OwnerResult {
  var best = 0.0;
  var owner = NO_OWNER;
  let candidateCount = composeSurfaceCount();
  for (var k = 0u; k < candidateCount; k++) {
    let i = composeSurfaceIndex(k);
    let s = surfaces[i];
    if ((s.flags & (FLAG_CASTS_SHADOW | FLAG_PROFILE_INSET)) == 0u) {
      continue;
    }
    if (sx < s.bounds.x || sx > s.bounds.z || sy < s.bounds.y || sy > s.bounds.w) {
      continue;
    }
    let h = shapeHeightAt(i, sx, sy);
    if (h >= 0.0) {
      let inset = (s.flags & FLAG_PROFILE_INSET) != 0u;
      if (select(h >= best, h < best, inset)) {
        best = h;
        owner = i;
      }
    }
  }
  return OwnerResult(best, owner);
}
`;

const COMPOSE_MAIN_ENTRY = /* wgsl */ `
@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {`;

const COMPOSE_TEXEL_GUARD = /* wgsl */ `
  // #32 region dispatch: yOffset (0 on a full frame) shifts the 1D texel
  // index into the band the host dispatched, so a clipped region writes
  // exactly its rows and every other texel stays retained. The first guard
  // is the historical full-frame bound; the second uses regionEnd (0 =
  // full-frame sentinel; a band may legitimately start at y0 = 0, so the
  // region is signaled by regionEnd alone) to stop the tail workgroup's
  // padded invocations, which lie inside the buffer but past the band end,
  // so they can never write a retained texel outside the band.
  let g = gid.x + params.yOffset;
  let texelCount = sceneHeader.renderWidth * sceneHeader.renderHeight;
  if (g >= texelCount) {
    return; // in-shader bounds guard
  }
  if (params.regionEnd != 0u && g >= params.regionEnd) {
    return; // #32 region-bound guard (padding-safe; never active on a full frame)
  }`;

const COMPOSE_TEXEL_SAMPLE = /* wgsl */ `
  let tx = g % sceneHeader.renderWidth;
  let ty = g / sceneHeader.renderWidth;
  let sx = (f32(tx) + 0.5) / sceneHeader.dpr;
  let sy = (f32(ty) + 0.5) / sceneHeader.dpr;`;

const COMPOSE_MAIN_PRELUDE = `${COMPOSE_MAIN_ENTRY}${COMPOSE_TEXEL_GUARD}${COMPOSE_TEXEL_SAMPLE}
  let r = OWNER_CALL;
`;

/** Build one output-specific composition module (all five scene bindings). */
function composeModule(
  outputBinding: string,
  writeBody: string,
  ownerCall = "ownerAt(sx, sy)",
  extraCore = "",
): string {
  const prelude = COMPOSE_MAIN_PRELUDE.replace("OWNER_CALL", ownerCall);
  return `${WGSL_SCENE_BASE}
${WGSL_SCENE_BINDINGS}
${PARAMS_STRUCT}
${CANDIDATE_CORE}
${COMPOSE_GROUP1}
${outputBinding}
${COMPOSE_CORE}
${extraCore}
${prelude}
${writeBody}
}
`;
}

/**
 * Height output pass: writes `best` (absolute scene-space z; 0 for
 * background/base plane). Reads sceneHeader for dims/counts/DPR and
 * SurfaceRecords for geometry/owner (plus MaskRecords/workspace for mask
 * shapes).
 */
export const COMPOSE_HEIGHT_WGSL = composeModule(
  "@group(1) @binding(3) var<storage, read_write> outHeight: array<f32>;",
  `  outHeight[g] = select(0.0, r.best, r.owner != NO_OWNER);`,
);

/** Coverage output pass: 1 when a surface owns the texel, 0 for background. */
export const COMPOSE_COVERAGE_WGSL = composeModule(
  "@group(1) @binding(3) var<storage, read_write> outCoverage: array<u32>;",
  `  outCoverage[g] = select(0u, 1u, r.owner != NO_OWNER);`,
);

/** Object-id output pass: ABI surface index of the owner, or NO_OWNER. */
export const COMPOSE_OBJECT_ID_WGSL = composeModule(
  "@group(1) @binding(3) var<storage, read_write> outObjectId: array<u32>;",
  `  outObjectId[g] = r.owner;`,
);

/**
 * Material-id output pass: the MaterialRecord is genuinely read in a
 * validity-dependent path — the record's `flags` must be 0 for the id to be
 * written (strict validation guarantees this for valid scenes, so
 * materialId == materialIndex and CPU parity is preserved); an out-of-range
 * material index also yields NO_OWNER instead of a garbage write.
 */
export const COMPOSE_MATERIAL_ID_WGSL = composeModule(
  "@group(1) @binding(3) var<storage, read_write> outMaterialId: array<u32>;",
  `  if (r.owner != NO_OWNER) {
    let matIndex = surfaces[r.owner].materialIndex;
    if (matIndex < sceneHeader.materialCount) {
      outMaterialId[g] = select(matIndex, NO_OWNER, materials[matIndex].flags != 0u);
    } else {
      outMaterialId[g] = NO_OWNER;
    }
  } else {
    outMaterialId[g] = NO_OWNER;
  }`,
);

/**
 * Caster-height output pass (#27): writes the composed caster-only height
 * field Hcaster — the same f32 absolute scene-space z layout as `outHeight`,
 * but the owner search (`casterOwnerAt`) considers casting raised surfaces
 * plus every inset modifier. `0.0` (base plane) where no casting surface
 * owns the texel. Shadow visibility (#27 ShadowPass) samples this field
 * bilinearly, so a non-casting top surface never hides a lower casting
 * surface and caster boundaries follow the bilinear height semantics of
 * `composeCasterHeightField`.
 */
export const COMPOSE_CASTER_HEIGHT_WGSL = composeModule(
  "@group(1) @binding(3) var<storage, read_write> outCasterHeight: array<f32>;",
  `  outCasterHeight[g] = select(0.0, r.best, r.owner != NO_OWNER);`,
  "casterOwnerAt(sx, sy)",
  COMPOSE_CASTER_CORE,
);

// ---------------------------------------------------------------------------
// Fused composition (what `HeightPass` dispatches): the owner search runs
// ONCE per texel and feeds all five outputs through two passes.
//
// One pass cannot hold all five outputs: with the spec-minimum
// maxStorageBuffersPerShaderStage of 8, five output storage buffers leave
// three for inputs, while the owner search alone reads sceneHeader,
// surfaces, masks, maskMeta and maskWorkspace. So:
//
// 1. owners pass (`COMPOSE_OWNERS_WGSL`): one loop over the candidate
//    surfaces evaluates `shapeHeightAt` once per surface and updates BOTH
//    the full owner (the `ownerAt` rules) and the caster-only owner (the
//    `casterOwnerAt` rules: casting raised surfaces plus every inset
//    modifier). Writes height, objectId and casterHeight. Storage: scene
//    {sceneHeader, surfaces, masks} 3 + maskMeta + maskWorkspace + 3
//    outputs = 8.
// 2. attributes pass (`COMPOSE_ATTRIBUTES_WGSL`): reads the objectId the
//    owners pass just wrote and derives coverage and materialId from it
//    (no owner search). Storage: scene {sceneHeader, surfaces, materials}
//    3 + objectId + 2 outputs = 6.
//
// Each pass binds only the scene buffers it reads (a subset layout of the
// frozen group-0 binding NUMBERS); the SDF stage keeps the full scene
// layout. The outputs are bit-identical to the five per-output modules
// above: the same `shapeHeightAt` value and the same comparison/tie order
// decide both owners, and the derived outputs are the same expressions of
// the same owner.
// ---------------------------------------------------------------------------

/** Declarations of the named scene bindings only (binding numbers unchanged). */
function sceneBindings(names: readonly string[]): string {
  const lines = WGSL_SCENE_BINDINGS.split("\n").filter((line) =>
    names.some((name) => line.includes(` ${name}:`)),
  );
  if (lines.length !== names.length) {
    throw new Error(`unknown scene binding in ${names.join(", ")}`);
  }
  return lines.join("\n");
}

const COMPOSE_OWNERS_CORE = /* wgsl */ `
struct OwnersResult {
  best: f32,
  owner: u32,
  casterBest: f32,
  casterOwner: u32,
}

// ownerAt and casterOwnerAt in ONE loop. Both searches visit the same
// candidates in the same order with the same bounds cull, and a surface
// that passes the cull has one height value, so evaluating it once and
// applying each search's own filter and raise/carve tie rule yields exactly
// the two separate searches' results. The caster search still never looks
// at the full owner, so a non-casting top surface never hides a lower
// casting surface.
fn ownersAt(sx: f32, sy: f32) -> OwnersResult {
  var best = 0.0;
  var owner = NO_OWNER;
  var casterBest = 0.0;
  var casterOwner = NO_OWNER;
  let candidateCount = composeSurfaceCount();
  for (var k = 0u; k < candidateCount; k++) {
    let i = composeSurfaceIndex(k);
    let s = surfaces[i];
    // Conservative ABI bounds cull before SDF evaluation.
    if (sx < s.bounds.x || sx > s.bounds.z || sy < s.bounds.y || sy > s.bounds.w) {
      continue;
    }
    let h = shapeHeightAt(i, sx, sy);
    if (h >= 0.0) {
      let inset = (s.flags & FLAG_PROFILE_INSET) != 0u;
      if (select(h >= best, h < best, inset)) {
        best = h;
        owner = i;
      }
      if ((s.flags & (FLAG_CASTS_SHADOW | FLAG_PROFILE_INSET)) != 0u &&
          select(h >= casterBest, h < casterBest, inset)) {
        casterBest = h;
        casterOwner = i;
      }
    }
  }
  return OwnersResult(best, owner, casterBest, casterOwner);
}
`;

/**
 * Owners pass: resolves the full owner and the caster-only owner of every
 * texel in one search and writes `outHeight` (`best`, 0 for background),
 * `outObjectId` (ABI surface index or NO_OWNER) and `outCasterHeight`
 * (caster-only `best`, 0.0 where no casting surface owns the texel).
 */
export const COMPOSE_OWNERS_WGSL = /* wgsl */ `${WGSL_SCENE_BASE}
${sceneBindings(["sceneHeader", "surfaces", "masks"])}
${PARAMS_STRUCT}
${CANDIDATE_CORE}
${COMPOSE_GROUP1}
@group(1) @binding(3) var<storage, read_write> outHeight: array<f32>;
@group(1) @binding(4) var<storage, read_write> outObjectId: array<u32>;
@group(1) @binding(5) var<storage, read_write> outCasterHeight: array<f32>;
${COMPOSE_CORE}
${COMPOSE_OWNERS_CORE}
${COMPOSE_MAIN_ENTRY}${COMPOSE_TEXEL_GUARD}${COMPOSE_TEXEL_SAMPLE}
  let r = ownersAt(sx, sy);
  outHeight[g] = select(0.0, r.best, r.owner != NO_OWNER);
  outObjectId[g] = r.owner;
  outCasterHeight[g] = select(0.0, r.casterBest, r.casterOwner != NO_OWNER);
}
`;

/**
 * Attributes pass: derives coverage and materialId from the objectId the
 * owners pass wrote for the same texel (same band, earlier pass of the same
 * encoder). The MaterialRecord is read in the same validity-dependent path
 * as `COMPOSE_MATERIAL_ID_WGSL`: a non-zero `flags` or an out-of-range
 * material index yields NO_OWNER.
 */
export const COMPOSE_ATTRIBUTES_WGSL = /* wgsl */ `${WGSL_SCENE_BASE}
${sceneBindings(["sceneHeader", "surfaces", "materials"])}
${PARAMS_UNIFORM}
const NO_OWNER: u32 = 0xffffffffu;

@group(1) @binding(1) var<storage, read> ownerIds: array<u32>;
@group(1) @binding(2) var<storage, read_write> outCoverage: array<u32>;
@group(1) @binding(3) var<storage, read_write> outMaterialId: array<u32>;
${COMPOSE_MAIN_ENTRY}${COMPOSE_TEXEL_GUARD}
  let owner = ownerIds[g];
  outCoverage[g] = select(0u, 1u, owner != NO_OWNER);
  if (owner != NO_OWNER) {
    let matIndex = surfaces[owner].materialIndex;
    if (matIndex < sceneHeader.materialCount) {
      outMaterialId[g] = select(matIndex, NO_OWNER, materials[matIndex].flags != 0u);
    } else {
      outMaterialId[g] = NO_OWNER;
    }
  } else {
    outMaterialId[g] = NO_OWNER;
  }
}
`;

import { WGSL_SCENE_BASE } from "./wgsl";

/**
 * #27 shadow-pass WGSL shader — the GPU-resident hard shadow visibility stage.
 *
 * This is a SELF-CONTAINED compute module (one invocation per render texel)
 * that consumes the #25 allocations DIRECTLY — the full visible height
 * field (binding 1), the caster-only height field (binding 2), the full
 * object-id field (binding 3) and the uploaded ABI surface records
 * (binding 4, used ONLY to resolve `receivesShadow` from the SurfaceRecord
 * flags) — plus a small uniform (binding 0), and writes one tightly packed
 * f32 visibility scalar per texel (binding 5): `1.0` lit, `0.0` occluded.
 * No height/ownership/visibility readback exists anywhere in production
 * code; the march itself never samples an out-of-range storage element.
 *
 * ## Parity with the CPU reference (docs/reports/PARITY_POLICY.md)
 *
 * The CPU oracle is the SEMANTIC reference: this pass must implement the
 * same algorithm and formulas. The notes below on operation order and f32
 * forming describe how the current shader is written — today its output
 * matches the oracle exactly — but that is an observed property, not a
 * requirement: a future change only has to keep the visibility inside the
 * parity policy (hard: exact except budgeted 0<->1 flips on boundary
 * texels; soft: within 1/64 except budgeted boundary texels).
 *
 * ## Fixed #17/#18 CPU semantics mirrored here (the oracle is
 * `packages/renderer/src/shadow.ts`)
 *
 * For a receiver texel at DPR `dpr`, the logical scene position is
 * `P = ((tx + 0.5) / dpr, (ty + 0.5) / dpr, Hfull(P.xy))`. The march
 * follows the NORMALIZED directional light (direction points FROM the
 * receiver TOWARD the light):
 *
 *     for k = 1 .. stepCount:                     (t = f32(k) * stepSize)
 *         sampleXY = P.xy + light.xy * t
 *         rayZ     = f32(P.z + light.z * t)
 *         stop lit if sampleXY leaves the pixel-center rectangle
 *         stop lit if rayZ > maxCasterHeight + bias
 *         occluded if f32(Hcaster(sampleXY)) > f32(rayZ + bias)
 *
 * - `Hfull` (binding 1) supplies the receiver z (f32, never re-rounded).
 * - `Hcaster` (binding 2) is the separately composed caster-only height
 *   field (#27 caster-height pass); a non-casting top surface must never
 *   hide a lower casting surface, so occlusion samples THIS field, never
 *   the full-field owner at a ray sample.
 * - Receiver ownership comes from the #25 object-id field: `NO_OWNER` (the
 *   base plane) RECEIVES shadows; a valid owner with the ABI
 *   `FLAG_RECEIVES_SHADOW` bit clear returns `1.0` before marching; an
 *   invalid owner (never emitted by valid #25 output) follows the CPU
 *   defensive behavior and is treated as receiving.
 * - When the scene has NO casting surface (`hasCasters == 0`) every
 *   invocation returns `1.0` without marching; empty space along a ray is
 *   sampled normally.
 * - Bilinear sampling matches the CPU oracle's DPR-aware conversion:
 *   logical scene position -> render-field interpolation coordinates use
 *   the same center convention, `fx = sx * dpr - 0.5` (the receiver's own
 *   texel maps back to `fx = tx` exactly). Render texel centers are the
 *   samples, interpolation is row-major, and the four lookup indices
 *   replicate the edge (`clamp`), so no wrap and no out-of-bounds element
 *   is ever touched. The march checks the inclusive pixel-center rectangle
 *   in LOGICAL scene units — from the first texel center `0.5 / dpr` to
 *   the LAST texel center `(extent - 0.5) / dpr` on each axis — BEFORE
 *   sampling.
 * - The strict comparison is preserved: an occluder blocks only when its
 *   f32 sampled height is GREATER THAN `f32(rayZ + bias)`; equality is
 *   lit. Operation order mirrors the CPU oracle: `rayZ` is formed in f32
 *   exactly like `Math.fround(rz0 + lz * t)` with f32 `t` (the host keeps
 *   `t = f32(k) * stepSize`, so power-of-two steps stay exact).
 * - Termination: `stepCount = floor(maxDistance / stepSize)` is computed
 *   and bounded on the HOST (`MAX_SHADOW_STEP_COUNT`); the shader iterates
 *   an INTEGER step index, so the u32 loop always terminates even when a
 *   (positive, accepted) subnormal stepSize makes `t` round to a constant
 *   — a value whose f32 rounds to zero is rejected by the host sanitizer
 *   and can never appear here.
 * - #48 ray-bound clipping: projected XY coordinates are monotone along a
 *   ray, and an upward ray's historical f32 `rayZ` series is monotone too.
 *   The last reachable integer step is found with one exact combined-prefix
 *   binary search using those same f32 expressions. Non-rising rays perform
 *   the historical step-1 height check, then search only the XY prefix. No
 *   analytic ratio or magic safety margin is used, so no valid sample is
 *   skipped and the per-step bounds branch is removed from the normal path.
 * - #48 empty-space culling: the host packs the union of casting-surface
 *   footprint AABBs into the otherwise-unused w lanes of the first four
 *   sample-direction vec4s. Outside that union (with a conservative
 *   two-texel interpolation pad), the caster field is zero and its four
 *   storage reads are skipped whenever the zero base plane cannot satisfy the
 *   strict comparison.
 * - #57 retained dynamic-light clipping: when a rising ray's first
 *   threshold already reaches the host-derived caster-height maximum, the
 *   ray is proven lit immediately. Otherwise the same historical discrete
 *   coordinate expression locates the first and last steps intersecting the
 *   padded caster union AABB, so known-zero prefixes and suffixes execute no
 *   march iterations while sample positions and the strict comparison stay
 *   unchanged.
 * - Tile empty-space skipping: a separate build entry point
 *   (`SHADOW_TILE_MAX_WGSL`, dispatched in the SAME compute pass right
 *   before the march on every frame, band frames included) reduces the
 *   caster field to one conservative upper bound per
 *   `SHADOW_TILE_SIZE`-square texel tile (`casterTileMax`, binding 6). A
 *   rising ray whose historical threshold already reaches the bound of the
 *   tile holding its bilinear base texel cannot be occluded by any sample
 *   whose base texel stays within that tile widened by one texel, so those
 *   steps are proven lit without reading the height field. See
 *   `tileSkipLastStep` for the exact discrete rule; sampled steps keep the
 *   historical expressions and the strict comparison.
 *
 * ## Conservative early-exit bound (host-derived, no readback)
 *
 * `maxCasterHeight = max(elevation + thickness)` over the CASTING ABI
 * surface records is computed on the host from the already CPU-resident,
 * validated scene bytes — never by scanning the GPU height field. It is an
 * upper bound on every f32 sample of the caster field (flat tops equal
 * `f32(elevation + thickness)`, bevels/SDF edges are lower), so
 * `rayZ > maxCasterHeight + bias` cannot remove a blocker: it only stops
 * the march once no sample can possibly exceed `rayZ + bias`.
 *
 * ## Pass bindings (group 0, owned by `ShadowPass`)
 *
 * | binding | type   | meaning                                        |
 * |---------|--------|------------------------------------------------|
 * | 0       | uniform| ShadowPassParams (2144 bytes)                 |
 * | 1       | storage| inHeight: array<f32> (#25 full height,         |
 * |         |        | read-only, bound DIRECTLY, never copied)       |
 * | 2       | storage| inCasterHeight: array<f32> (#27 caster height, |
 * |         |        | read-only, bound DIRECTLY, never copied)       |
 * | 3       | storage| objectId: array<u32> (#25 object-id, read-only)|
 * | 4       | storage| surfaces: array<SurfaceRecord> (uploaded ABI   |
 * |         |        | records, read-only, receivesShadow only)       |
 * | 5       | storage| outVisibility: array<f32> (read_write)         |
 * | 6       | storage| casterTileMax: array<f32> (pass-owned, read-   |
 * |         |        | only here; written by the tile build entry)    |
 *
 * The tile build module (`SHADOW_TILE_MAX_WGSL`) has its own group 0:
 * binding 0 the same ShadowPassParams uniform (only width/height are
 * read), binding 1 `inCasterHeight` (read-only) and binding 2
 * `casterTileMax` (read_write) — two storage bindings.
 *
 * ## ShadowPassParams — 2144 bytes, align 16, little-endian host packing
 *
 * | offset | size | field            | meaning                               |
 * |--------|------|------------------|---------------------------------------|
 * | 0      | 4    | dpr (f32)        | render DPR (scene units per texel)    |
 * | 4      | 12   | _pad0..2 (f32)   | 0 (vec4 alignment)                    |
 * | 16     | 16   | lightDirection   | vec4 (x, y, z, 0), normalized light   |
 * |        |      | (vec4<f32>)      | from receiver toward the light        |
 * | 32     | 4    | stepSize (f32)   | march step in scene units (> 0)       |
 * | 36     | 4    | bias (f32)       | self-shadow acne bias (>= 0)          |
 * | 40     | 4    | maxDistance (f32)| maximum march distance                |
 * | 44     | 4    | maxCasterHeight  | host-derived caster-top bound (f32)   |
 * |        |      | (f32)            |                                       |
 * | 48     | 4    | width (u32)      | render width (texels)                 |
 * | 52     | 4    | height (u32)     | render height (texels)                |
 * | 56     | 4    | workgroupSize    | documented dispatch workgroup size    |
 * |        |      | (u32)            |                                       |
 * | 60     | 4    | surfaceCount     | header surface count (u32)            |
 * |        |      | (u32)            |                                       |
 * | 64     | 4    | stepCount (u32)  | floor(maxDistance / stepSize),        |
 * |        |      |                  | <= MAX_SHADOW_STEP_COUNT              |
 * | 68     | 4    | hasCasters (u32) | 1 when any surface has FLAG_CASTS_    |
 * |        |      |                  | SHADOW (early exit 1.0 when 0)        |
 * | 72     | 4    | yOffset (u32)    | #32 region dispatch texel offset      |
 * |        |      |                  | (0 = full frame; the shader indexes   |
 * |        |      |                  | `g = gid.x + yOffset`)               |
 * | 76     | 4    | regionEnd (u32)  | #32 exclusive texel end of the        |
 * |        |      |                  | dispatched region (0 = full-frame     |
 * |        |      |                  | sentinel — a band may legitimately    |
 * |        |      |                  | start at y0 = 0, so the region is     |
 * |        |      |                  | signaled by regionEnd alone; the      |
 * |        |      |                  | shader guards `regionEnd != 0 &&      |
 * |        |      |                  | g >= regionEnd`, so dispatch padding  |
 * |        |      |                  | never writes a retained texel)        |
 * | 80     | 4    | angularRadius    | #41 light angular radius in radians   |
 * |        |      | (f32)            | (0 = hard path)                       |
 * | 84     | 4    | sampleCount (u32)| #41 area-light samples (1 = hard path)|
 * | 88     | 4    | decimation (u32) | output raster decimation: 1 = one     |
 * |        |      |                  | output texel per render texel, 2 =    |
 * |        |      |                  | half-resolution soft raster (output   |
 * |        |      |                  | texel (ox, oy) marches render texel   |
 * |        |      |                  | (2ox, 2oy))                           |
 * | 92     | 4    | outWidth (u32)   | output raster width                   |
 * |        |      |                  | = ceil(width / decimation); the       |
 * |        |      |                  | output height is ceil(height /        |
 * |        |      |                  | decimation), derived in the shader    |
 * | 96..   | 2048 | sampleDirs       | #43 KERNEL_VARIANTS x MAX_SAMPLES     |
 * |        |      | (array<vec4<f32>>,| packed cone directions; variant v's   |
 * |        |      | 128 entries)     | sample s lives at index v*16 + s.     |
 * |        |      |                  | The w lanes of entries 0..3 carry the |
 * |        |      |                  | conservative caster AABB (minX, minY,  |
 * |        |      |                  | maxX, maxY); direction code reads xyz. |
 *
 * `width`/`height` are host-validated (positive integers, u32-bounded
 * texel count, byte-length-consistent with every bound field), so the
 * shader's `params.width * params.height` product and every row/texel
 * index can never overflow u32 or sample out of a buffer. All offsets are
 * pinned by `shadow-pass.ts` (host) and by the Node contract tests.
 *
 * ## Output layout
 *
 * One tightly packed row-major scalar f32 per OUTPUT texel —
 * `4 * outWidth * outHeight` logical bytes; output texel `(ox, oy)` lives at
 * array index `oy * outWidth + ox` and holds the visibility of render texel
 * `(ox * decimation, oy * decimation)`. With decimation 1 this is the
 * historical render-extent field. `yOffset`/`regionEnd` index OUTPUT texels.
 * Every input (heights, ownership, kernel variant, bilinear sampling, bounds,
 * tile bounds) stays in RENDER texels, so a decimated texel's value is
 * exactly the full-resolution value of its render texel. Production usage is
 * `STORAGE | COPY_SRC | COPY_DST`, never mapped.
 */

/** Dispatch workgroup size for the shadow pass (documented, injected into WGSL). */
export const SHADOW_WORKGROUP_SIZE = 64;

/**
 * #41 maximum area-light sample count: the params uniform carries a fixed
 * `array<vec4<f32>, SHADOW_MAX_SAMPLES>` of host-computed cone directions
 * per KERNEL VARIANT after the scalar fields.
 */
export const SHADOW_MAX_SAMPLES = 16;

/**
 * #43 deterministic kernel-variant count (mirrors
 * `SHADOW_KERNEL_VARIANTS` in `shadow-sampling.ts`): the uniform packs this
 * many full direction arrays and every texel selects one through the
 * `kernelVariant(tx, ty)` integer hash below, decorrelating neighboring
 * texels' sampling error while both backends trace byte-identical f32
 * directions.
 */
export const SHADOW_KERNEL_VARIANTS = 8;

/**
 * ShadowPassParams uniform byte length: 96 bytes of scalars/padding (16-byte
 * aligned) plus SHADOW_KERNEL_VARIANTS * 16 packed vec4 sample directions =
 * 96 + 8 * 256 = 2144 bytes. The first four direction w lanes are reused for
 * the #48 caster AABB hint; xyz direction values remain byte-identical.
 */
export const SHADOW_PARAMS_BYTE_LENGTH = 96 + SHADOW_KERNEL_VARIANTS * SHADOW_MAX_SAMPLES * 16;

/** Logical output bytes per render texel: one tightly packed f32 scalar. */
export const SHADOW_OUTPUT_BYTES_PER_TEXEL = 4;

/**
 * Hard termination cap for the in-shader march: `stepCount =
 * floor(maxDistance / stepSize)` must be <= this after sanitization, so the
 * u32 loop terminates on every device. 2^24 steps is far beyond any
 * practical march and still trivially terminates.
 */
export const MAX_SHADOW_STEP_COUNT = 1 << 24;

/**
 * Side of one square caster-height tile in render texels (the single knob
 * for the march's empty-space skip). Any positive value is correct; it only
 * trades how far one skip jumps against how tightly a tile bounds the
 * casters. Measured on Apple Metal (Chrome) with the sundial rough's pegs
 * (heights up to 56) under its low light, 8 samples, 2560x1600 texels:
 * shadow 149 ms without the skip, 53 / 31 / 21 ms with 8 / 16 / 32.
 */
export const SHADOW_TILE_SIZE = 32;

/**
 * Texels each tile bound is widened by on every side (clamped to the
 * field). `sampleCasterHeight` reads its base texel x0 and x0 + 1; the
 * skip accepts base texels up to one texel outside the tile, so the four
 * bilinear taps of every skipped step stay within two texels of the tile.
 */
export const SHADOW_TILE_PAD = 2;

/** Workgroup size of the tile build entry point (one invocation per tile). */
export const SHADOW_TILE_WORKGROUP_SIZE = 64;

/** Tiles per axis for one render extent (ceil division; extent >= 1). */
export function shadowTileCount(extent: number): number {
  return Math.floor((extent - 1) / SHADOW_TILE_SIZE) + 1;
}

const SHADOW_PARAMS_STRUCT_WGSL = /* wgsl */ `
// #27/#41/#48 shadow pass params (2144 bytes, align 16; offsets pinned by
// shadow-pass.ts)
struct ShadowPassParams {
  dpr: f32,             //  0 render DPR (scene units per render texel)
  _pad0: f32,           //  4
  _pad1: f32,           //  8
  _pad2: f32,           // 12
  lightDirection: vec4<f32>, // 16 (x, y, z, 0) normalized, toward the light
  stepSize: f32,        // 32 march step in scene units (> 0)
  bias: f32,            // 36 self-shadow acne bias (>= 0)
  maxDistance: f32,     // 40 maximum march distance
  maxCasterHeight: f32, // 44 host-derived caster-top bound (f32)
  width: u32,           // 48 render width (texels)
  height: u32,          // 52 render height (texels)
  workgroupSize: u32,   // 56 documented dispatch workgroup size
  surfaceCount: u32,    // 60 header surface count
  stepCount: u32,       // 64 floor(maxDistance / stepSize), capped
  hasCasters: u32,      // 68 1 when any surface casts (early exit when 0)
  yOffset: u32,         // 72 #32 region dispatch texel offset (0 = full frame)
  regionEnd: u32,       // 76 #32 exclusive region end (== texelCount full)
  angularRadius: f32,   // 80 #41 light angular radius in radians (0 = hard)
  sampleCount: u32,     // 84 #41 area-light samples (1 = hard path)
  decimation: u32,      // 88 output raster decimation (1 full, 2 half)
  outWidth: u32,        // 92 output raster width = ceil(width / decimation)
  // #43 host-computed cone directions around lightDirection for EVERY kernel
  // variant (identical f32 components to the CPU oracle's per-variant
  // arrays; variant v's sample s lives at index v * SHADOW_MAX_SAMPLES + s).
  // Unused xyz entries are zero-filled and never read because sampleCount
  // bounds the loop and variant < SHADOW_KERNEL_VARIANTS. The w lanes of the
  // first four entries carry the #48 caster AABB hint (minX, minY, maxX,
  // maxY); all direction reads intentionally consume xyz only.
  sampleDirs: array<vec4<f32>, ${SHADOW_KERNEL_VARIANTS * SHADOW_MAX_SAMPLES}>, // 96..
}                       // size ${SHADOW_PARAMS_BYTE_LENGTH}, align 16
`;

/**
 * Upper-bound slack added to each tile's maximum (see the derivation in
 * SHADOW_TILE_MAX_WGSL). Kept as WGSL hex literals so the values are exact.
 */
const TILE_MAX_RELATIVE_SLACK_WGSL = "0x1p-16f";
const TILE_MAX_ABSOLUTE_SLACK_WGSL = "0x1p-100f";

/**
 * Caster-height tile bound build (one invocation per tile, grid-stride so
 * the dispatch always fits `maxComputeWorkgroupsPerDimension`).
 *
 * `casterTileMax[tile] = V + (M * 2^-16 + 2^-100)` where, over the tile
 * widened by SHADOW_TILE_PAD texels and clamped to the field, `V` is the
 * largest caster value and `M` the largest magnitude. NaN texels are
 * ignored by both reductions (explicit `>` comparisons, never `max`, whose
 * NaN behavior is implementation-defined): a NaN tap makes the bilinear
 * sample NaN, which never satisfies `sample > threshold`.
 *
 * Why the slack bounds `sampleCasterHeight` (u = 2^-24, one f32 rounding).
 * Let the four taps lie in [-M, M] with maximum V. `tx`/`ty` are exact
 * (`fx - floor(fx)` is exact in f32) and lie in [0, 1).
 *   top = a + (b - a) * tx, rounded per operation:
 *     fl(b - a)   adds at most u|b - a|        <= 2Mu
 *     fl(d * tx)  adds at most u|d|            <= 2Mu(1 + u)
 *     fl(a + p)   adds at most u|a + p|        <= Mu(1 + 5u)
 *   The exact convex combination is <= V, so top <= V + 5.01Mu and
 *   |top| <= M(1 + 5.01u); a fused multiply-add only removes a rounding
 *   (<= V + 3.01Mu). `bottom` obeys the same bound, and the final lerp of
 *   top/bottom adds at most another 5.01 * M(1 + 5.01u) * u, so
 *     sampleCasterHeight <= V + 10.1 Mu  (< V + M * 2^-20).
 * The slack M * 2^-16 (256 Mu) covers that bound 25 times over, including
 * the two roundings of the slack sum and of `V + slack` (each <= u of a
 * value <= 2M). The absolute 2^-100 term covers subnormal operands and
 * flush-to-zero devices (each of the at most 8 operations then moves a
 * value by < 2^-125). Infinite taps make M infinite, so the bound becomes
 * +inf (or NaN), which never permits a skip. Overestimating only skips
 * fewer steps; it never changes a result.
 */
export const SHADOW_TILE_MAX_WGSL = /* wgsl */ `
${SHADOW_PARAMS_STRUCT_WGSL}
const SHADOW_TILE_SIZE: u32 = ${SHADOW_TILE_SIZE}u;
const SHADOW_TILE_PAD: u32 = ${SHADOW_TILE_PAD}u;
const SHADOW_TILE_WORKGROUP_SIZE: u32 = ${SHADOW_TILE_WORKGROUP_SIZE}u;
const LOWEST_F32: f32 = -0x1.fffffep+127f;

@group(0) @binding(0) var<uniform> params: ShadowPassParams;
@group(0) @binding(1) var<storage, read> inCasterHeight: array<f32>;
@group(0) @binding(2) var<storage, read_write> casterTileMax: array<f32>;

@compute @workgroup_size(SHADOW_TILE_WORKGROUP_SIZE)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) workgroups: vec3<u32>,
) {
  // (extent - 1) / S + 1 is the overflow-free ceil division (extent >= 1).
  let tilesX = (params.width - 1u) / SHADOW_TILE_SIZE + 1u;
  let tilesY = (params.height - 1u) / SHADOW_TILE_SIZE + 1u;
  let tileCount = tilesX * tilesY;
  let stride = workgroups.x * SHADOW_TILE_WORKGROUP_SIZE;
  for (var tile = gid.x; tile < tileCount; tile += stride) {
    let originX = (tile % tilesX) * SHADOW_TILE_SIZE;
    let originY = (tile / tilesX) * SHADOW_TILE_SIZE;
    // Widened, edge-clamped tile rectangle (inclusive), written without
    // any u32 overflow even for extents near the u32 limit.
    let xLo = originX - min(originX, SHADOW_TILE_PAD);
    let yLo = originY - min(originY, SHADOW_TILE_PAD);
    let xHi = originX + min(SHADOW_TILE_SIZE - 1u + SHADOW_TILE_PAD, params.width - 1u - originX);
    let yHi = originY + min(SHADOW_TILE_SIZE - 1u + SHADOW_TILE_PAD, params.height - 1u - originY);
    var highest = LOWEST_F32;
    var magnitude = 0.0;
    for (var y = yLo; y <= yHi; y += 1u) {
      let row = y * params.width;
      for (var x = xLo; x <= xHi; x += 1u) {
        let value = inCasterHeight[row + x];
        if (value > highest) {
          highest = value;
        }
        let size = abs(value);
        if (size > magnitude) {
          magnitude = size;
        }
      }
    }
    let slack = magnitude * ${TILE_MAX_RELATIVE_SLACK_WGSL} + ${TILE_MAX_ABSOLUTE_SLACK_WGSL};
    casterTileMax[tile] = highest + slack;
  }
}
`;

export const SHADOW_PASS_WGSL = /* wgsl */ `
${WGSL_SCENE_BASE}
${SHADOW_PARAMS_STRUCT_WGSL}
const SHADOW_WORKGROUP_SIZE: u32 = ${SHADOW_WORKGROUP_SIZE}u;
const SHADOW_TILE_SIZE: u32 = ${SHADOW_TILE_SIZE}u;
const SHADOW_MAX_SAMPLES: u32 = ${SHADOW_MAX_SAMPLES}u;
// #43 must mirror SHADOW_KERNEL_VARIANTS in shadow-sampling.ts exactly.
const SHADOW_KERNEL_VARIANTS: u32 = ${SHADOW_KERNEL_VARIANTS}u;
const NO_OWNER: u32 = 0xffffffffu;
// ABI SurfaceRecord flags (offset 28): bit0 castsShadow, bit1 receivesShadow
const FLAG_RECEIVES_SHADOW: u32 = 0x2u;

@group(0) @binding(0) var<uniform> params: ShadowPassParams;
// #25 full visible height field (read-only storage, bound DIRECTLY).
@group(0) @binding(1) var<storage, read> inHeight: array<f32>;
// #27 caster-only height field (read-only storage, bound DIRECTLY).
@group(0) @binding(2) var<storage, read> inCasterHeight: array<f32>;
// #25 object-id field (u32 ABI surface index or NO_OWNER).
@group(0) @binding(3) var<storage, read> objectId: array<u32>;
// Uploaded ABI surface records (read-only; only flags are consulted).
@group(0) @binding(4) var<storage, read> surfaces: array<SurfaceRecord>;
// Tightly packed row-major f32 visibility scalar per texel.
@group(0) @binding(5) var<storage, read_write> outVisibility: array<f32>;
// Conservative per-tile caster-height upper bounds, rebuilt by
// SHADOW_TILE_MAX_WGSL in the same compute pass right before this dispatch.
@group(0) @binding(6) var<storage, read> casterTileMax: array<f32>;

// Bilinear sample of the caster height field at a CONTINUOUS LOGICAL scene
// position, mirroring the CPU oracle's DPR-aware conversion (shadow.ts):
// logical -> render-field interpolation coordinates use the same center
// convention, fx = sx * dpr - 0.5 (at dpr 1 this is exactly sx - 0.5).
// Render texel centers are the samples, interpolation is row-major, and the
// four lookup indices replicate the edge (clamp) — no wrap, no out-of-bounds
// element.
fn sampleCasterHeight(sx: f32, sy: f32) -> f32 {
  let fx = clamp(sx * params.dpr - 0.5, 0.0, f32(params.width - 1u));
  let fy = clamp(sy * params.dpr - 0.5, 0.0, f32(params.height - 1u));
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, params.width - 1u);
  let y1 = min(y0 + 1u, params.height - 1u);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let row0 = y0 * params.width;
  let row1 = y1 * params.width;
  let v00 = inCasterHeight[row0 + x0];
  let v10 = inCasterHeight[row0 + x1];
  let v01 = inCasterHeight[row1 + x0];
  let v11 = inCasterHeight[row1 + x1];
  let top = v00 + (v10 - v00) * tx;
  let bottom = v01 + (v11 - v01) * tx;
  return top + (bottom - top) * ty;
}

// The predicates deliberately use the exact arithmetic from the historical
// march.  For a fixed direction, t = f32(k) * stepSize is monotone and each
// projected coordinate is monotone as well, so the set of in-bounds integer
// steps is a prefix.  The height predicate below uses the very same
// rayZ = rz0 + dz * (f32(k) * stepSize) expression as the historical loop;
// it never substitutes an analytic ratio or a rounded safety margin.
fn rayInBoundsAtStep(px: f32, py: f32, dx: f32, dy: f32, stepIndex: u32) -> bool {
  let t = f32(stepIndex) * params.stepSize;
  let sx = px + dx * t;
  let sy = py + dy * t;
  return !(sx < 0.5 / params.dpr || sx > (f32(params.width) - 0.5) / params.dpr ||
      sy < 0.5 / params.dpr || sy > (f32(params.height) - 0.5) / params.dpr);
}

// Historical ray-Z arithmetic, shared by the prefix predicate and the
// eventual march.  Keeping this as one expression is correctness by
// construction for non-dyadic step sizes and all f32 rounding boundaries.
fn rayZAtStep(rz0: f32, dz: f32, stepIndex: u32) -> f32 {
  let t = f32(stepIndex) * params.stepSize;
  return rz0 + dz * t;
}

// Exact discrete interval whose historical sample coordinates overlap one
// axis of the conservative caster AABB. The projected coordinate is monotone
// for a fixed ray, so two lower/upper-bound searches replace potentially
// hundreds of per-step empty-space iterations without changing any sampled
// coordinate or comparison. An empty interval is encoded as (1, 0).
fn casterAxisStepInterval(
  origin: f32,
  delta: f32,
  axisMin: f32,
  axisMax: f32,
  limit: u32,
) -> vec2<u32> {
  if (limit == 0u) {
    return vec2<u32>(1u, 0u);
  }
  let atFirst = origin + delta * (f32(1u) * params.stepSize);
  let atLast = origin + delta * (f32(limit) * params.stepSize);
  if (delta == 0.0) {
    return select(vec2<u32>(1u, 0u), vec2<u32>(1u, limit), origin >= axisMin && origin <= axisMax);
  }
  if ((delta > 0.0 && (atLast < axisMin || atFirst > axisMax)) ||
      (delta < 0.0 && (atLast > axisMax || atFirst < axisMin))) {
    return vec2<u32>(1u, 0u);
  }

  var first = 1u;
  if ((delta > 0.0 && atFirst < axisMin) || (delta < 0.0 && atFirst > axisMax)) {
    var lo = 1u;
    var hi = limit;
    while (lo < hi) {
      let mid = (lo + hi) >> 1u;
      let coordinate = origin + delta * (f32(mid) * params.stepSize);
      if ((delta > 0.0 && coordinate >= axisMin) ||
          (delta < 0.0 && coordinate <= axisMax)) {
        hi = mid;
      } else {
        lo = mid + 1u;
      }
    }
    first = lo;
  }
  let firstCoordinate = origin + delta * (f32(first) * params.stepSize);
  if (firstCoordinate < axisMin || firstCoordinate > axisMax) {
    return vec2<u32>(1u, 0u);
  }

  var last = limit;
  if ((delta > 0.0 && atLast > axisMax) || (delta < 0.0 && atLast < axisMin)) {
    var lo = first;
    var hi = limit;
    while (lo < hi) {
      let mid = (lo + hi + 1u) >> 1u;
      let coordinate = origin + delta * (f32(mid) * params.stepSize);
      if ((delta > 0.0 && coordinate <= axisMax) ||
          (delta < 0.0 && coordinate >= axisMin)) {
        lo = mid;
      } else {
        hi = mid - 1u;
      }
    }
    last = lo;
  }
  let lastCoordinate = origin + delta * (f32(last) * params.stepSize);
  if (lastCoordinate < axisMin || lastCoordinate > axisMax) {
    return vec2<u32>(1u, 0u);
  }
  return vec2<u32>(first, last);
}

// Return the largest march index whose historical step can be reached before
// either the inclusive XY scene bound or the max-caster-height break.  For
// dz > 0 the combined predicate is a monotone prefix.  For dz <= 0, height
// can only stay level/fall, so the historical step-1 check is sufficient; a
// failed step 1 returns zero and a passing step 1 leaves only the XY prefix.
// stepCount is host-capped, so the integer search always terminates.
fn rayBoundsStepLimit(px: f32, py: f32, dx: f32, dy: f32, searchLimit: u32) -> u32 {
  let limit = searchLimit;
  if (limit == 0u || (dx == 0.0 && dy == 0.0)) {
    return limit;
  }
  if (rayInBoundsAtStep(px, py, dx, dy, limit)) {
    return limit;
  }
  var lo = 0u;
  var hi = limit;
  while (lo < hi) {
    let mid = (lo + hi + 1u) >> 1u;
    if (rayInBoundsAtStep(px, py, dx, dy, mid)) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  return lo;
}

fn rayPrefixStepLimit(
  px: f32,
  py: f32,
  rz0: f32,
  dx: f32,
  dy: f32,
  dz: f32,
) -> u32 {
  let limit = params.stepCount;
  if (limit == 0u) {
    return 0u;
  }
  let bound = params.maxCasterHeight + params.bias;
  if (dz <= 0.0) {
    // The historical loop checks XY before height.  Only an in-bounds step 1
    // can therefore expose a height break, and after it passes a non-rising
    // ray cannot cross the same upper bound on later steps.
    if (rayInBoundsAtStep(px, py, dx, dy, 1u) && rayZAtStep(rz0, dz, 1u) > bound) {
      return 0u;
    }
    return rayBoundsStepLimit(px, py, dx, dy, limit);
  }
  if (rayInBoundsAtStep(px, py, dx, dy, limit) && rayZAtStep(rz0, dz, limit) <= bound) {
    return limit;
  }
  var lo = 0u;
  var hi = limit;
  while (lo < hi) {
    let mid = (lo + hi + 1u) >> 1u;
    if (rayInBoundsAtStep(px, py, dx, dy, mid) && rayZAtStep(rz0, dz, mid) <= bound) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  return lo;
}

// Base texel (x0, y0) that sampleCasterHeight(sx, sy) interpolates from,
// written with the IDENTICAL expressions (same operations, same order, same
// clamp), so it names exactly the texel the sampled path would read. For a
// fixed ray it is monotone in the step index on each axis: t = f32(k) *
// stepSize, dx * t, px + dx * t, sx * dpr - 0.5, clamp and floor are each a
// monotone function of the previous value (one correctly rounded f32
// operation, or a monotone builtin).
fn casterBaseTexel(sx: f32, sy: f32) -> vec2<u32> {
  let fx = clamp(sx * params.dpr - 0.5, 0.0, f32(params.width - 1u));
  let fy = clamp(sy * params.dpr - 0.5, 0.0, f32(params.height - 1u));
  return vec2<u32>(u32(floor(fx)), u32(floor(fy)));
}

// Tile empty-space skip for a RISING ray (dz >= 0). The caller has proven
// step k = stepIndex lit because threshold(k) >= casterTileMax[tile], where
// tile holds the step's base texel. Returns the last step j >= k such that
// every step in [k, j] is proven lit by the same bound:
//
// - For dz >= 0, threshold(k) = (rz0 + dz * (f32(k) * stepSize)) + bias is
//   monotone non-decreasing in k (each operation is a monotone f32
//   function of k for a non-negative dz), so threshold(j) >= tile bound.
// - The base texel is monotone per axis (casterBaseTexel), so if both k and
//   j lie in the tile widened by one texel, every step between them does
//   too, and its four bilinear taps lie within SHADOW_TILE_PAD = 2 texels
//   of the tile, the region the bound covers (with the rounding slack).
//   Hence sampleCasterHeight(i) <= bound <= threshold(i) for all i in
//   [k, j]: the historical strict test (sample > threshold) fails there.
//
// The exit step is only ESTIMATED analytically (f32, any error is fine).
// One step is subtracted for safety, and the candidate is accepted only
// after its base texel, recomputed with the historical expressions, is
// confirmed inside the widened tile; otherwise only step k is skipped.
// stepLimit <= stepCount <= 2^24, so every step count below is exact in f32.
fn tileSkipLastStep(
  px: f32,
  py: f32,
  dx: f32,
  dy: f32,
  sx: f32,
  sy: f32,
  stepIndex: u32,
  stepLimit: u32,
  tile: vec2<u32>,
) -> u32 {
  if (stepIndex >= stepLimit) {
    return stepIndex;
  }
  let origin = tile * SHADOW_TILE_SIZE;
  let texelsPerStep = params.stepSize * params.dpr;
  let fx = sx * params.dpr - 0.5;
  let fy = sy * params.dpr - 0.5;
  // Steps until the sample would leave the tile, per axis (the ray stays
  // inside forever on an axis it does not move along).
  var exitSteps = f32(stepLimit - stepIndex + 1u);
  if (dx > 0.0) {
    exitSteps = min(exitSteps, ceil((f32(origin.x + SHADOW_TILE_SIZE) - fx) / (dx * texelsPerStep)));
  } else if (dx < 0.0) {
    exitSteps = min(exitSteps, ceil((fx - f32(origin.x)) / (-dx * texelsPerStep)));
  }
  if (dy > 0.0) {
    exitSteps = min(exitSteps, ceil((f32(origin.y + SHADOW_TILE_SIZE) - fy) / (dy * texelsPerStep)));
  } else if (dy < 0.0) {
    exitSteps = min(exitSteps, ceil((fy - f32(origin.y)) / (-dy * texelsPerStep)));
  }
  // At least two steps to the estimated exit, or nothing beyond k is
  // claimed (this also rejects a NaN estimate).
  if (!(exitSteps >= 2.0)) {
    return stepIndex;
  }
  let candidate = min(stepIndex + u32(exitSteps) - 1u, stepLimit);
  let candidateT = f32(candidate) * params.stepSize;
  let probe = casterBaseTexel(px + dx * candidateT, py + dy * candidateT);
  if (probe.x + 1u >= origin.x && probe.x <= origin.x + SHADOW_TILE_SIZE &&
      probe.y + 1u >= origin.y && probe.y <= origin.y + SHADOW_TILE_SIZE) {
    return candidate;
  }
  return stepIndex;
}

/**
 * One #17/#27/#41 height-field occlusion march along the explicit direction
 * (dx, dy, dz) from receiver P = (px, py, rz0). The single hard ray and
 * every #41 area-light cone sample run THIS loop, so the semantics (bounds,
 * f32-multiple march series, maxHeight early exit, strict f32 comparison)
 * are identical by construction. Passing params.lightDirection reproduces
 * the historical hard-shadow result exactly.
 */fn traceOccluded(px: f32, py: f32, rz0: f32, dx: f32, dy: f32, dz: f32) -> bool {
  // #57 light-only frames spend most of their time in this function. If the
  // very first rising-ray threshold already reaches the caster-height upper
  // bound, the strict sample-greater-than-threshold test can never succeed at
  // any later step.
  if (dz >= 0.0 && rayZAtStep(rz0, dz, 1u) + params.bias >= params.maxCasterHeight) {
    return false;
  }
  // Integer step index: the loop terminates on every device (stepCount is
  // host-capped), even when a positive subnormal stepSize makes t round to
  // a constant in f32.  The prefix search uses the historical f32 ray-Z
  // expression directly, so it cannot trim a valid height-boundary sample.
  var stepLimit = rayPrefixStepLimit(px, py, rz0, dx, dy, dz);
  let casterPad = 2.0 / params.dpr;
  let casterMinX = params.sampleDirs[0].w - casterPad;
  let casterMinY = params.sampleDirs[1].w - casterPad;
  let casterMaxX = params.sampleDirs[2].w + casterPad;
  let casterMaxY = params.sampleDirs[3].w + casterPad;
  var stepIndex = 1u;
  // Scene heights and the default bias are non-negative. For a rising ray,
  // that makes the zero base plane unable to occlude at every step. Clip the
  // loop to the exact discrete intersection with the caster union instead of
  // walking through known-empty space. Falling rays retain the historical
  // per-step guard because their threshold can cross below zero.
  let clipToCasters = dz >= 0.0 && rayZAtStep(rz0, dz, 1u) + params.bias >= 0.0;
  if (clipToCasters && stepLimit > 0u) {
    let xInterval = casterAxisStepInterval(px, dx, casterMinX, casterMaxX, stepLimit);
    let yInterval = casterAxisStepInterval(py, dy, casterMinY, casterMaxY, stepLimit);
    stepIndex = max(xInterval.x, yInterval.x);
    stepLimit = min(xInterval.y, yInterval.y);
  }
  let tilesX = (params.width - 1u) / SHADOW_TILE_SIZE + 1u;
  while (stepIndex <= stepLimit) {
    // Explicit f32-multiple march series (shared with the CPU oracle):
    // t = f32(stepIndex) * stepSize is the correctly-rounded f32 of the
    // exact integer multiple k * stepSize (f32(stepIndex) == k for every
    // k <= 2^24), so a NON-DYADIC step like 0.1 produces the EXACT same
    // series as the CPU's t = fround(k * stepSize) — no per-step f32
    // accumulation drift. stepCount == floor(maxDistance / stepSize) is the
    // host-derived iteration count, bounded by MAX_SHADOW_STEP_COUNT.
    let t = f32(stepIndex) * params.stepSize;
    let sx = px + dx * t;
    let sy = py + dy * t;
    let rayZ = rayZAtStep(rz0, dz, stepIndex);
    // Conservative host-derived bound: beyond maxCasterHeight + bias no
    // sample can exceed rayZ + bias, so this early exit cannot remove a
    // blocker (mirrors the CPU's maxHeight early exit).
    if (rayZ > params.maxCasterHeight + params.bias) {
      break;
    }
    let threshold = rayZ + params.bias;
    // Empty-space cull: outside the conservative caster union, the caster
    // field is exactly zero.  Keep the read for a negative threshold because
    // the zero base plane can then be a strict occluder.
    if (!clipToCasters &&
        !(sx >= casterMinX && sx <= casterMaxX && sy >= casterMinY && sy <= casterMaxY) &&
        threshold >= 0.0) {
      stepIndex += 1u;
      continue;
    }
    // Tile empty-space skip (rising rays only; a falling ray's threshold
    // is not monotone upward). When this step's threshold reaches the
    // conservative bound of the tile holding its base texel, the sample
    // cannot exceed the threshold, so the step is lit without any height
    // read, and so is every later step tileSkipLastStep proves. A NaN
    // threshold or bound fails the comparison and samples as before.
    if (dz >= 0.0) {
      let tile = casterBaseTexel(sx, sy) / SHADOW_TILE_SIZE;
      if (threshold >= casterTileMax[tile.y * tilesX + tile.x]) {
        stepIndex = tileSkipLastStep(px, py, dx, dy, sx, sy, stepIndex, stepLimit, tile) + 1u;
        continue;
      }
    }
    let sample = sampleCasterHeight(sx, sy);
    // Strict f32 comparison: blocks only when sample > f32(rayZ + bias);
    // equality is lit. Currently mirrors the CPU operation order (parity
    // policy: required only within tolerance).
    if (sample > threshold) {
      return true;
    }
    stepIndex += 1u;
  }
  return false;
}

// #43 deterministic per-texel kernel-variant selection — the EXACT integer
// hash mirrored from softKernelVariant() in shadow-sampling.ts
// (wrapping u32 multiply/xor/shift only; no transcendentals, no mutable
// state, identical semantics to JS Math.imul + >>> 0).
fn kernelVariant(tx: u32, ty: u32) -> u32 {
  var h = (u32(tx + 1u) * 0x9e3779b1u) ^ (u32(ty + 1u) * 0x85ebca77u);
  h = h ^ (h >> 15u);
  h = h * 0x2545f491u;
  h = h ^ (h >> 13u);
  return h % SHADOW_KERNEL_VARIANTS;
}

@compute @workgroup_size(SHADOW_WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // #32 region dispatch: yOffset (0 on a full frame) shifts the 1D texel
  // index into the dispatched band. The first guard is the historical
  // full-frame bound; the second uses regionEnd (0 = full-frame sentinel; a
  // band may legitimately start at y0 = 0, so the region is signaled by
  // regionEnd alone) to stop the tail workgroup's padded invocations, which
  // lie inside the buffer but past the band end, so they can never write a
  // retained texel outside the band.
  // g indexes the OUTPUT raster; with decimation 1 it is the render texel.
  let g = gid.x + params.yOffset;
  let outHeight = (params.height - 1u) / params.decimation + 1u;
  let texelCount = params.outWidth * outHeight;
  if (g >= texelCount) {
    return; // in-shader bounds guard
  }
  if (params.regionEnd != 0u && g >= params.regionEnd) {
    return; // #32 region-bound guard (padding-safe; never active on a full frame)
  }
  // Half-resolution soft raster: output texel (ox, oy) marches the render
  // texel (ox * decimation, oy * decimation) with every render-texel input
  // unchanged (receiver height, ownership, kernel variant), so its value is
  // exactly that texel's full-resolution value.
  let tx = (g % params.outWidth) * params.decimation;
  let ty = (g / params.outWidth) * params.decimation;
  let src = ty * params.width + tx;
  // Receiver rules (#17/#18/#27): NO_OWNER (base plane) RECEIVES shadows; a
  // valid owner whose FLAG_RECEIVES_SHADOW bit is clear returns 1.0 before
  // marching; an invalid owner follows the CPU defensive behavior and is
  // treated as receiving (the host validates owner < surfaceCount, so this
  // guard is defensive only).
  let owner = objectId[src];
  var receives = true;
  if (owner != NO_OWNER && owner < params.surfaceCount) {
    receives = (surfaces[owner].flags & FLAG_RECEIVES_SHADOW) != 0u;
  }
  if (!receives) {
    outVisibility[g] = 1.0;
    return;
  }
  // No casting surface: every invocation may return 1.0 without marching.
  if (params.hasCasters == 0u) {
    outVisibility[g] = 1.0;
    return;
  }
  let px = (f32(tx) + 0.5) / params.dpr;
  let py = (f32(ty) + 0.5) / params.dpr;
  let rz0 = inHeight[src];
  // #41 hard/soft selection: with a degenerate cone (angularRadius 0 or a
  // single sample) the historical single-ray path runs and writes exactly
  // {1.0, 0.0}; otherwise each cone sample direction marches the same loop
  // and the lit fraction becomes the continuous visibility scalar.
  if (params.angularRadius <= 0.0 || params.sampleCount <= 1u) {
    let occluded = traceOccluded(
      px,
      py,
      rz0,
      params.lightDirection.x,
      params.lightDirection.y,
      params.lightDirection.z,
    );
    outVisibility[g] = select(1.0, 0.0, occluded);
    return;
  }
  var visible = 0u;
  // #43: this texel marches ITS OWN deterministic kernel variant (the same
  // hash the CPU oracle evaluates), so neighboring texels decorrelate their
  // sampling error while every backend traces byte-identical f32 directions.
  let variantBase = kernelVariant(tx, ty) * SHADOW_MAX_SAMPLES;
  for (var s = 0u; s < params.sampleCount && s < SHADOW_MAX_SAMPLES; s += 1u) {
    let dir = params.sampleDirs[variantBase + s].xyz;
    if (!traceOccluded(px, py, rz0, dir.x, dir.y, dir.z)) {
      visible += 1u;
    }
  }
  // Dyadic sample counts make this quotient exactly representable, so the
  // value currently equals the CPU oracle's visible/samples exactly (parity
  // policy: within 1/64 off the boundary is what is required).
  outVisibility[g] = f32(visible) / f32(params.sampleCount);
}
`;

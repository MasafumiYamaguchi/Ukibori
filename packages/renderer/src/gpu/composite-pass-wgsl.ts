import { GRAIN_WGSL } from "./grain-wgsl";
import { LIGHTING_SHADE_WGSL, withLightingGrain } from "./lighting-pass-wgsl";
import { WGSL_SCENE_BASE } from "./wgsl";

/**
 * Phase 2-2 composite pass WGSL — lighting, the ambient-occlusion apply,
 * the emissive apply, the bloom vertical gather, the floor-shadow
 * composition and the presentation, fused into ONE fullscreen fragment
 * shader that writes the swapchain directly (no full-resolution color
 * buffer between the stages).
 *
 * The per-pixel arithmetic is the SAME chain the separate passes ran
 * (lighting-pass-wgsl.ts `shadeTexel`, finish-wgsl.ts AO apply / AA,
 * emissive-effects-wgsl.ts apply, emissive-bloom-pass.ts vertical,
 * presentation-pass-wgsl.ts), including the 8-bit quantization between the
 * stages: each stage still consumes the packed RGBA8 value the previous one
 * produced, only now in registers. The CPU reference (lighting.ts ->
 * finish.ts -> composite.ts / emissive-effects.ts) quantizes at the same
 * points, so the fused pass keeps the semantics of the CPU chain exactly.
 *
 * ## Phases (one shader module per variant)
 *
 * - `"full"` — every stage in one fragment shader -> swapchain.
 * - `"lit"` — anti-aliasing on, first pass: lighting + AO apply -> the packed
 *   RGBA8 value in an `r32uint` render target (exact integer storage, so the
 *   second pass reads the same bytes the old color buffer held).
 * - `"finish"` — anti-aliasing on, second pass: the edge-directed AA reads
 *   the `r32uint` texture neighborhood, then emissive / bloom / floor /
 *   presentation -> swapchain.
 *
 * The AA stays BEFORE the emissive apply and the floor-shadow composition
 * (the CPU order: applyFinish runs on the opaque lit color, then the
 * compositor), so the AA never blends the transparent floor or the bloom.
 *
 * ## Bindings (group 0; only the bindings a variant uses are declared and
 * laid out, so the fragment stage never exceeds the spec-minimum 8 storage
 * buffers: the worst case — full, non-grain, AO + emissive + bloom — binds
 * exactly 8)
 *
 * | binding | type            | meaning                                  |
 * |---------|-----------------|------------------------------------------|
 * | 0       | uniform         | CompositeParams (112 bytes)              |
 * | 1       | uniform         | sceneHeader: SceneHeader (128 bytes, the |
 * |         |                 | exact encoded header bytes)              |
 * | 2       | storage         | materials (MaterialRecord / ShadingRecord)|
 * | 3       | storage         | materialId (u32; grain: objectId)        |
 * | 4       | storage         | objectIdField (u32; non-grain only)      |
 * | 5       | storage         | inNormal (f32 xyz)                       |
 * | 6       | storage         | inVisibility (f32)                       |
 * | 7       | storage         | aoFactor (f32; AO on)                    |
 * | 8       | storage         | lightTerm (f32 xyz; emissive on)         |
 * | 9       | storage         | bloomH (vec4<f32>; bloom on)             |
 * | 10      | texture_2d<u32> | litTexture (r32uint; "finish" phase)     |
 *
 * ## CompositeParams — 112 bytes, align 16
 *
 * | offset | field                 | meaning                              |
 * |--------|-----------------------|--------------------------------------|
 * | 0      | ambient f32           | sanitized ambient (lighting)          |
 * | 4      | physicalBase u32      | 1 for an opaque physical floor        |
 * | 8      | dpr f32               | render DPR (bloom radius scale)       |
 * | 12     | pad u32               |                                      |
 * | 16     | basePlane vec4<f32>   | floor albedo rgb, w = enabled         |
 * | 32     | pointLight vec4<f32>  | position, w = enabled                 |
 * | 48     | shadowBytes vec4<u32> | shadow r, g, b bytes, alpha byte      |
 * | 64     | emissive vec4<f32>    | exposure (<= 65504), light intensity, |
 * |        |                       | bloom intensity, bloom radius         |
 * | 80     | emissiveShadow vec4   | shadow r/255, g/255, b/255,           |
 * |        |                       | round(alpha*255)/255                  |
 * | 96     | pad vec4<f32>         |                                      |
 */

export const COMPOSITE_PARAMS_BYTE_LENGTH = 112;

export type CompositePhase = "full" | "lit" | "finish";

export interface CompositeVariant {
  readonly phase: CompositePhase;
  /** R3 grain: per-surface ShadingRecord table, objectId in the materialId slot */
  readonly grain: boolean;
  /** ambient-occlusion factor applied (lighting phases) */
  readonly ao: boolean;
  /** emissive apply (output is precomposited) */
  readonly emissive: boolean;
  /** bloom vertical gather (requires emissive) */
  readonly bloom: boolean;
  /**
   * Phase 3-2 interactive tier: tap stride of the bloom vertical gather
   * (absent or 1 = every tap, the full-quality module).
   */
  readonly bloomStride?: number;
}

/** Binding numbers (stable across variants; unused ones are omitted). */
export const COMPOSITE_BINDING = {
  params: 0,
  header: 1,
  materials: 2,
  materialId: 3,
  objectId: 4,
  normal: 5,
  visibility: 6,
  aoFactor: 7,
  lightTerm: 8,
  bloomH: 9,
  litTexture: 10,
} as const;

export type CompositeBindingName = keyof typeof COMPOSITE_BINDING;

/** The bindings a variant declares (in binding order). */
export function compositeBindings(variant: CompositeVariant): CompositeBindingName[] {
  const lighting = variant.phase !== "finish";
  const presenting = variant.phase !== "lit";
  const names: CompositeBindingName[] = ["params", "header"];
  // materials: lighting, or the emissive base color
  if (lighting || variant.emissive) names.push("materials");
  // material id: lighting (non-grain: material index; grain: objectId), or
  // the emissive base color (non-grain) / ownership (grain)
  if (lighting || variant.emissive || (presenting && variant.grain)) names.push("materialId");
  // non-grain ownership for the presentation / emissive / bloom decisions
  if (presenting && !variant.grain) names.push("objectId");
  if (lighting) names.push("normal");
  // visibility: lighting (direct term) or the floor shadow
  names.push("visibility");
  if (lighting && variant.ao) names.push("aoFactor");
  if (presenting && variant.emissive) names.push("lightTerm");
  if (presenting && variant.bloom) names.push("bloomH");
  if (variant.phase === "finish") names.push("litTexture");
  return names;
}

/** Number of storage buffers a variant binds in the fragment stage. */
export function compositeStorageBufferCount(variant: CompositeVariant): number {
  return compositeBindings(variant).filter((name) => name !== "params" && name !== "header" && name !== "litTexture").length;
}

export function compositeVariantKey(variant: CompositeVariant): string {
  const stride = variant.bloom && (variant.bloomStride ?? 1) > 1 ? `s${variant.bloomStride}` : "";
  return `${variant.phase}:${variant.grain ? "g" : "p"}${variant.ao ? "a" : ""}${variant.emissive ? "e" : ""}${variant.bloom ? "b" : ""}${stride}`;
}

const DECLARATIONS: Record<CompositeBindingName, (grain: boolean) => string> = {
  params: () => "@group(0) @binding(0) var<uniform> params: CompositeParams;",
  header: () => "@group(0) @binding(1) var<uniform> sceneHeader: SceneHeader;",
  materials: (grain) => `@group(0) @binding(2) var<storage, read> materials: array<${grain ? "ShadingRecord" : "MaterialRecord"}>;`,
  materialId: () => "@group(0) @binding(3) var<storage, read> materialId: array<u32>;",
  objectId: () => "@group(0) @binding(4) var<storage, read> objectIdField: array<u32>;",
  normal: () => "@group(0) @binding(5) var<storage, read> inNormal: array<f32>;",
  visibility: () => "@group(0) @binding(6) var<storage, read> inVisibility: array<f32>;",
  aoFactor: () => "@group(0) @binding(7) var<storage, read> aoFactor: array<f32>;",
  lightTerm: () => "@group(0) @binding(8) var<storage, read> lightTerm: array<f32>;",
  bloomH: () => "@group(0) @binding(9) var<storage, read> bloomH: array<vec4<f32>>;",
  litTexture: () => "@group(0) @binding(10) var litTexture: texture_2d<u32>;",
};

const PARAMS_STRUCT = /* wgsl */ `
struct CompositeParams {
  ambient: f32,               //   0
  physicalBase: u32,          //   4
  dpr: f32,                   //   8
  _pad0: u32,                 //  12
  basePlane: vec4<f32>,       //  16
  pointLight: vec4<f32>,      //  32
  shadowBytes: vec4<u32>,     //  48
  emissive: vec4<f32>,        //  64 exposure, lightIntensity, bloomIntensity, bloomRadius
  emissiveShadow: vec4<f32>,  //  80 shadow rgb / 255, quantized shadow alpha
  _pad1: vec4<f32>,           //  96
}                             // 112
`;

/** finish-wgsl.ts FINISH_AO_APPLY_WGSL, per pixel on the packed value. */
const AO_APPLY = /* wgsl */ `
fn aoChannel(packed: u32, c: u32) -> f32 { return f32((packed >> (8u * c)) & 255u); }
fn aoDecode(byte: f32) -> f32 {
  let c = byte / 255.0;
  if (c <= 0.04045) { return c / 12.92; }
  return pow((c + 0.055) / 1.055, 2.4);
}
fn aoEncode(linear: f32) -> u32 {
  let c = clamp(linear, 0.0, 1.0);
  var e = c * 12.92;
  if (c > 0.0031308) { e = 1.055 * pow(c, 1.0 / 2.4) - 0.055; }
  return u32(floor(e * 255.0 + 0.5));
}
fn applyAo(packed: u32, ao: f32) -> u32 {
  if (ao == 1.0) { return packed; }
  return aoEncode(aoDecode(aoChannel(packed, 0u)) * ao)
    | (aoEncode(aoDecode(aoChannel(packed, 1u)) * ao) << 8u)
    | (aoEncode(aoDecode(aoChannel(packed, 2u)) * ao) << 16u)
    | (packed & 0xff000000u);
}
`;

/** finish-wgsl.ts FINISH_AA_WGSL over the r32uint lit texture. */
const AA = /* wgsl */ `
const AA_LUMA = vec3<f32>(0.299, 0.587, 0.114);
const AA_EDGE_MIN: f32 = 0.03125;
const AA_EDGE_RELATIVE: f32 = 0.125;
const AA_REDUCE_MIN: f32 = 0.0078125;
const AA_SPAN: f32 = 8.0;
fn aaChannel(packed: u32, c: u32) -> f32 { return f32((packed >> (8u * c)) & 255u); }
fn aaTexel(x: i32, y: i32) -> vec3<f32> {
  let cx = clamp(x, 0, i32(sceneHeader.renderWidth) - 1);
  let cy = clamp(y, 0, i32(sceneHeader.renderHeight) - 1);
  let packed = textureLoad(litTexture, vec2<i32>(cx, cy), 0).r;
  return vec3<f32>(aaChannel(packed, 0u), aaChannel(packed, 1u), aaChannel(packed, 2u));
}
fn aaLuma(rgb: vec3<f32>) -> f32 {
  return (rgb.r * AA_LUMA.r + rgb.g * AA_LUMA.g + rgb.b * AA_LUMA.b) / 255.0;
}
fn aaTap(at: vec2<f32>) -> vec3<f32> {
  let c = clamp(at, vec2<f32>(0.0), vec2<f32>(f32(sceneHeader.renderWidth - 1u), f32(sceneHeader.renderHeight - 1u)));
  let base = floor(c);
  let t = c - base;
  let x0 = i32(base.x);
  let y0 = i32(base.y);
  let top = aaTexel(x0, y0) + (aaTexel(x0 + 1, y0) - aaTexel(x0, y0)) * t.x;
  let bottom = aaTexel(x0, y0 + 1) + (aaTexel(x0 + 1, y0 + 1) - aaTexel(x0, y0 + 1)) * t.x;
  return top + (bottom - top) * t.y;
}
fn antialias(px: u32, py: u32) -> u32 {
  let x = i32(px);
  let y = i32(py);
  let nw = aaLuma(aaTexel(x - 1, y - 1));
  let ne = aaLuma(aaTexel(x + 1, y - 1));
  let sw = aaLuma(aaTexel(x - 1, y + 1));
  let se = aaLuma(aaTexel(x + 1, y + 1));
  let m = aaLuma(aaTexel(x, y));
  let lo = min(m, min(min(nw, ne), min(sw, se)));
  let hi = max(m, max(max(nw, ne), max(sw, se)));
  let packed = textureLoad(litTexture, vec2<i32>(x, y), 0).r;
  if (hi - lo < max(AA_EDGE_MIN, hi * AA_EDGE_RELATIVE)) {
    return packed;
  }
  var dir = vec2<f32>((sw + se) - (nw + ne), (nw + sw) - (ne + se));
  let reduce = max(((nw + ne) + (sw + se)) * 0.25 * AA_EDGE_RELATIVE, AA_REDUCE_MIN);
  let scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * scale, vec2<f32>(-AA_SPAN), vec2<f32>(AA_SPAN));
  let at = vec2<f32>(f32(px), f32(py));
  let inner = (aaTap(at + dir * (1.0 / 3.0 - 0.5)) + aaTap(at + dir * (2.0 / 3.0 - 0.5))) * 0.5;
  let outer = inner * 0.5 + (aaTap(at + dir * -0.5) + aaTap(at + dir * 0.5)) * 0.25;
  let lumaOuter = aaLuma(outer);
  var chosen = outer;
  if (lumaOuter < lo || lumaOuter > hi) { chosen = inner; }
  let bytes = vec3<u32>(clamp(floor(chosen + vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(255.0)));
  return bytes.r | (bytes.g << 8u) | (bytes.b << 16u) | (packed & 0xff000000u);
}
`;

/** emissive-effects-wgsl.ts / emissive-bloom-pass.ts transfer functions. */
const EMISSIVE_TRANSFER = /* wgsl */ `
fn emEncode(x: f32) -> f32 { let v = clamp(x, 0.0, 1.0); if (v <= 0.0031308) { return 12.92 * v; } return 1.055 * pow(v, 1.0 / 2.4) - 0.055; }
fn emDecode(v: f32) -> f32 { if (v <= 0.04045) { return v / 12.92; } return pow((v + 0.055) / 1.055, 2.4); }
fn emPack(rgb: vec3<f32>, alpha: f32) -> u32 {
  let bytes = vec4<u32>(floor(clamp(vec4<f32>(rgb, alpha), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + vec4<f32>(0.5)));
  return bytes.r | (bytes.g << 8u) | (bytes.b << 16u) | (bytes.a << 24u);
}
`;

function emissiveApply(grain: boolean): string {
  // baseColor(i): the material base color of the pixel's owner, else the
  // floor albedo (0.6 grey without a physical floor).
  const baseColor = grain
    ? `fn emBaseColor(g: u32) -> vec3<f32> {
  let o = materialId[g];
  if (o >= sceneHeader.surfaceCount) { return select(vec3<f32>(0.6), params.basePlane.rgb, params.basePlane.w != 0.0); }
  return materials[o].material.baseColor;
}`
    : `fn emBaseColor(g: u32) -> vec3<f32> {
  let m = materialId[g];
  if (m >= sceneHeader.materialCount) { return select(vec3<f32>(0.6), params.basePlane.rgb, params.basePlane.w != 0.0); }
  return materials[m].baseColor;
}`;
  return /* wgsl */ `
${baseColor}
// emissive-effects-wgsl.ts EMISSIVE_APPLY_WGSL on the packed value.
fn emissiveApply(g: u32, color: u32) -> u32 {
  let owned = ownerAt(g) != NO_OWNER;
  let physical = owned || params.basePlane.w != 0.0;
  let light = vec3<f32>(lightTerm[g * 3u], lightTerm[g * 3u + 1u], lightTerm[g * 3u + 2u]);
  let glow = light * emBaseColor(g) * params.emissive.x * params.emissive.y;
  let raw = unpack4x8unorm(color);
  var rgb = vec3<f32>(0.0);
  var alpha = 1.0;
  if (physical) {
    rgb = vec3<f32>(emEncode(emDecode(raw.r) + glow.r), emEncode(emDecode(raw.g) + glow.g), emEncode(emDecode(raw.b) + glow.b));
  } else {
    let a0 = params.emissiveShadow.w * (1.0 - clamp(inVisibility[g], 0.0, 1.0));
    rgb = min(vec3<f32>(1.0), params.emissiveShadow.rgb * a0 + vec3<f32>(emEncode(glow.r), emEncode(glow.g), emEncode(glow.b)));
    alpha = max(a0, max(rgb.r, max(rgb.g, rgb.b)));
  }
  return emPack(rgb, alpha);
}
`;
}

/**
 * Phase 3-2 interactive tier: the bloom vertical gather with a tap stride
 * (`bloomStrideWgsl(1)` is never used: stride 1 is `BLOOM_VERTICAL`). The
 * taps are symmetric (`-c..c` step `stride`, `c = count - count % stride`)
 * and the weights are renormalized by their own total, so the result is a
 * Riemann sum of the same Gaussian (`effectiveBloomStride` keeps the stride
 * <= 3/4 sigma).
 */
function bloomVerticalStrided(stride: number): string {
  return BLOOM_VERTICAL
    .replace("  for (var k = -count; k <= count; k++) {", `  let c = count - count % ${stride};\n  for (var k = -c; k <= c; k += ${stride}) {`);
}

/** emissive-bloom-pass.ts VERTICAL, per pixel. */
const BLOOM_VERTICAL = /* wgsl */ `
fn bloomVertical(g: u32, color: u32, x: u32, y: u32) -> u32 {
  let width = sceneHeader.renderWidth;
  let radius = params.emissive.w * params.dpr;
  let count = i32(ceil(radius));
  var total = 0.0;
  var sum = vec3<f32>(0.0);
  for (var k = -count; k <= count; k++) {
    let t = f32(k) / radius;
    let w = exp(-4.5 * t * t);
    total += w;
    let yy = i32(y) + k;
    if (yy < 0 || yy >= i32(sceneHeader.renderHeight)) { continue; }
    sum += bloomH[u32(yy) * width + x].rgb * w;
  }
  let raw = unpack4x8unorm(color);
  let glow = sum / total * params.emissive.z;
  var rgb = vec3<f32>(0.0);
  var alpha = 1.0;
  if (ownerAt(g) != NO_OWNER || params.basePlane.w != 0.0) {
    rgb = vec3<f32>(emEncode(emDecode(raw.r) + glow.r), emEncode(emDecode(raw.g) + glow.g), emEncode(emDecode(raw.b) + glow.b));
  } else {
    let a0 = params.emissiveShadow.w * (1.0 - clamp(inVisibility[g], 0.0, 1.0));
    let shadow = params.emissiveShadow.rgb * a0;
    let spill = max(vec3<f32>(0.0), raw.rgb - shadow);
    rgb = min(vec3<f32>(1.0), shadow + vec3<f32>(emEncode(emDecode(spill.r) + glow.r), emEncode(emDecode(spill.g) + glow.g), emEncode(emDecode(spill.b) + glow.b)));
    alpha = max(a0, max(rgb.r, max(rgb.g, rgb.b)));
  }
  return emPack(rgb, alpha);
}
`;

/** presentation-pass-wgsl.ts fs_main (not precomposited). */
const PRESENT_PLAIN = /* wgsl */ `
const UNORM_SCALE: f32 = 1.0 / 255.0;
fn presentPlain(g: u32, packed: u32) -> vec4<f32> {
  if (ownerAt(g) != NO_OWNER || params.physicalBase != 0u) {
    let r = f32(packed & 0xffu) * UNORM_SCALE;
    let gg = f32((packed >> 8u) & 0xffu) * UNORM_SCALE;
    let b = f32((packed >> 16u) & 0xffu) * UNORM_SCALE;
    return vec4<f32>(r, gg, b, 1.0);
  }
  let vis = clamp(inVisibility[g], 0.0, 1.0);
  let strength = 1.0 - vis;
  if (strength <= 0.0) {
    return vec4<f32>(0.0);
  }
  let sa = f32(params.shadowBytes.w);
  let alpha = sa * strength * UNORM_SCALE;
  let sr = f32(params.shadowBytes.x) * sa / 255.0 * strength * UNORM_SCALE;
  let sg = f32(params.shadowBytes.y) * sa / 255.0 * strength * UNORM_SCALE;
  let sb = f32(params.shadowBytes.z) * sa / 255.0 * strength * UNORM_SCALE;
  return vec4<f32>(sr, sg, sb, alpha);
}
`;

const VERTEX = /* wgsl */ `
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(pos[vi], 0.0, 1.0);
}
`;

/** Generate the WGSL module of one composite variant. */
export function compositeWgsl(variant: CompositeVariant): string {
  if (variant.bloom && !variant.emissive) throw new Error("bloom requires the emissive apply");
  const lighting = variant.phase !== "finish";
  const presenting = variant.phase !== "lit";
  const declarations = compositeBindings(variant).map((name) => DECLARATIONS[name](variant.grain)).join("\n");
  const owner = variant.grain || !presenting
    ? "fn ownerAt(g: u32) -> u32 { return materialId[g]; }"
    : "fn ownerAt(g: u32) -> u32 { return objectIdField[g]; }";
  // The shade block declares NO_OWNER; presentation-only modules need it too.
  const shade = lighting
    ? variant.grain
      ? withLightingGrain(LIGHTING_SHADE_WGSL)
      : LIGHTING_SHADE_WGSL
    : "const NO_OWNER: u32 = 0xffffffffu;";
  const parts: string[] = [
    WGSL_SCENE_BASE,
    variant.grain ? GRAIN_WGSL : "",
    PARAMS_STRUCT,
    declarations,
    shade,
    presenting ? owner : "",
    lighting && variant.ao ? AO_APPLY : "",
    variant.phase === "finish" ? AA : "",
    presenting && variant.emissive ? EMISSIVE_TRANSFER + emissiveApply(variant.grain) : "",
    presenting && variant.bloom
      ? (variant.bloomStride ?? 1) > 1 ? bloomVerticalStrided(variant.bloomStride!) : BLOOM_VERTICAL
      : "",
    presenting && !variant.emissive ? PRESENT_PLAIN : "",
    VERTEX,
  ];
  let color: string;
  if (variant.phase === "finish") {
    color = "  var packed = antialias(x, y);";
  } else {
    color = "  var packed = shadeTexel(g).packed;";
    if (variant.ao) color += "\n  packed = applyAo(packed, aoFactor[g]);";
  }
  if (variant.phase === "lit") {
    parts.push(/* wgsl */ `
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) u32 {
  let x = u32(pos.x);
  let y = u32(pos.y);
  if (x >= sceneHeader.renderWidth || y >= sceneHeader.renderHeight) {
    return 0u;
  }
  let g = y * sceneHeader.renderWidth + x;
${color}
  return packed;
}
`);
  } else {
    const effects = [
      variant.emissive ? "  packed = emissiveApply(g, packed);" : "",
      variant.bloom ? "  packed = bloomVertical(g, packed, x, y);" : "",
    ].filter((line) => line !== "").join("\n");
    const output = variant.emissive ? "  return unpack4x8unorm(packed);" : "  return presentPlain(g, packed);";
    parts.push(/* wgsl */ `
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = u32(pos.x);
  let y = u32(pos.y);
  if (x >= sceneHeader.renderWidth || y >= sceneHeader.renderHeight) {
    return vec4<f32>(0.0);
  }
  let g = y * sceneHeader.renderWidth + x;
${color}
${effects}
${output}
}
`);
  }
  return parts.filter((part) => part !== "").join("\n");
}

import { FINISH_AO_DIRECTION_TABLE, FINISH_AO_STEPS } from "../finish";

/**
 * Finishing passes (CPU twin: ../finish.ts). Two independent compute
 * shaders sharing one params layout; each reads an RGBA8 color buffer packed
 * as little-endian u32 and writes the same format.
 *
 * FinishParams (32 bytes): width u32, height u32, pad u32 x2,
 * aoRadiusTexels f32, aoIntensity f32, dpr f32, pad f32.
 */
export const FINISH_PARAMS_BYTE_LENGTH = 32;
export const FINISH_WORKGROUP_SIZE = 8;

const literal = (value: number) => {
  const text = String(value);
  return /[.e]/.test(text) ? text : `${text}.0`;
};

const SHARED = /* wgsl */ `
struct FinishParams {
  width: u32,
  height: u32,
  pad0: u32,
  pad1: u32,
  aoRadiusTexels: f32,
  aoIntensity: f32,
  dpr: f32,
  pad2: f32,
}
fn channel(packed: u32, c: u32) -> f32 { return f32((packed >> (8u * c)) & 255u); }
`;

/** Occlusion factor per texel from the height field alone (retained by the pass). */
export const FINISH_AO_WGSL = /* wgsl */ `
${SHARED}
@group(0) @binding(0) var<storage, read> inHeight: array<f32>;
@group(0) @binding(1) var<storage, read_write> outFactor: array<f32>;
@group(0) @binding(2) var<uniform> p: FinishParams;

const DIRECTIONS = array<vec2<f32>, ${FINISH_AO_DIRECTION_TABLE.length}>(
${FINISH_AO_DIRECTION_TABLE.map(([x, y]) => `  vec2<f32>(${literal(x)}, ${literal(y)})`).join(",\n")}
);

@compute @workgroup_size(${FINISH_WORKGROUP_SIZE}, ${FINISH_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.width || id.y >= p.height) { return; }
  let g = id.y * p.width + id.x;
  let h0 = inHeight[g];
  let center = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
  let limit = vec2<f32>(f32(p.width - 1u), f32(p.height - 1u));
  var occlusion = 0.0;
  for (var d = 0u; d < ${FINISH_AO_DIRECTION_TABLE.length}u; d++) {
    var horizon = 0.0;
    for (var s = 1u; s <= ${FINISH_AO_STEPS}u; s++) {
      let reach = p.aoRadiusTexels * f32(s) / ${FINISH_AO_STEPS}.0;
      let at = vec2<u32>(clamp(floor(center + DIRECTIONS[d] * reach), vec2<f32>(0.0), limit));
      let slope = (inHeight[at.y * p.width + at.x] - h0) * p.dpr / reach;
      horizon = max(horizon, slope * (f32(${FINISH_AO_STEPS + 1}u - s) / ${FINISH_AO_STEPS}.0));
    }
    occlusion += horizon / sqrt(1.0 + horizon * horizon);
  }
  outFactor[g] = clamp(1.0 - p.aoIntensity * occlusion / ${FINISH_AO_DIRECTION_TABLE.length}.0, 0.0, 1.0);
}
`;

/** Multiply the lit color by the retained occlusion factor, in linear light. */
export const FINISH_AO_APPLY_WGSL = /* wgsl */ `
${SHARED}
@group(0) @binding(0) var<storage, read> inColor: array<u32>;
@group(0) @binding(1) var<storage, read> inFactor: array<f32>;
@group(0) @binding(2) var<storage, read_write> outColor: array<u32>;
@group(0) @binding(3) var<uniform> p: FinishParams;

fn decode(byte: f32) -> f32 {
  let c = byte / 255.0;
  if (c <= 0.04045) { return c / 12.92; }
  return pow((c + 0.055) / 1.055, 2.4);
}
fn encode(linear: f32) -> u32 {
  let c = clamp(linear, 0.0, 1.0);
  var e = c * 12.92;
  if (c > 0.0031308) { e = 1.055 * pow(c, 1.0 / 2.4) - 0.055; }
  return u32(floor(e * 255.0 + 0.5));
}

@compute @workgroup_size(${FINISH_WORKGROUP_SIZE}, ${FINISH_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.width || id.y >= p.height) { return; }
  let g = id.y * p.width + id.x;
  let ao = inFactor[g];
  let packed = inColor[g];
  if (ao == 1.0) {
    outColor[g] = packed;
    return;
  }
  outColor[g] = encode(decode(channel(packed, 0u)) * ao)
    | (encode(decode(channel(packed, 1u)) * ao) << 8u)
    | (encode(decode(channel(packed, 2u)) * ao) << 16u)
    | (packed & 0xff000000u);
}
`;

export const FINISH_AA_WGSL = /* wgsl */ `
${SHARED}
@group(0) @binding(0) var<storage, read> inColor: array<u32>;
@group(0) @binding(1) var<storage, read_write> outColor: array<u32>;
@group(0) @binding(2) var<uniform> p: FinishParams;

const LUMA = vec3<f32>(0.299, 0.587, 0.114);
const EDGE_MIN: f32 = 0.03125;
const EDGE_RELATIVE: f32 = 0.125;
const REDUCE_MIN: f32 = 0.0078125;
const SPAN: f32 = 8.0;

fn texel(x: i32, y: i32) -> vec3<f32> {
  let cx = u32(clamp(x, 0, i32(p.width) - 1));
  let cy = u32(clamp(y, 0, i32(p.height) - 1));
  let packed = inColor[cy * p.width + cx];
  return vec3<f32>(channel(packed, 0u), channel(packed, 1u), channel(packed, 2u));
}
fn luma(rgb: vec3<f32>) -> f32 {
  return (rgb.r * LUMA.r + rgb.g * LUMA.g + rgb.b * LUMA.b) / 255.0;
}
// Bilinear tap at continuous texel-center coordinates, clamped.
fn tap(at: vec2<f32>) -> vec3<f32> {
  let c = clamp(at, vec2<f32>(0.0), vec2<f32>(f32(p.width - 1u), f32(p.height - 1u)));
  let base = floor(c);
  let t = c - base;
  let x0 = i32(base.x);
  let y0 = i32(base.y);
  let top = texel(x0, y0) + (texel(x0 + 1, y0) - texel(x0, y0)) * t.x;
  let bottom = texel(x0, y0 + 1) + (texel(x0 + 1, y0 + 1) - texel(x0, y0 + 1)) * t.x;
  return top + (bottom - top) * t.y;
}

@compute @workgroup_size(${FINISH_WORKGROUP_SIZE}, ${FINISH_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.width || id.y >= p.height) { return; }
  let g = id.y * p.width + id.x;
  let x = i32(id.x);
  let y = i32(id.y);
  let nw = luma(texel(x - 1, y - 1));
  let ne = luma(texel(x + 1, y - 1));
  let sw = luma(texel(x - 1, y + 1));
  let se = luma(texel(x + 1, y + 1));
  let m = luma(texel(x, y));
  let lo = min(m, min(min(nw, ne), min(sw, se)));
  let hi = max(m, max(max(nw, ne), max(sw, se)));
  let packed = inColor[g];
  if (hi - lo < max(EDGE_MIN, hi * EDGE_RELATIVE)) {
    outColor[g] = packed;
    return;
  }
  var dir = vec2<f32>((sw + se) - (nw + ne), (nw + sw) - (ne + se));
  let reduce = max(((nw + ne) + (sw + se)) * 0.25 * EDGE_RELATIVE, REDUCE_MIN);
  let scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * scale, vec2<f32>(-SPAN), vec2<f32>(SPAN));
  let at = vec2<f32>(f32(id.x), f32(id.y));
  let inner = (tap(at + dir * (1.0 / 3.0 - 0.5)) + tap(at + dir * (2.0 / 3.0 - 0.5))) * 0.5;
  let outer = inner * 0.5 + (tap(at + dir * -0.5) + tap(at + dir * 0.5)) * 0.25;
  let lumaOuter = luma(outer);
  var chosen = outer;
  if (lumaOuter < lo || lumaOuter > hi) { chosen = inner; }
  let bytes = vec3<u32>(clamp(floor(chosen + vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(255.0)));
  outColor[g] = bytes.r | (bytes.g << 8u) | (bytes.b << 16u) | (packed & 0xff000000u);
}
`;

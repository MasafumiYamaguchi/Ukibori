import { describe, expect, it } from "vitest";
import { HostBuffer } from "./buffer";
import { ambientOcclusionAt, applyFinish, finishActive, sanitizeFinish, scaleFinish } from "./finish";
import { sanitizeCompositeOptions } from "./gpu/composite";
import { FINISH_AA_WGSL, FINISH_AO_WGSL } from "./gpu/finish-wgsl";

const W = 24, H = 16;
function fields(paint: (x: number, y: number) => { h: number; rgb: [number, number, number] }) {
  const color = new HostBuffer({ width: W, height: H, channels: 4, format: "u8" });
  const height = new HostBuffer({ width: W, height: H, channels: 1, format: "f32" });
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const { h, rgb } = paint(x, y);
    height.set(x, y, 0, h);
    rgb.forEach((v, c) => color.set(x, y, c, v));
    color.set(x, y, 3, 255);
  }
  return { color, height };
}
const step = (x: number) => ({ h: x >= 12 ? 10 : 0, rgb: (x >= 12 ? [200, 200, 200] : [120, 120, 120]) as [number, number, number] });

describe("finishing passes", () => {
  it("is off by default and sanitizes its options", () => {
    expect(finishActive(sanitizeFinish(undefined))).toBe(false);
    expect(sanitizeFinish({ ambientOcclusion: {} })).toEqual({ aoRadius: 12, aoIntensity: 1, antialias: false });
    expect(sanitizeFinish({ ambientOcclusion: { radius: NaN, intensity: 99 } })).toEqual({ aoRadius: 12, aoIntensity: 4, antialias: false });
    expect(finishActive(sanitizeFinish({ ambientOcclusion: { intensity: 0 } }))).toBe(false);
    expect(finishActive(sanitizeFinish({ antialias: true }))).toBe(true);
    expect(scaleFinish({ ambientOcclusion: { radius: 6 } }, 2)).toEqual({ ambientOcclusion: { radius: 12 } });
    expect(scaleFinish({ ambientOcclusion: {} }, 2)!.ambientOcclusion!.radius).toBe(24);
    expect(sanitizeCompositeOptions({}).finish).toBeUndefined();
    expect(sanitizeCompositeOptions({ finish: { antialias: true } }).finish).toEqual({ aoRadius: 0, aoIntensity: 0, antialias: true });
    const { color, height } = fields(x => step(x));
    expect(applyFinish(color, height, sanitizeFinish(undefined))).toBe(color);
  });

  it("darkens the foot of a wall and leaves open ground and plateaus alone", () => {
    const { color, height } = fields(x => step(x));
    const out = applyFinish(color, height, sanitizeFinish({ ambientOcclusion: { radius: 6, intensity: 1 } }));
    const at = (x: number) => out.get(x, 8, 0);
    expect(at(11)).toBeLessThan(120);
    expect(at(11)).toBeLessThan(at(8));
    expect(at(2)).toBe(120);
    expect(at(14)).toBe(200);
    expect(at(20)).toBe(200);
    expect(out.get(11, 8, 3)).toBe(255);
    // A flat field is fully open everywhere.
    const data = height.data as Float32Array;
    expect(ambientOcclusionAt(new Float32Array(data.length).fill(3), W, H, 5, 5, 6, 1, 1)).toBe(1);
  });

  it("keeps the same occlusion in scene units at a higher raster density", () => {
    // 2x raster of the same scene: heights unchanged, texel distances doubled.
    const height = new Float32Array(W * 2 * H * 2);
    for (let y = 0; y < H * 2; y++) for (let x = 0; x < W * 2; x++) height[y * W * 2 + x] = x >= 24 ? 10 : 0;
    const low = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) low[y * W + x] = x >= 12 ? 10 : 0;
    const a = ambientOcclusionAt(low, W, H, 9, 8, 6, 1, 1);
    const b = ambientOcclusionAt(height, W * 2, H * 2, 18, 16, 12, 1, 2);
    expect(Math.abs(a - b)).toBeLessThan(0.08);
    expect(a).toBeLessThan(1);
  });

  it("anti-aliases a stair-stepped edge without touching flat regions", () => {
    const { color, height } = fields((x, y) => ({ h: 0, rgb: (x + Math.floor(y / 3) > 14 ? [230, 230, 230] : [20, 20, 20]) as [number, number, number] }));
    const out = applyFinish(color, height, sanitizeFinish({ antialias: true }));
    let intermediate = 0;
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const v = out.get(x, y, 0);
      if (v > 30 && v < 220) intermediate++;
    }
    expect(intermediate).toBeGreaterThan(8);
    expect(out.get(2, 8, 0)).toBe(20);
    expect(out.get(22, 8, 0)).toBe(230);
    expect(applyFinish(color, height, sanitizeFinish({ antialias: true })).data).toEqual(out.data);
  });

  it("shares its sampling pattern with the shaders", () => {
    expect(FINISH_AO_WGSL).toContain("const DIRECTIONS = array<vec2<f32>, 12>");
    expect(FINISH_AO_WGSL).toContain("s <= 8u");
    expect(FINISH_AA_WGSL).toContain("const SPAN: f32 = 8.0;");
  });
});

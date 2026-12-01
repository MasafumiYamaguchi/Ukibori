import { describe, expect, it } from "vitest";
import { HostBuffer } from "./buffer";
import { ambientOcclusionAt, applyFinish, createFinishCache, finishActive, sanitizeFinish, scaleFinish } from "./finish";
import { FinishPass } from "./gpu/finish-pass";
import { sanitizeCompositeOptions } from "./gpu/composite";
import { FINISH_AA_WGSL, FINISH_AO_APPLY_WGSL, FINISH_AO_WGSL } from "./gpu/finish-wgsl";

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

  it("reuses the occlusion field until the height field or settings change", () => {
    const { color, height } = fields(x => step(x));
    const finish = sanitizeFinish({ ambientOcclusion: { radius: 6, intensity: 1 } });
    const cache = createFinishCache();
    const first = applyFinish(color, height, finish, 1, cache);
    expect(cache.recomputes).toBe(1);
    expect(first.data).toEqual(applyFinish(color, height, finish).data);
    // A relight: new colors over the same relief reuse the field.
    const relit = fields(x => ({ ...step(x), rgb: [90, 140, 200] as [number, number, number] }));
    const second = applyFinish(relit.color, relit.height, finish, 1, cache);
    expect(cache.recomputes).toBe(1);
    expect(second.data).toEqual(applyFinish(relit.color, relit.height, finish).data);
    // A pressed key: the relief changes, so the field is rebuilt.
    const pressed = fields(x => ({ ...step(x), h: x >= 12 ? 4 : 0 }));
    expect(applyFinish(pressed.color, pressed.height, finish, 1, cache).data).toEqual(applyFinish(pressed.color, pressed.height, finish).data);
    expect(cache.recomputes).toBe(2);
    applyFinish(pressed.color, pressed.height, sanitizeFinish({ ambientOcclusion: { radius: 9, intensity: 1 } }), 1, cache);
    expect(cache.recomputes).toBe(3);
  });

  it("recomputes GPU occlusion only when told the height changed or its inputs differ", () => {
    const made: { size: number; destroyed: boolean }[] = [];
    let passes = 0;
    const buffer = (size: number) => { const b = { size, destroyed: false, destroy() { b.destroyed = true; } }; made.push(b); return b; };
    const device = {
      limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxComputeWorkgroupsPerDimension: 65535 },
      createBuffer: ({ size }: { size: number }) => buffer(size),
      createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}), createShaderModule: () => ({}), createComputePipeline: () => ({}), createBindGroup: () => ({}),
      createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { passes++; }, end() {} }), finish: () => ({}) }),
      queue: { writeBuffer() {}, submit() {} },
    } as unknown as ConstructorParameters<typeof FinishPass>[0];
    const pass = new FinishPass(device);
    const color = buffer(W * H * 4) as never, height = buffer(W * H * 4) as never, other = buffer(W * H * 4) as never;
    const both = sanitizeFinish({ ambientOcclusion: { radius: 6 }, antialias: true });
    const run = (changed: boolean, finish = both, h = height) => pass.dispatch(color, h, W, H, 1, finish, changed);
    expect(run(true)).toMatchObject({ dispatches: 3, occlusionRecomputed: true });
    expect(run(false)).toMatchObject({ dispatches: 2, occlusionRecomputed: false, newAllocations: 0 });
    expect(run(true)).toMatchObject({ dispatches: 3, occlusionRecomputed: true });
    expect(run(false, sanitizeFinish({ ambientOcclusion: { radius: 9 }, antialias: true }))).toMatchObject({ dispatches: 3, occlusionRecomputed: true });
    expect(run(false, both, other)).toMatchObject({ occlusionRecomputed: true });
    expect(run(false, sanitizeFinish({ antialias: true }))).toMatchObject({ dispatches: 1, occlusionRecomputed: false });
    expect(passes).toBe(3 + 2 + 3 + 3 + 3 + 1);
    pass.dispose();
    expect(made.filter(b => b.destroyed).length).toBe(4);
  });

  it("shares its sampling pattern with the shaders", () => {
    expect(FINISH_AO_WGSL).toContain("const DIRECTIONS = array<vec2<f32>, 12>");
    expect(FINISH_AO_WGSL).toContain("s <= 8u");
    expect(FINISH_AA_WGSL).toContain("const SPAN: f32 = 8.0;");
    // The factor pass reads height only; the apply pass never samples it.
    expect(FINISH_AO_WGSL).not.toContain("inColor");
    expect(FINISH_AO_APPLY_WGSL).not.toContain("inHeight");
  });
});

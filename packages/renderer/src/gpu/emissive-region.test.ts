import { describe, expect, it } from "vitest";
import { composeHeightField, NO_OWNER } from "../compose";
import { surfaceHeight } from "../geometry";
import { createScene } from "../scene";
import type { SurfaceNode } from "../scene";
import { encodeScene, parseHeader } from "./encode";
import {
  ZeroOutsideRegion,
  bloomHorizontalRect,
  bloomTapMargin,
  bloomVerticalRect,
  emitterTexelRect,
  expandRect,
  lightTermMargin,
  lightTermRect,
  packRect,
  unionRect,
} from "./emissive-region";

const surface = (id: string, x: number, y: number, w: number, h: number, material: string, extra: Partial<SurfaceNode> = {}) => ({
  id, position: { x, y }, size: { x: w, y: h }, elevation: 2, thickness: 0,
  shape: { kind: "roundedRect" as const, radius: 1 }, profile: { kind: "flat" as const }, material,
  castsShadow: true, receivesShadow: true, ...extra,
});
const materials = {
  dull: { baseColor: { r: 0.5, g: 0.5, b: 0.5 }, roughness: 1, metallic: 0 },
  dark: { baseColor: { r: 0.5, g: 0.5, b: 0.5 }, roughness: 1, metallic: 0, emissive: { r: 0, g: 0, b: 0 } },
  led: { baseColor: { r: 0, g: 0, b: 0 }, roughness: 1, metallic: 0, emissive: { r: 0, g: 0, b: 2 } },
};

describe("emitterTexelRect", () => {
  it("is null without an emitting material", () => {
    const scene = createScene({ width: 40, height: 30, materials, surfaces: [surface("a", 2, 2, 10, 10, "dull"), surface("b", 20, 5, 8, 8, "dark")] });
    const encoded = encodeScene(scene, 1);
    expect(emitterTexelRect(encoded.bytes, parseHeader(encoded.bytes))).toBeNull();
  });

  it("covers every emitting texel of the composed field and skips non-emitting surfaces", () => {
    const scene = createScene({ width: 64, height: 48, materials, surfaces: [
      surface("a", 2, 2, 50, 40, "dull"),
      surface("led", 20.3, 11.7, 9.4, 6.2, "led", { elevation: 4 }),
      surface("led2", 40, 30, 5, 5, "led", { elevation: 1 }), // below "a": hidden, still inside the rect
      surface("dark", 5, 40, 6, 6, "dark"),
    ] });
    const encoded = encodeScene(scene, 1);
    const header = parseHeader(encoded.bytes);
    const rect = emitterTexelRect(encoded.bytes, header)!;
    expect(rect).not.toBeNull();
    const composed = composeHeightField(scene, surfaceHeight);
    const ledIndex = composed.materials.indexOf("led");
    let emitting = 0;
    for (let y = 0; y < scene.height; y++) for (let x = 0; x < scene.width; x++) {
      if (composed.materialId.get(x, y, 0) !== ledIndex) continue;
      emitting++;
      expect(x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height).toBe(true);
    }
    expect(emitting).toBeGreaterThan(0);
    // the non-emitting "dark" surface at (5, 40) does not widen the rect
    expect(rect.x).toBeGreaterThan(10);
    expect(composed.materialId.get(0, 0, 0)).toBe(NO_OWNER);
  });

  it("scales with the DPR and clips partly off-screen emitters", () => {
    for (const dpr of [1, 1.5, 2]) {
      const scene = createScene({ width: 40, height: 30, materials, surfaces: [surface("led", -5, 25, 10, 10, "led")] });
      const encoded = encodeScene(scene, dpr);
      const header = parseHeader(encoded.bytes);
      const rect = emitterTexelRect(encoded.bytes, header)!;
      expect(rect.x).toBe(0);
      expect(rect.y).toBeLessThanOrEqual(Math.floor(25 * dpr));
      expect(rect.x + rect.width).toBeGreaterThanOrEqual(Math.ceil(5 * dpr));
      expect(rect.y + rect.height).toBe(header.renderHeight);
    }
    const off = createScene({ width: 40, height: 30, materials, surfaces: [surface("led", 50, 5, 10, 10, "led")] });
    const encoded = encodeScene(off, 1);
    expect(emitterTexelRect(encoded.bytes, parseHeader(encoded.bytes))).toBeNull();
  });
});

describe("kernel regions", () => {
  it("derives the light-term margin from the f32 radius * dpr", () => {
    expect(lightTermMargin(24, 1)).toBe(25);
    expect(lightTermMargin(24, 1.5)).toBe(37);
    expect(lightTermMargin(10.2, 2)).toBe(22);
    const emitter = { x: 10, y: 10, width: 4, height: 4 };
    expect(lightTermRect(emitter, 5, 1, 1, 100, 100)).toEqual({ x: 4, y: 4, width: 16, height: 16 });
    expect(lightTermRect(emitter, 5, 0, 1, 100, 100)).toBeNull();
    expect(lightTermRect(emitter, 0, 1, 1, 100, 100)).toBeNull();
    expect(lightTermRect(null, 5, 1, 1, 100, 100)).toBeNull();
  });

  it("grows the bloom rects along one axis each", () => {
    const emitter = { x: 10, y: 20, width: 5, height: 3 };
    expect(bloomTapMargin(4, 1.5)).toBe(7);
    const horizontal = bloomHorizontalRect(emitter, 4, 1.5, 100, 100)!;
    expect(horizontal).toEqual({ x: 3, y: 20, width: 19, height: 3 });
    expect(bloomVerticalRect(horizontal, 4, 1.5, 100, 100)).toEqual({ x: 3, y: 13, width: 19, height: 17 });
    expect(bloomVerticalRect(null, 4, 1.5, 100, 100)).toBeNull();
    expect(packRect({ x: 3, y: 13, width: 19, height: 17 })).toEqual([3, 13, 22, 30]);
    expect(packRect(null)).toEqual([0, 0, 0, 0]);
  });

  it("clips, unions and tracks the retained zero region", () => {
    expect(expandRect({ x: 1, y: 1, width: 2, height: 2 }, 5, 5, 4, 4)).toEqual({ x: 0, y: 0, width: 4, height: 4 });
    expect(unionRect({ x: 0, y: 0, width: 2, height: 2 }, { x: 5, y: 6, width: 1, height: 1 })).toEqual({ x: 0, y: 0, width: 6, height: 7 });
    const region = new ZeroOutsideRegion();
    // unknown contents -> the whole extent
    expect(region.dispatchRegion(8, 8, null)).toEqual({ x: 0, y: 0, width: 8, height: 8 });
    region.zeroFilled(8, 8);
    expect(region.dispatchRegion(8, 8, null)).toBeNull();
    region.commit(8, 8, { x: 1, y: 1, width: 2, height: 2 });
    // a shrunk / moved rect still clears the previous one
    expect(region.dispatchRegion(8, 8, { x: 5, y: 5, width: 1, height: 1 })).toEqual({ x: 1, y: 1, width: 5, height: 5 });
    expect(region.dispatchRegion(8, 8, null)).toEqual({ x: 1, y: 1, width: 2, height: 2 });
    // an extent change invalidates the layout
    expect(region.dispatchRegion(9, 8, null)).toEqual({ x: 0, y: 0, width: 9, height: 8 });
    region.invalidate();
    expect(region.dispatchRegion(8, 8, null)).toEqual({ x: 0, y: 0, width: 8, height: 8 });
  });
});

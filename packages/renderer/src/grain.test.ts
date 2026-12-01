import { describe, expect, it } from "vitest";
import { grainRoughness, sanitizeGrain } from "./grain";
import { createScene } from "./scene";
import { lightScene } from "./lighting";
import { composeSdfHeightField, composeCasterHeightField } from "./geometry";
import { encodeScene, parseHeader } from "./gpu/encode";
import { sceneSectionLayout } from "./gpu/layout";
import { validateEncodedScene } from "./gpu/validate";

function scene(grain = false) {
  return createScene({ width: 24, height: 24, surfaces: [{ id: "resin", position: { x: 3, y: 3 }, size: { x: 16, y: 16 },
    elevation: 3, thickness: 2, bevelWidth: 2, shape: { kind: "roundedRect", radius: 3 },
    profile: { kind: "smooth" }, material: "resin", castsShadow: true, receivesShadow: true }],
    materials: { resin: { baseColor: { r: 0.3, g: 0.35, b: 0.4 }, roughness: 0.4, metallic: 0,
      grain: grain ? { scale: 4, strength: 0.8, seed: 19 } : undefined } } });
}
describe("surface-local resin grain", () => {
  it("is deterministic, seed-sensitive and fades subpixel variation", () => {
    const grain = sanitizeGrain({ scale: 4, seed: 42 })!;
    const a = grainRoughness(0.5, 2.5, 3.5, grain);
    expect(a).toBe(grainRoughness(0.5, 2.5, 3.5, grain));
    expect(a).not.toBe(grainRoughness(0.5, 2.5, 3.5, { ...grain, seed: 43 }));
    expect(grainRoughness(0.01, 1, 2, { ...grain, scale: 0.25 })).toBe(Math.fround(0.01));
    expect(grainRoughness(0.5, 5, 7, grain, 2)).toBe(grainRoughness(0.5, 10, 14, { ...grain, scale: 8 }, 1));
    expect(sanitizeGrain({ strength: 0 })).toBeUndefined();
    expect(sanitizeGrain({ scale: NaN, strength: Infinity, seed: NaN })).toEqual({ scale: 3, strength: Math.fround(0.3), seed: 0, stretch: 1, axis: "x" });
  });
  it("stretches cells along one axis without changing isotropic output", () => {
    const iso = sanitizeGrain({ scale: 4, seed: 42 })!;
    expect(iso).toMatchObject({ stretch: 1, axis: "x" });
    expect(sanitizeGrain({ stretch: 0.2 })!.stretch).toBe(1);
    expect(sanitizeGrain({ stretch: 1e9, axis: "y" })).toMatchObject({ stretch: 1024, axis: "y" });
    const brushedX = sanitizeGrain({ scale: 4, seed: 42, stretch: 8 })!;
    const brushedY = sanitizeGrain({ scale: 4, seed: 42, stretch: 8, axis: "y" })!;
    // A cell stretched 8x along x samples like an isotropic cell at x / 8.
    expect(grainRoughness(0.5, 20, 7, brushedX)).toBe(grainRoughness(0.5, 2.5, 7, iso));
    expect(grainRoughness(0.5, 7, 20, brushedY)).toBe(grainRoughness(0.5, 7, 2.5, iso));
    // Variation along the brushing axis is slower than across it.
    const change = (dx: number, dy: number) => {
      let total = 0;
      for (let i = 0; i < 256; i++) total += Math.abs(grainRoughness(0.5, 3 + (i + 1) * dx, 5 + (i + 1) * dy, brushedX) - grainRoughness(0.5, 3 + i * dx, 5 + i * dy, brushedX));
      return total;
    };
    expect(change(1, 0) * 4).toBeLessThan(change(0, 1));
  });
  it("encodes stretch in the material record and validates it", () => {
    const brushed = (grain: object) => createScene({ ...scene(true), materials: { resin: { baseColor: { r: 0.3, g: 0.35, b: 0.4 }, roughness: 0.4, metallic: 0, grain } } });
    const at = (grain: object) => { const e = encodeScene(brushed(grain), 1); const l = sceneSectionLayout(parseHeader(e.bytes));
      expect(validateEncodedScene(e.bytes).ok).toBe(true); return { e, value: new DataView(e.bytes.buffer).getFloat32(l.materialsOffset + 60, true), offset: l.materialsOffset + 60 }; };
    expect(at({ scale: 4, strength: 0.8, seed: 19 }).value).toBe(0);
    expect(at({ scale: 4, strength: 0.8, seed: 19, stretch: 12 }).value).toBe(12);
    const y = at({ scale: 4, strength: 0.8, seed: 19, stretch: 12, axis: "y" });
    expect(y.value).toBe(-12);
    for (const bad of [0.5, 1, 4096, NaN]) {
      const changed = y.e.bytes.slice(); new DataView(changed.buffer).setFloat32(y.offset, bad, true);
      expect(validateEncodedScene(changed).ok).toBe(false);
    }
  });
  it("changes shading while preserving geometry, ownership, normals and cast shadow", () => {
    const a = scene(), b = scene(true);
    const ca = composeSdfHeightField(a), cb = composeSdfHeightField(b);
    for (const key of ["height", "objectId"] as const) expect(cb[key].data).toEqual(ca[key].data);
    expect(composeCasterHeightField(b).data).toEqual(composeCasterHeightField(a).data);
    const la = lightScene(a), lb = lightScene(b);
    expect(lb.normal.data).toEqual(la.normal.data);
    expect(lb.visibility!.data).toEqual(la.visibility!.data);
    expect(lb.color.data).not.toEqual(la.color.data);
    expect(lightScene(b).color.data).toEqual(lb.color.data);
  });
  it("stores material-only parameters in ABI v5 and rejects v4/reserved corruption", () => {
    const encoded = encodeScene(scene(true), 1), header = parseHeader(encoded.bytes);
    const layout = sceneSectionLayout(header), view = new DataView(encoded.bytes.buffer);
    expect(header.version).toBe(5); expect(validateEncodedScene(encoded.bytes).ok).toBe(true);
    expect(view.getFloat32(layout.materialsOffset + 48, true)).toBe(4);
    expect(view.getUint32(layout.materialsOffset + 56, true)).toBe(19);
    for (const [offset, value] of [[4, 4], [layout.materialsOffset + 60, 1]]) {
      const changed = encoded.bytes.slice(); new DataView(changed.buffer).setUint32(offset, value, true);
      expect(validateEncodedScene(changed).ok).toBe(false);
    }
  });
});

describe("finite-position light", () => {
  const flat = (pointLight?: { position: { x: number; y: number; z: number } }) => {
    const s = createScene({ width: 32, height: 8, light: { direction: { x: 0, y: 0, z: 1 }, intensity: 2 }, surfaces: [],
      materials: {} });
    return lightScene(s, { basePlane: { baseColor: { r: 0.5, g: 0.5, b: 0.5 } }, pointLight }).color.data;
  };
  it("is ignored when absent or unusable", () => {
    const base = flat();
    for (const position of [{ x: 4, y: 4, z: 0 }, { x: NaN, y: 4, z: 10 }, { x: 4, y: 4, z: -3 }]) expect(flat({ position })).toEqual(base);
  });
  it("matches the overhead directional light under it and falls off with distance", () => {
    const base = flat(), lit = flat({ position: { x: 4.5, y: 4.5, z: 6 } });
    const at = (data: ArrayLike<number>, x: number) => data[(4 * 32 + x) * 4];
    expect(Math.abs(at(lit, 4) - at(base, 4))).toBeLessThanOrEqual(1);
    for (let x = 5; x < 31; x++) expect(at(lit, x + 1)).toBeLessThanOrEqual(at(lit, x));
    expect(at(lit, 30)).toBeLessThan(at(lit, 4) - 40);
  });
  it("follows the sampling formula", async () => {
    const { samplePointLight, sanitizePointLight } = await import("./point-light");
    const s = samplePointLight(sanitizePointLight({ position: { x: 3, y: 0, z: 4 } })!, 0, 0);
    expect(s.lx).toBeCloseTo(0.6); expect(s.ly).toBeCloseTo(0); expect(s.lz).toBeCloseTo(0.8);
    expect(s.attenuation).toBeCloseTo(16 / 25);
  });
});

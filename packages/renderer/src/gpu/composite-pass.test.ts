import { describe, expect, it } from "vitest";
import {
  COMPOSITE_BINDING,
  compositeBindings,
  compositeStorageBufferCount,
  compositeVariantKey,
  compositeWgsl,
} from "./composite-pass-wgsl";
import type { CompositePhase, CompositeVariant } from "./composite-pass-wgsl";
import { LIGHTING_SHADE_WGSL } from "./lighting-pass-wgsl";

function allVariants(): CompositeVariant[] {
  const out: CompositeVariant[] = [];
  for (const phase of ["full", "lit", "finish"] as CompositePhase[])
    for (const grain of [false, true])
      for (const ao of [false, true])
        for (const emissive of [false, true])
          for (const bloom of emissive ? [false, true] : [false]) out.push({ phase, grain, ao, emissive, bloom });
  return out;
}

describe("composite pass WGSL variants (phase 2-2)", () => {
  it("never binds more than the spec-minimum 8 storage buffers in the fragment stage", () => {
    let worst = 0;
    for (const variant of allVariants()) {
      worst = Math.max(worst, compositeStorageBufferCount(variant));
      expect(compositeStorageBufferCount(variant), compositeVariantKey(variant)).toBeLessThanOrEqual(8);
    }
    // full, non-grain, AO + emissive + bloom binds exactly 8
    expect(compositeStorageBufferCount({ phase: "full", grain: false, ao: true, emissive: true, bloom: true })).toBe(8);
    expect(worst).toBe(8);
  });

  it("declares exactly the bindings each variant lays out", () => {
    for (const variant of allVariants()) {
      const code = compositeWgsl(variant);
      const declared = [...code.matchAll(/@group\(0\) @binding\((\d+)\)/g)].map((m) => Number(m[1]));
      expect(declared, compositeVariantKey(variant)).toEqual(compositeBindings(variant).map((name) => COMPOSITE_BINDING[name]));
    }
  });

  it("fuses the stages per phase", () => {
    const full = compositeWgsl({ phase: "full", grain: false, ao: true, emissive: true, bloom: true });
    // the shared lighting code verbatim, then AO, emissive and bloom in order
    expect(full).toContain(LIGHTING_SHADE_WGSL);
    expect(full).toContain("var packed = shadeTexel(g).packed;\n  packed = applyAo(packed, aoFactor[g]);");
    expect(full.indexOf("packed = emissiveApply(g, packed);")).toBeLessThan(full.indexOf("packed = bloomVertical(g, packed, x, y);"));
    expect(full).toContain("return unpack4x8unorm(packed);");
    expect(full).not.toContain("antialias(");
    // no storage writes anywhere: the composite only reads fields
    expect(full).not.toContain("read_write");
    const plain = compositeWgsl({ phase: "full", grain: false, ao: false, emissive: false, bloom: false });
    expect(plain).toContain("return presentPlain(g, packed);");
    expect(plain).not.toContain("aoFactor");
    // AA on: lighting + AO into the r32uint target, then AA first in the
    // second pass, before the emissive apply and the floor composition
    const lit = compositeWgsl({ phase: "lit", grain: false, ao: true, emissive: true, bloom: true });
    expect(lit).toContain("-> @location(0) u32");
    expect(lit).not.toContain("emissiveApply");
    const finish = compositeWgsl({ phase: "finish", grain: false, ao: true, emissive: true, bloom: true });
    expect(finish).toContain("var litTexture: texture_2d<u32>;");
    expect(finish).toContain("var packed = antialias(x, y);");
    expect(finish).not.toContain("fn shadeTexel");
    expect(finish).not.toContain("applyAo(");
  });

  it("grain variants read the per-surface shading table by objectId", () => {
    const grain = compositeWgsl({ phase: "full", grain: true, ao: false, emissive: true, bloom: false });
    expect(grain).toContain("var<storage, read> materials: array<ShadingRecord>;");
    expect(grain).toContain("materials[owner].origin");
    expect(grain).toContain("fn grainRoughness");
    expect(grain).not.toContain("objectIdField");
    expect(() => compositeWgsl({ phase: "full", grain: false, ao: false, emissive: false, bloom: true })).toThrow(/bloom requires/);
  });
});

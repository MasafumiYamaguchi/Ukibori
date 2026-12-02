import { describe, expect, it } from "vitest";
import {
  RENDER_QUALITY_TIERS,
  RENDER_QUALITY_TIER_ORDER,
  effectiveBloomStride,
  isFullRenderQuality,
  sanitizeRenderQuality,
} from "./quality";
import { compositeVariantKey, compositeWgsl } from "./composite-pass-wgsl";
import type { CompositeVariant } from "./composite-pass-wgsl";
import { SHADOW_FINALIZE_WGSL, shadowFinalizeWgsl } from "./shadow-pass-wgsl";

describe("phase 3-2 quality tiers", () => {
  it("sanitizes the knobs (invalid -> full quality)", () => {
    expect(sanitizeRenderQuality(undefined)).toEqual({ shadowScale: 1, bloomStride: 1 });
    expect(sanitizeRenderQuality({ shadowScale: 3, bloomStride: 9 })).toEqual({ shadowScale: 1, bloomStride: 1 });
    expect(sanitizeRenderQuality({ shadowScale: 4, bloomStride: 2.5 })).toEqual({ shadowScale: 4, bloomStride: 1 });
    expect(sanitizeRenderQuality({ shadowScale: 2, bloomStride: 3 })).toEqual({ shadowScale: 2, bloomStride: 3 });
    expect(isFullRenderQuality(RENDER_QUALITY_TIERS.full)).toBe(true);
    expect(RENDER_QUALITY_TIER_ORDER).toEqual(["full", "medium", "low"]);
    for (const tier of RENDER_QUALITY_TIER_ORDER) {
      expect(sanitizeRenderQuality(RENDER_QUALITY_TIERS[tier])).toEqual(RENDER_QUALITY_TIERS[tier]);
    }
  });

  it("bounds the bloom stride by the Gaussian width (stride <= 3/4 sigma)", () => {
    expect(effectiveBloomStride(1, 64)).toBe(1);
    expect(effectiveBloomStride(4, 16)).toBe(4); // radius 8 css px at DPR 2
    expect(effectiveBloomStride(4, 8)).toBe(2); // radius 8 at DPR 1
    expect(effectiveBloomStride(4, 6)).toBe(1);
    expect(effectiveBloomStride(2, 0)).toBe(1);
    for (const radius of [4, 8, 12, 16, 33, 64]) {
      const stride = effectiveBloomStride(4, radius);
      expect(stride).toBeLessThanOrEqual(Math.max(1, (radius / 3) * 0.75));
    }
  });

  it("the strided bloom is its own composite module; stride 1 keeps the full-quality module", () => {
    const base: CompositeVariant = { phase: "full", grain: false, ao: true, emissive: true, bloom: true };
    expect(compositeWgsl({ ...base, bloomStride: 1 })).toBe(compositeWgsl(base));
    expect(compositeVariantKey({ ...base, bloomStride: 1 })).toBe(compositeVariantKey(base));
    const strided = compositeWgsl({ ...base, bloomStride: 4 });
    expect(strided).toContain("k += 4");
    expect(strided).toContain("let c = count - count % 4;");
    expect(compositeWgsl(base)).toContain("k++");
    expect(compositeVariantKey({ ...base, bloomStride: 4 })).not.toBe(compositeVariantKey(base));
  });

  it("the full-quality shadow finalize module is unchanged by the decimated variant", () => {
    expect(shadowFinalizeWgsl(true)).toBe(SHADOW_FINALIZE_WGSL);
    expect(SHADOW_FINALIZE_WGSL).toContain("let owner = objectId[g];");
    expect(shadowFinalizeWgsl(false)).not.toContain("let owner = objectId[g];");
  });
});

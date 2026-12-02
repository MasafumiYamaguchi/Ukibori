/**
 * Phase 3-2 interactive quality tiers — GPU-only knobs that make a frame
 * cheaper while the light is being moved. The CPU reference implementation
 * is the meaning of the FULL tier only; a lighter tier is checked against
 * the full-quality GPU output under the "interactive tier" rule of
 * docs/reports/PARITY_POLICY.md (v2), never against the CPU.
 *
 * The full tier (`shadowScale` 1, `bloomStride` 1, the default when the
 * pipeline input carries no `quality`) runs the exact phase 3-1 / 2-2
 * kernels: same WGSL, same uniforms, same pixels. A lighter tier changes:
 *
 * - `shadowScale` (1, 2 or 4): the shadow sweep runs on a decimated raster
 *   (`ceil(w / s) x ceil(h / s)` texels: caster heights are the MAX of each
 *   `s x s` block, receiver heights the MIN), with the light slopes, window
 *   and step converted to the decimated texel size so `maxDistance` / `bias`
 *   keep their scene-unit meaning. The coverage is then upsampled to the
 *   render extent by a height-gated (joint bilateral) bilinear filter that
 *   only blends decimated samples whose receiver height is within a
 *   tolerance of the full-resolution receiver (`ShadowPass` docs). The
 *   receiver rules (non-receiving owners keep 1.0) are applied at the render
 *   resolution. The hard-path edge refinement (reconstruction) is skipped.
 * - `bloomStride` (1..4): the upper bound of the tap stride of the bloom
 *   vertical gather. The effective stride is also bounded by the Gaussian's
 *   width (`floor(radiusTexels / 4)`, so sigma / stride >= 4/3 and the
 *   strided sum stays a well-sampled Riemann sum of the same Gaussian).
 *
 * Changing the tier is an ordinary option change for the scheduler: the
 * shadow scale is part of the `shadow` frame key (`shadow-options` reason)
 * and the bloom stride part of the `composite` key (`composite-options`),
 * so the geometry-only retained results and the frame-value fast path are
 * untouched.
 */

/** A frame's quality knobs (absent fields = full quality). */
export interface GpuRenderQuality {
  /** shadow sweep raster decimation: 1 (full), 2 or 4 */
  readonly shadowScale?: number;
  /** maximum bloom vertical tap stride: 1 (full) .. 4 */
  readonly bloomStride?: number;
}

/** Sanitized quality knobs. */
export interface EffectiveRenderQuality {
  readonly shadowScale: 1 | 2 | 4;
  readonly bloomStride: 1 | 2 | 3 | 4;
}

/** The named tiers, heaviest first. */
export type RenderQualityTier = "full" | "medium" | "low";

/** Tier order, heaviest (index 0) to lightest. */
export const RENDER_QUALITY_TIER_ORDER: readonly RenderQualityTier[] = ["full", "medium", "low"];

/**
 * The tier definitions (chosen by measurement in phase 3-2,
 * docs/reports/FRAME_BENCH.md "フェーズ 3-2 後").
 */
export const RENDER_QUALITY_TIERS: Readonly<Record<RenderQualityTier, EffectiveRenderQuality>> = {
  full: { shadowScale: 1, bloomStride: 1 },
  medium: { shadowScale: 2, bloomStride: 2 },
  low: { shadowScale: 4, bloomStride: 4 },
};

export const FULL_RENDER_QUALITY: EffectiveRenderQuality = RENDER_QUALITY_TIERS.full;

/** Sanitize: unknown / invalid values fall back to the full-quality value. */
export function sanitizeRenderQuality(quality: GpuRenderQuality | undefined): EffectiveRenderQuality {
  const scale = quality?.shadowScale;
  const stride = quality?.bloomStride;
  return {
    shadowScale: scale === 2 || scale === 4 ? scale : 1,
    bloomStride:
      typeof stride === "number" && Number.isInteger(stride) && stride >= 1 && stride <= 4
        ? (stride as 1 | 2 | 3 | 4)
        : 1,
  };
}

/** Whether the knobs are the full-quality ones. */
export function isFullRenderQuality(quality: EffectiveRenderQuality): boolean {
  return quality.shadowScale === 1 && quality.bloomStride === 1;
}

/**
 * The bloom vertical tap stride actually used for a radius of `radiusTexels`
 * render texels: at most `maxStride`, and at most `floor(radiusTexels / 4)`
 * (the Gaussian `exp(-4.5 t^2)` has sigma = radius / 3, so the stride stays
 * <= 3/4 sigma). Always >= 1.
 */
export function effectiveBloomStride(maxStride: number, radiusTexels: number): number {
  if (!(maxStride > 1) || !(radiusTexels > 0)) return 1;
  return Math.max(1, Math.min(Math.floor(maxStride), Math.floor(radiusTexels / 4)));
}

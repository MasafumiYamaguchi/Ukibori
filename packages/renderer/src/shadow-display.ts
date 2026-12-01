import type { HostBuffer } from "./buffer";
import type { Scene } from "./scene";
import { computeDecimatedVisibility } from "./shadow";
import type { VisibilityOptions } from "./shadow";
import {
  reconstructVisibility,
  refineHardEdgeVisibility,
  sanitizeReconstructionOptions,
  upsampleVisibility,
} from "./shadow-reconstruct";
import {
  sanitizeAngularRadius,
  sanitizeShadowResolution,
  sanitizeShadowSamples,
  shadowDecimation,
} from "./shadow-sampling";

/** Which display-field stage produced `DisplayVisibility.display`. */
export type DisplayVisibilityStage = "raw" | "soft" | "hard" | "upsample";

export interface DisplayVisibility {
  /**
   * The raw visibility field: full resolution, or the half-resolution soft
   * raster (`decimation` 2, `ceil(W / 2) x ceil(H / 2)`).
   */
  readonly raw: HostBuffer;
  /** The render-extent field lighting/presentation consume. */
  readonly display: HostBuffer;
  /** Raw raster decimation (1 = full resolution, 2 = half resolution). */
  readonly decimation: 1 | 2;
  /** The display-field stage that ran (`raw` = reconstruction bypassed). */
  readonly stage: DisplayVisibilityStage;
}

/**
 * The CPU display-visibility chain shared by `lightScene` and the WASM
 * fallback — the same branch the GPU pipeline takes:
 *
 * - soft path + `resolution: "half"` -> half-resolution raw march, then the
 *   mandatory upsample (`upsampleVisibility`, even with reconstruction
 *   disabled);
 * - otherwise the full-resolution raw march, then the soft value-bilateral
 *   reconstruction (soft path) or the hard ring refinement (hard path) when
 *   reconstruction is enabled with a positive radius, else the raw field.
 */
export function computeDisplayVisibility(
  scene: Scene,
  height: HostBuffer,
  options: VisibilityOptions = {},
): DisplayVisibility {
  const angularRadius = sanitizeAngularRadius(
    typeof scene.light.angularRadius === "number" ? scene.light.angularRadius : undefined,
  );
  const samples = sanitizeShadowSamples(options.samples);
  const softActive = angularRadius > 0 && samples > 1;
  const decimation = shadowDecimation(
    angularRadius,
    samples,
    sanitizeShadowResolution(options.resolution),
  );
  const raw = computeDecimatedVisibility(scene, height, options, decimation);
  const guidance = { objectId: options.objectId, dpr: options.dpr };
  if (decimation === 2) {
    return {
      raw,
      display: upsampleVisibility(raw, height, guidance, options.reconstruction),
      decimation,
      stage: "upsample",
    };
  }
  const reconstruction = sanitizeReconstructionOptions(options.reconstruction, options.dpr);
  if (!reconstruction.enabled || reconstruction.radiusTexels <= 0) {
    return { raw, display: raw, decimation, stage: "raw" };
  }
  if (softActive) {
    return {
      raw,
      display: reconstructVisibility(raw, height, guidance, options.reconstruction),
      decimation,
      stage: "soft",
    };
  }
  return { raw, display: refineHardEdgeVisibility(raw), decimation, stage: "hard" };
}

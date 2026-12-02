import type { HostBuffer } from "./buffer";
import type { Scene } from "./scene";
import { computeVisibility } from "./shadow";
import type { VisibilityOptions } from "./shadow";
import { refineHardEdgeVisibility, sanitizeReconstructionOptions } from "./shadow-reconstruct";
import { sanitizeAngularRadius, sanitizeShadowSamples } from "./shadow-sampling";

/** Which display-field stage produced `DisplayVisibility.display`. */
export type DisplayVisibilityStage = "raw" | "hard";

export interface DisplayVisibility {
  /** The raw (render-resolution) sweep visibility field. */
  readonly raw: HostBuffer;
  /** The render-extent field lighting/presentation consume. */
  readonly display: HostBuffer;
  /** Always 1 since phase 3-1 (the half-resolution raster was removed). */
  readonly decimation: 1;
  /** The display-field stage that ran (`raw` = no post-process). */
  readonly stage: DisplayVisibilityStage;
}

/**
 * The CPU display-visibility chain shared by `lightScene` and the WASM
 * fallback — the same branch the GPU pipeline takes:
 *
 * - the sweep visibility at render resolution (`computeVisibility`);
 * - hard path with reconstruction enabled and a positive radius: the #53
 *   ring edge refinement (`refineHardEdgeVisibility`);
 * - otherwise (soft path, or reconstruction disabled) the raw field. Soft
 *   sweeps are noise-free, so the soft bilateral filter no longer runs.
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
  const raw = computeVisibility(scene, height, options);
  const reconstruction = sanitizeReconstructionOptions(options.reconstruction, options.dpr);
  if (softActive || !reconstruction.enabled || reconstruction.radiusTexels <= 0) {
    return { raw, display: raw, decimation: 1, stage: "raw" };
  }
  return { raw, display: refineHardEdgeVisibility(raw), decimation: 1, stage: "hard" };
}

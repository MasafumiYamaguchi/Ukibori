/**
 * A light at a finite position, for shading only.
 *
 * The scene's directional light describes a source infinitely far away, so a
 * flat receiver is lit uniformly. Placing the light at a position makes the
 * incident direction and the irradiance vary per pixel: surfaces near the
 * light are brighter and a glossy plane shows a highlight under it.
 *
 * Scope: this changes the direct diffuse/specular terms only. Cast shadows
 * keep the scene's single light direction (a parallel approximation), and
 * receivers are treated as lying on the base plane (z = 0), which holds while
 * the light is much higher than the relief.
 */
export interface PointLightOptions {
  /** Scene units; `z` is the height above the base plane and must be > 0. */
  readonly position: { readonly x: number; readonly y: number; readonly z: number };
}

export interface EffectivePointLight { readonly x: number; readonly y: number; readonly z: number }

/** f32-packed position, or undefined when absent or not a usable light. */
export function sanitizePointLight(light: PointLightOptions | undefined): EffectivePointLight | undefined {
  const p = light?.position;
  if (!p) return undefined;
  const x = Math.fround(p.x), y = Math.fround(p.y), z = Math.fround(p.z);
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && z > 0 ? { x, y, z } : undefined;
}

export interface PointLightSample { lx: number; ly: number; lz: number; attenuation: number }

/**
 * Direction toward the light and inverse-square falloff at a base-plane point.
 * The falloff is normalized to 1 directly under the light, so `intensity`
 * keeps its directional meaning there.
 */
export function samplePointLight(light: EffectivePointLight, px: number, py: number): PointLightSample {
  const dx = light.x - px, dy = light.y - py, dz = light.z;
  const d2 = dx * dx + dy * dy + dz * dz;
  const inv = 1 / Math.sqrt(d2);
  return { lx: dx * inv, ly: dy * inv, lz: dz * inv, attenuation: (dz * dz) / d2 };
}

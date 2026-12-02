export { UkiboriDom } from "./dom-layer";
export {
  AdaptiveQualityController,
  DEFAULT_SETTLE_MS,
  estimateRefreshPeriod,
  renderQualityForTier,
  resolveAdaptiveQuality,
  snapRefreshPeriod,
} from "./adaptive-quality";
export type {
  AdaptiveQualityMode,
  AdaptiveQualityOptions,
  AdaptiveQualitySetting,
  AdaptiveQualityState,
  AdaptiveQualityTier,
} from "./adaptive-quality";
export type { DomGpuAdapterLike, DomGpuSource, DomLightPosition, UkiboriDomOptions } from "./dom-layer";
export { SurfaceRegistry } from "./registry";
export type { SurfaceEntry } from "./registry";
export { assertValidId } from "./registry";
export {
  OverlayCanvas,
  OVERLAY_ATTR,
  SURFACE_ATTR,
  STAGE_ATTR,
  STYLE_ATTR,
  acquireStageAttribute,
  ensureOverlayStylesheet,
  isManagedMutation,
  releaseStageAttribute,
  restoreSurface,
  suppressSurface,
} from "./overlay";
export type { Overlay } from "./overlay";
export { compositeSurfaceImage, DEFAULT_SHADOW_ALPHA, DEFAULT_SHADOW_COLOR } from "./compositor";
export type { CompositeInput } from "./compositor";
export { buildScene } from "./scene-builder";
export type { BuildSceneInput } from "./scene-builder";
export { rasterizeSvgPath, validateSvgPathShape, svgPathRasterKey } from "./svg-path";
export { computeRegion, renderTargetSize, sanitizeDpr, viewportRectToDocument } from "./coords";
export type { ViewportRect } from "./coords";
export {
  geometriesEqual,
  measureSurfaceElement,
  readComputedBorderRadius,
  readPageScroll,
  readViewportRect,
} from "./measure";
export type {
  CompositeOptions,
  DomBackend,
  DomDebugState,
  DomEnvironmentState,
  DomGpuFrameState,
  DomLightState,
  DomRenderBackend,
  DomRenderPhases,
  DomShadowOptions,
  DomShape,
  DomSurfaceOptions,
  MeasuredGeometry,
  Region,
  SurfaceImage,
  SvgPathShape,
} from "./types";

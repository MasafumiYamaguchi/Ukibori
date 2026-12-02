export { sanitizeBasePlane, basePlaneMaterial } from "./base-plane";
export { applyFinish, sanitizeFinish, scaleFinish, finishActive, ambientOcclusionAt, ambientOcclusionField, createFinishCache } from "./finish";
export type { FinishOptions, EffectiveFinish, FinishCache } from "./finish";
export { FinishPass } from "./gpu/finish-pass";
export { FINISH_AO_WGSL, FINISH_AO_APPLY_WGSL, FINISH_AA_WGSL } from "./gpu/finish-wgsl";
export { sanitizePointLight, samplePointLight } from "./point-light";
export type { PointLightOptions, EffectivePointLight } from "./point-light";
export type { BasePlaneOptions } from "./base-plane";

export type {
  BackendCapabilities,
  BufferData,
  BufferFormat,
  BufferSpec,
  LinearRgb,
  RenderBackend,
  RenderBuffer,
  Vec2,
  Vec3,
} from "./types";
export {
  COLOR_SPEC,
  HEIGHT_SPEC,
  NORMAL_SPEC,
  OBJECT_ID_SPEC,
  VISIBILITY_SPEC,
} from "./types";
export {
  clamp,
  isFiniteNumber,
  isValidVec2,
  isValidVec3,
  lerp,
  normalizeVec3,
  saturatingAdd,
  saturatingMul,
  saturatingMulF32,
  F32_MAX,
} from "./math";
export {
  HostBuffer,
  assertValidSpec,
  byteLength,
  elementSize,
  readBufferData,
  readElement,
  sampleLine,
} from "./buffer";
export { CpuBackend } from "./backend/cpu";
export { WebGpuBackend, createWebGpuBackend, isWebGpuSupported } from "./backend/webgpu";
export {
  DEFAULT_KERNEL_CACHE_KEY,
  DEFAULT_WASM_PAGE_BYTES,
  NORMAL_KERNEL_GUARD_BYTES,
  NORMAL_KERNEL_INPUT_BASE,
  NORMAL_KERNEL_INPUT_BYTES_PER_TEXEL,
  NORMAL_KERNEL_MAX_TEXELS,
  NORMAL_KERNEL_OUTPUT_BYTES_PER_TEXEL,
  NORMAL_KERNEL_WORK_BYTES_PER_TEXEL,
  WasmNormalKernel,
  decodeDefaultModule,
  resetKernelLoadCache,
} from "./wasm/kernel";
export type {
  WasmKernelLoadOptions,
  WasmKernelStats,
  WasmNormalComputeResult,
} from "./wasm/kernel";
export {
  DEFAULT_PROBE_BUDGET_MS,
  DEFAULT_PROBE_HEIGHT,
  DEFAULT_PROBE_ITERATIONS,
  DEFAULT_PROBE_WIDTH,
  WASM_BENEFIT_MARGIN,
  resetWasmSelectionCache,
  selectWasmBackend,
} from "./wasm/selection";
export type { WasmSelectionOptions, WasmSelectionReport } from "./wasm/selection";
export { WasmCpuBackend } from "./wasm/backend";
export { WasmCpuPipeline } from "./wasm/pipeline";
export type {
  WasmPipelineOptions,
  WasmRenderRequest,
  WasmRenderResult,
  WasmStageProvenance,
} from "./wasm/pipeline";
export {
  ABI_MAGIC,
  ABI_VERSION,
  ALPHA_FORMAT_F32,
  ALPHA_FORMAT_U8,
  FLAG_CASTS_SHADOW,
  FLAG_RECEIVES_SHADOW,
  GPU_USAGE_STAGING_BUFFER,
  GPU_USAGE_STORAGE_BUFFER,
  HEADER_SIZE,
  MASK_STRIDE,
  MATERIAL_STRIDE,
  PROFILE_BEVEL,
  PROFILE_FLAT,
  SCENE_FLAG_DEFAULT,
  SCENE_FLAG_KNOWN_MASK,
  SCENE_FLAG_ORIGIN_TOP_LEFT,
  SCENE_FLAG_Y_DOWN,
  SHAPE_MASK,
  SHAPE_ROUNDED_RECT,
  SURFACE_STRIDE,
  sceneSectionLayout,
  texelCenterToLogical,
} from "./gpu/layout";
export type { EncodedHeader, SceneSectionLayout } from "./gpu/layout";
export { encodeScene, parseHeader } from "./gpu/encode";
export type { EncodedScene } from "./gpu/encode";
export { validateEncodedScene } from "./gpu/validate";
export type { ValidationResult } from "./gpu/validate";
export { SceneUploader, assertBoundedSceneStructure } from "./gpu/uploader";
export type {
  GpuBufferLike,
  GpuQueueLike,
  GpuUploadDeviceLike,
  SceneBindings,
  UploadBinding,
  UploadStats,
} from "./gpu/uploader";
export { WGSL_LAYOUT } from "./gpu/wgsl";
export {
  COMPOSE_CASTER_HEIGHT_WGSL,
  COMPOSE_COVERAGE_WGSL,
  COMPOSE_HEIGHT_WGSL,
  COMPOSE_MATERIAL_ID_WGSL,
  COMPOSE_OBJECT_ID_WGSL,
  HEIGHT_PASS_PARAMS_BYTE_LENGTH,
  MASK_META_CANDIDATE_BASE,
  MASK_META_FULL_SENTINEL,
  MASK_META_STRIDE,
  MASK_SDF_WGSL,
  WORKGROUP_SIZE,
} from "./gpu/height-pass-wgsl";
export {
  COMPUTE_STAGE_VISIBILITY,
  GPU_USAGE_UNIFORM,
  HEIGHT_PASS_OUTPUT_USAGE,
  HeightPass,
} from "./gpu/height-pass";
export type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuBufferBindingLike,
  GpuCommandBufferLike,
  GpuCommandEncoderLike,
  GpuComputeDeviceLike,
  GpuComputePassEncoderLike,
  GpuComputePipelineLike,
  GpuLimitsLike,
  GpuPipelineLayoutLike,
  GpuShaderModuleLike,
  HeightPassDispatchStats,
  HeightPassLastDispatch,
  HeightPassOutputBinding,
  HeightPassOutputFormat,
  HeightPassOutputs,
  HeightPassProvenance,
  HeightPassSnapshot,
  HeightPassSubstageTimestamps,
} from "./gpu/height-pass";
export {
  NORMAL_OUTPUT_BYTES_PER_TEXEL,
  NORMAL_PARAMS_BYTE_LENGTH,
  NORMAL_PASS_WGSL,
  NORMAL_WORKGROUP_SIZE,
} from "./gpu/normal-pass-wgsl";
export {
  NORMAL_PASS_OUTPUT_USAGE,
  NormalPass,
  normalHeightBindingFromHeightPass,
  sanitizeNormalOptions,
} from "./gpu/normal-pass";
export type {
  NormalEffectiveOptions,
  NormalHeightBinding,
  NormalOutputBinding,
  NormalPassDispatchStats,
  NormalPassInput,
  NormalPassLastDispatch,
  NormalPassSnapshot,
} from "./gpu/normal-pass";
export {
  MAX_SHADOW_STEP_COUNT,
  SHADOW_OUTPUT_BYTES_PER_TEXEL,
  SHADOW_PARAMS_BYTE_LENGTH,
  SHADOW_FINALIZE_WGSL,
  SHADOW_TILE,
  SHADOW_PACK_WGSL,
  SHADOW_PACK_DECIMATED_WGSL,
  SHADOW_UPSAMPLE_WGSL,
  shadowFinalizeWgsl,
  SHADOW_SWEEP_WGSL,
  SHADOW_WORKGROUP_SIZE,
} from "./gpu/shadow-pass-wgsl";
export {
  SHADOW_PASS_OUTPUT_USAGE,
  ShadowPass,
  sanitizeShadowOptions,
  shadowHeightBindingsFromHeightPass,
} from "./gpu/shadow-pass";
export type {
  ShadowEffectiveOptions,
  ShadowFieldBinding,
  ShadowOutputBinding,
  ShadowPassDispatchStats,
  ShadowPassInput,
  ShadowPassLastDispatch,
  ShadowPassSnapshot,
  ShadowSanitizeContext,
} from "./gpu/shadow-pass";
export {
  RECONSTRUCTION_MODE_HARD,
  RECONSTRUCTION_MODE_SOFT,
  RECONSTRUCTION_OUTPUT_BYTES_PER_TEXEL,
  RECONSTRUCTION_PARAMS_BYTE_LENGTH,
  RECONSTRUCTION_PASS_WGSL,
  RECONSTRUCTION_WORKGROUP_SIZE,
} from "./gpu/reconstruction-pass-wgsl";
export {
  RECONSTRUCTION_PASS_OUTPUT_USAGE,
  ReconstructionPass,
  lightingVisibilityBindingFromReconstructionPass,
  presentationVisibilityBindingFromReconstructionPass,
} from "./gpu/reconstruction-pass";
export type {
  ReconstructionOutputBinding,
  ReconstructionPassDispatchStats,
  ReconstructionPassInput,
  ReconstructionPassLastDispatch,
  ReconstructionPassSnapshot,
} from "./gpu/reconstruction-pass";
export {
  LIGHTING_OUTPUT_BYTES_PER_TEXEL,
  LIGHTING_PARAMS_BYTE_LENGTH,
  LIGHTING_PASS_WGSL,
  LIGHTING_WORKGROUP_SIZE,
} from "./gpu/lighting-pass-wgsl";
export {
  DEFAULT_AMBIENT,
  LIGHTING_PASS_OUTPUT_USAGE,
  LightingPass,
  lightingMaterialIdBindingFromHeightPass,
  lightingNormalBindingFromNormalPass,
  lightingVisibilityBindingFromShadowPass,
  sanitizeAmbient,
} from "./gpu/lighting-pass";
export type {
  LightingFieldBinding,
  LightingOutputBinding,
  LightingPassDispatchStats,
  LightingPassInput,
  LightingPassLastDispatch,
  LightingPassOptions,
  LightingPassSnapshot,
} from "./gpu/lighting-pass";
export {
  UkiboriRenderer,
  createRenderer,
  testPatternBytes,
} from "./renderer";
export type {
  CreatedRenderer,
  CreateRendererOptions,
  Quality,
  RendererOptions,
} from "./renderer";
export { toCategoryRgba, toPpmBytes, toRgbaBytes } from "./debug/export";
export type { DebugMode, RgbaImage, ToRgbaOptions } from "./debug/export";
export { DEFAULT_LIGHT_DIRECTION, createScene, isHeightProfile, isShape } from "./scene";
export type {
  DirectionalLight,
  HeightProfile, ProfileCurve,
  MaskSource,
  MaterialRef,
  Scene,
  SceneInput,
  Shape,
  SurfaceNode,
} from "./scene";
export { evaluateProfile } from "./profile";
export {
  composeCasterHeightField,
  composeSdfHeightField,
  generateSdfDebug,
  maskSurfaceHeight,
  roundedRectSdf,
  roundedRectSurfaceHeight,
  surfaceHeight,
} from "./geometry";
export type { SdfDebugBuffers } from "./geometry";
export { computeMaskSdf, getMaskSdf, maskFromAscii, sampleMaskSdfAt } from "./mask";
export type { MaskSdf } from "./mask";
export {
  DEFAULT_ENVIRONMENT_INTENSITY,
  DEFAULT_ENVIRONMENT_SHARE,
  DEFAULT_EXPOSURE,
  accumulateLinear,
  applyExposure,
  evaluateEnvironment,
  sanitizeEnvironment,
  sanitizeExposure,
} from "./environment";
export type { EnvironmentLight, EnvironmentResult } from "./environment";
export { computeNormals, lightScene, shadeHeightField, shadePreparedFields, directLightContribution, directLightContributionChannel } from "./lighting";
export type {
  LightingBuffers,
  LightingOptions,
  NormalOptions,
  PreparedFieldShadeInput,
  PreparedFieldShadingBuffers,
  ShadeInput,
} from "./lighting";
export {
  computeVisibility,
  defaultShadowMaxDistance,
  marchShadowRay,
  prepareShadowContext,
  sampleHeightAt,
  traceShadowRay,
} from "./shadow";
export type { ShadowContext, ShadowMarchSample, ShadowOptions, ShadowRayResult, VisibilityOptions } from "./shadow";
export {
  DEFAULT_RECONSTRUCTION_RADIUS,
  MAX_RECONSTRUCTION_RADIUS,
  MAX_RECONSTRUCTION_RADIUS_TEXELS,
  RECONSTRUCTION_HEIGHT_GATE,
  RECONSTRUCTION_VALUE_SIGMA,
  RING_EDGE_MIN_ARC,
  RING_EDGE_TRANSITIONS,
  SUPPORTED_DISPLAY_DPR_MAX,
  reconstructVisibility,
  refineHardEdgeVisibility,
  sanitizeReconstructionOptions,
} from "./shadow-reconstruct";
export { computeDisplayVisibility } from "./shadow-display";
export type { DisplayVisibility, DisplayVisibilityStage } from "./shadow-display";
export type {
  ReconstructVisibilityOptions,
  ShadowReconstructionEffectiveOptions,
  ShadowReconstructionOptions,
} from "./shadow-reconstruct";
export {
  ALLOWED_SHADOW_SAMPLES,
  DEFAULT_SHADOW_SAMPLES,
  SHADOW_MAX_SAMPLES,
  SHADOW_SWEEP_ELEVATIONS,
  computeShadowSweepDirections,
  planShadowSweeps,
  sanitizeAngularRadius,
  sanitizeShadowSamples,
} from "./shadow-sampling";
export type {
  ShadowResolution,
  ShadowSweepDirection,
  ShadowSweepFramePlan,
  ShadowSweepPlan,
} from "./shadow-sampling";
export {
  BASE_MATERIAL,
  DEFAULT_IOR,
  MATERIAL_PRESETS,
  resolveMaterial,
  sanitizeMaterial,
  sanitizeMaterialTable,
} from "./material";
export type { Material } from "./material";
export {
  brdfDirect,
  dGgx,
  dielectricF0,
  f0ForMaterial,
  fresnelSchlick,
  ggxAlpha,
  smithGgxVisibility,
} from "./brdf";
export type { BrdfResult } from "./brdf";
export {
  NO_OWNER,
  composeHeightField,
  flatRoundedRectHeight,
  sceneMaterials,
} from "./compose";
export type { ComposeOptions, ComposeResult, SurfaceHeightAt, TieBreak } from "./compose";
export {
  DEFAULT_SHADOW_ALPHA,
  DEFAULT_SHADOW_COLOR,
compositePixelBytes,
compositeShadowAlphaByte,
compositeShadowPremultipliedBytes,
compositeShadowPremultipliedStrengthBytes,
sanitizeCompositeOptions,
} from "./gpu/composite";
export type { CompositeOptions, EffectiveCompositeOptions } from "./gpu/composite";
export { PRESENTATION_PARAMS_BYTE_LENGTH, PRESENTATION_PASS_WGSL } from "./gpu/presentation-pass-wgsl";
export {
  FRAGMENT_STAGE_VISIBILITY,
  GPU_USAGE_RENDER_ATTACHMENT,
  PRESENTATION_ALPHA_MODE,
  PRESENTATION_COLOR_SPACE,
  PresentationPass,
  presentationColorBindingFromLightingPass,
  presentationObjectIdBindingFromHeightPass,
  presentationVisibilityBindingFromShadowPass,
} from "./gpu/presentation-pass";
export type {
  Canvas8BitFormat,
  GpuCanvasConfigurationLike,
  GpuCanvasContextLike,
  GpuPresentationDeviceLike,
  GpuPresentationEncoderLike,
  GpuPresentationLimitsLike,
  GpuRenderPassEncoderLike,
  GpuRenderPipelineLike,
  GpuTextureLike,
  GpuTextureViewLike,
  PresentationInputBinding,
  PresentationPassInput,
  PresentationPassSnapshot,
  PresentationPassStats,
} from "./gpu/presentation-pass";
export {
  ALL_STAGES,
  REASON_STAGES,
  classifySceneChange,
  computeFrameKey,
  computeInvalidationReasons,
  fingerprintBytes,
  reportInvalidations,
  stagesForReasons,
} from "./gpu/dirty";
export type {
  FrameKey,
  InvalidationReason,
  InvalidationReport,
  PipelineStage,
} from "./gpu/dirty";
export {
  ENVIRONMENT_REGION,
  EXPOSURE_REGION,
  HEADER_GEOMETRY_REGIONS,
  LIGHT_DIRECTION_REGION,
  LIGHT_INTENSITY_REGION,
  heightInputRanges,
  heightInputsMatchScene,
  regionEqual,
  regionsEqual,
} from "./gpu/height-inputs";
export type { HeightInputRange, SceneByteRegion } from "./gpu/height-inputs";
export { GpuPipelineProfiler } from "./gpu/profiler";
export type { CumulativeProfile, FrameProfile, ProfilerStageRecord } from "./gpu/profiler";
export {
  GPU_TIMESTAMP_BUFFER_SIZE,
  GPU_TIMESTAMP_QUERY_COUNT,
  GPU_TIMESTAMP_STAGES,
  GPU_TIMESTAMP_USAGE_COPY_DST,
  GPU_TIMESTAMP_USAGE_COPY_SRC,
  GPU_TIMESTAMP_USAGE_MAP_READ,
  GPU_TIMESTAMP_USAGE_QUERY_RESOLVE,
  GpuTimestampProfiler,
} from "./gpu/timestamp-profiler";
export type {
  GpuTimestampBufferLike,
  GpuTimestampCommandBufferLike,
  GpuTimestampCommandEncoderLike,
  GpuTimestampDeviceLike,
  GpuTimestampFrame,
  GpuTimestampFrameResult,
  GpuTimestampQuerySetLike,
  GpuTimestampResultStatus,
  GpuTimestampStage,
  GpuTimestampWritesLike,
} from "./gpu/timestamp-profiler";
export {
  PARTIAL_DISPATCH_RATIO,
  PROFILE_HALO_TEXELS,
  TILE_SIZE_DEFAULT,
  TILE_SIZE_MAX,
  TILE_SIZE_MIN,
  assertBandRegion,
  bandForDirtyRect,
  binSurfaceIndices,
  bytesEqual,
  clampTileSize,
  computeTileGrid,
  diffEncodedScenes,
  expandSceneRect,
  expandTexelRect,
  planPartialScene,
  sampledShadowHaloUnion,
  sceneRectToTexelRect,
  shadowHalo,
  surfaceTexelFootprint,
  texelRectsOverlap,
  tilesOverlappingRect,
} from "./gpu/tiles";
export type {
  BandRegion,
  PartialPlan,
  PlanPartialInput,
  SceneDiffResult,
  SceneRect,
  ShadowHalo,
  TileGrid,
  TileRect,
} from "./gpu/tiles";
export {
  FULL_RENDER_QUALITY,
  RENDER_QUALITY_TIERS,
  RENDER_QUALITY_TIER_ORDER,
  effectiveBloomStride,
  isFullRenderQuality,
  sanitizeRenderQuality,
} from "./gpu/quality";
export type { EffectiveRenderQuality, GpuRenderQuality, RenderQualityTier } from "./gpu/quality";
export { GpuScenePipeline } from "./gpu/pipeline";
export type {
  GpuPipelineDeviceLike,
  GpuScenePipelineFrameStats,
  GpuScenePipelineHostPhases,
  GpuScenePipelineInput,
  GpuScenePipelineSnapshot,
  PartialPlanReport,
} from "./gpu/pipeline";

export { sanitizeEmissiveEffects, emissiveEffectsActive, scaleEmissiveEffects, renderEmissiveEffects } from "./emissive-effects";
export type { EmissiveEffectsOptions, EffectiveEmissiveEffects, EmissiveEffectFields } from "./emissive-effects";
export { EmissiveEffectsPass } from "./gpu/emissive-effects-pass";
export { CompositePass, COMPOSITE_LIT_TEXTURE_FORMAT } from "./gpu/composite-pass";
export type {
  CompositeEmissiveInput,
  CompositeFieldBuffer,
  CompositePassInput,
  CompositePassSnapshot,
  CompositePassStats,
  GpuCompositeDeviceLike,
  GpuOwnedTextureLike,
} from "./gpu/composite-pass";
export {
  COMPOSITE_BINDING,
  COMPOSITE_PARAMS_BYTE_LENGTH,
  compositeBindings,
  compositeStorageBufferCount,
  compositeVariantKey,
  compositeWgsl,
} from "./gpu/composite-pass-wgsl";
export type { CompositePhase, CompositeVariant } from "./gpu/composite-pass-wgsl";

export { sanitizeGrain, grainRoughness, GRAIN_STRETCH_MAX } from "./grain";
export type { GrainMaterial, GrainAxis, EffectiveGrain } from "./grain";

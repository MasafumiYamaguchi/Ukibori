import type { NormalOptions } from "../lighting";
import type { Scene } from "../scene";
import type { ShadowOptions } from "../shadow";
import { encodeScene } from "./encode";
import type { EncodedScene } from "./encode";
import { HeightPass } from "./height-pass";
import type { GpuComputeDeviceLike, HeightPassDispatchStats, HeightPassSnapshot } from "./height-pass";
import { LightingPass } from "./lighting-pass";
import type {
  LightingPassDispatchStats,
  LightingPassOptions,
  LightingPassSnapshot,
} from "./lighting-pass";
import { NormalPass } from "./normal-pass";
import type { NormalPassDispatchStats, NormalPassSnapshot } from "./normal-pass";
import type { Canvas8BitFormat, GpuCanvasContextLike, PresentationPassStats } from "./presentation-pass";
import { CompositePass } from "./composite-pass";
import type { CompositePassSnapshot, GpuCompositeDeviceLike } from "./composite-pass";
import { ShadowPass } from "./shadow-pass";
import type { ShadowPassDispatchStats, ShadowPassSnapshot } from "./shadow-pass";
import {
  ReconstructionPass,
  lightingVisibilityBindingFromReconstructionPass,
} from "./reconstruction-pass";
import type {
  ReconstructionPassDispatchStats,
  ReconstructionPassSnapshot,
} from "./reconstruction-pass";
import { SceneUploader } from "./uploader";
import type { GpuBufferLike, UploadStats } from "./uploader";
import { sanitizeCompositeOptions, type CompositeOptions } from "./composite";
import { sanitizeAmbient } from "./lighting-pass";
import { emissiveEffectsActive } from "../emissive-effects";
import { EmissiveEffectsPass } from "./emissive-effects-pass";
import { FinishPass } from "./finish-pass";
import {
  lightingMaterialIdBindingFromHeightPass,
  lightingNormalBindingFromNormalPass,
  lightingVisibilityBindingFromShadowPass,
} from "./lighting-pass";
import { normalHeightBindingFromHeightPass } from "./normal-pass";
import { shadowHeightBindingsFromHeightPass } from "./shadow-pass";
import {
  sanitizeAngularRadius,
  sanitizeShadowResolution,
  sanitizeShadowSamples,
  shadowDecimation,
} from "../shadow-sampling";
import {
  sanitizeReconstructionOptions,
  upsampleTapRadius,
} from "../shadow-reconstruct";
import type { ShadowReconstructionOptions } from "../shadow-reconstruct";
import {
  RECONSTRUCTION_MODE_HARD,
  RECONSTRUCTION_MODE_SOFT,
  RECONSTRUCTION_MODE_UPSAMPLE,
} from "./reconstruction-pass-wgsl";
import {
  ALL_STAGES,
  classifyFrameValueChange,
  computeFrameKey,
  fingerprintSceneBody,
  reportInvalidations,
  reportInvalidationsForSceneReasons,
} from "./dirty";
import type { FrameKey, InvalidationReason, InvalidationReport, PipelineStage } from "./dirty";
import { FRAME_VALUES_BYTE_LENGTH, FRAME_VALUES_OFFSET, writeFrameValues } from "./encode";
import { HEADER_SIZE, sceneSectionLayout } from "./layout";
import {
  ENVIRONMENT_REGION,
  EXPOSURE_REGION,
  LIGHT_ANGULAR_RADIUS_REGION,
  LIGHT_COLOR_REGION,
  LIGHT_DIRECTION_REGION,
  LIGHT_INTENSITY_REGION,
  regionEqual,
} from "./height-inputs";
import type { SceneByteRegion } from "./height-inputs";
import { revalidatePatchedScene, revokeValidatedScene, validateSceneOnce } from "./validate";
import type { ValidatedSceneToken } from "./validate";
import { FrameCommandRecorder } from "./frame-recorder";
import { sanitizeBasePlane } from "../base-plane";
import { GpuPipelineProfiler } from "./profiler";
import type { CumulativeProfile, FrameProfile, ProfilerStageRecord } from "./profiler";
import { GpuTimestampProfiler } from "./timestamp-profiler";
import type {
  GpuTimestampCommandEncoderLike,
  GpuTimestampDeviceLike,
  GpuTimestampFrame,
  GpuTimestampFrameResult,
  GpuTimestampStage,
} from "./timestamp-profiler";
import { bytesEqual, computeTileGrid, planPartialScene } from "./tiles";
import type { BandRegion, PartialPlan } from "./tiles";
import { parseHeader } from "./encode";

/**
 * #31 `GpuScenePipeline` — the #29 full-chain orchestrator rebuilt around
 * the small explicit invalidation dependency graph (`gpu/dirty.ts`):
 *
 * ```text
 * encodeScene -> SceneUploader -> HeightPass -> NormalPass -> ShadowPass
 *             -> ShadowReconstructionPass (#43) -> CompositePass (phase 2-2)
 * ```
 *
 * The #43 reconstruction stage consumes the #41 raw visibility field plus
 * the retained height/ownership fields and feeds the reconstructed field to
 * lighting/presentation. Its kernel follows the shadow path: the soft
 * value-bilateral reconstruction (mode 0) for a full-resolution soft raster,
 * the #53 hard ring-rule refinement (mode 1) for the hard path, and the
 * upsample (mode 2) for the half-resolution soft raster (`resolution:
 * "half"`, the default). Modes 0/1 are BYPASSED (never dispatched, raw
 * visibility consumed directly) when the effective radius is 0 or
 * `reconstruction.enabled === false`; mode 2 always runs because the
 * half-resolution raster must be brought back to the render extent.
 *
 * ## Retained resources
 *
 * Pipelines, bind groups, buffers, textures and samplers are RETAINED
 * across unchanged frames. `render()` compares stable canonical
 * fingerprints of the effective frame inputs (encoded scene bytes + DPR +
 * sanitized options; see `computeFrameKey`) against the previous frame and
 * executes ONLY the dirty stages and their downstream dependencies:
 *
 * - byte-identical frame -> NO upload, NO compute dispatch, NO
 *   presentation; the canvas keeps the previously presented frame. The
 *   caller can request a retained re-presentation with `repaint: true`
 *   (presentation stage only, from retained outputs).
 * - height-input scene change (geometry/mask/material-id/flags/extent) ->
 *   the full chain (upload through presentation), with the #32 partial
 *   geometry planning where valid. The fingerprint only accelerates the
 *   decision; the SEMANTIC classification runs on the EXACT bytes.
 * - light-direction change -> upload, shadow, lighting, presentation; the
 *   height/normal fields stay retained (their exact height-dependent
 *   inputs are re-validated by the shadow/lighting passes before reuse).
 * - light-intensity / environment / exposure / material-table VALUE
 *   changes -> upload, lighting, presentation; height, normal and shadow
 *   stay retained.
 * - normal/shadow/lighting option changes -> only the affected pass(es)
 *   and their downstream dependencies re-run (provenance is unchanged).
 * - composite/debug target changes -> presentation only.
 * - unknown ABI mutation / fingerprint collision with different bytes ->
 *   conservative full chain (a hash never authorizes a skip or a reuse).
 *
 * ## Phase 2-2: the composite stage
 *
 * The scheduler stages `lighting` and `presentation` are still the
 * invalidation units, but no lighting color buffer is written on the
 * default path: `CompositePass` shades every pixel (the shared
 * `shadeTexel`), applies the retained occlusion factor, the emissive apply
 * and the bloom vertical gather, composes the floor shadow and writes the
 * swapchain in ONE fullscreen render pass. With anti-aliasing on it is two
 * render passes (lighting + AO into an `r32uint` texture, then AA + effects
 * + floor into the swapchain), because the AA reads the lit neighborhood.
 * The geometry-only inputs (AO factor, emissive light term, bloom
 * horizontal pass) are still computed by `FinishPass` / `EmissiveEffectsPass`
 * compute kernels and retained. The composite always draws the whole frame
 * (a #32 partial frame updates only the fields inside its band). The #28
 * lighting compute pass (color + debug fields, with the #32 band dispatch)
 * runs only when `debugLightingOutputs` is set. GPU timing: the `composite`
 * timestamp stage spans the retained kernels that run on the frame and the
 * render pass(es).
 *
 * ## Phase 1: one submission, validate once, retained geometry-only results
 *
 * - Every executed stage of a frame is recorded into ONE command encoder
 *   and submitted once (`FrameCommandRecorder`); the timestamp-query
 *   resolve rides in the same command buffer. Limit-split chunk dispatches
 *   still flush per chunk (queue-ordered uniform rewrites).
 * - The frame's encoded scene is strictly validated once
 *   (`validateSceneOnce`, or `revalidatePatchedScene` for the patched
 *   frame-value/material bytes) and the token is handed to every stage.
 * - When no geometry changed, the RETAINED encoded bytes object is kept and
 *   only the changed header frame values / material values are copied into
 *   it and uploaded (`SceneUploader.uploadRanges`); object-identity
 *   provenance therefore never needs the cross-scene height-input re-check.
 * - `input.geometryGeneration` (caller-guaranteed unchanged geometry) skips
 *   the full encode, fingerprint and diff entirely (see `acquireScene`).
 * - Geometry-only GPU results are retained across light-only frames: the
 *   shadow caster tile bounds (per HeightPass provenance), the AO factor
 *   (height generation), the emissive light term and the bloom horizontal
 *   pass (`retainedResultKeys`). The lighting pass's debug diffuse/specular
 *   fields are not written unless `debugLightingOutputs` is set.
 *
 * ## #32 conservative tile planning (partial recompute)
 *
 * When a frame invalidates the FULL chain because of a height-input scene
 * change, the deterministic planner (`gpu/tiles.ts`) diffs the EXACT
 * retained bytes against the fresh encoding (never the hash alone),
 * derives the dirty scene rect (added/removed/changed surfaces plus mask
 * references), expands it by the shadow receiver halo (down-light of every
 * changed region by the effective shadow maxDistance) and the 1-texel
 * profile/normal halo, and bins it into the explicit tile grid
 * (`input.tileSize`, default 64). The four compute passes then dispatch
 * ONLY the full-width band covering the dirty tiles (each pass packs the
 * band into its params uniform; the in-shader guard `regionEnd != 0 &&
 * g >= regionEnd` keeps dispatch padding from ever touching a retained
 * texel). Outputs outside the band stay retained and every pass shares
 * the fresh per-dispatch provenance token. Light/environment/exposure,
 * material-table VALUE, viewport and unknown mutations do NOT take the
 * partial path (height is retained, so there is no dirty geometry region);
 * it is chosen only when the band covers at most half the frame
 * (`PARTIAL_DISPATCH_RATIO`, a deterministic coverage ratio — never a
 * timing). The per-frame `planning` report exposes the decision, reason,
 * tile/dirty counts, ACTUAL height-stage candidate/culled surfaces and the
 * planner's own host wall-clock overhead.
 *
 * Each `render()` reports the invalidation reasons, the executed/skipped
 * stage sets, per-stage statistics, a per-frame profile and the cumulative
 * profiler totals. Host durations remain explicitly labeled `hostMs`;
 * when the device exposes the optional `timestamp-query` feature, the
 * asynchronous `gpuTiming` result contains actual per-pass GPU durations.
 *
 * ## Contract (unchanged from #29)
 *
 * - The render input is the existing `Scene`, DPR, normal/shadow/lighting
 *   and composite options. No public scene/material redesign.
 * - The canvas backing store is resized to the encoded render extent before
 *   presentation. CSS positioning/size remains a DOM-layer responsibility.
 * - Every downstream binding is derived through the existing public helpers
 *   so per-dispatch provenance is current on every executed frame.
 * - `render()` returns structured per-pass dispatch statistics plus the
 *   scheduler report and profiling; no host copies of intermediate/final
 *   pixel data are ever exposed.
 * - `present()` re-presents the last rendered frame WITHOUT re-running the
 *   compute passes (the #29 presentation-only benchmark seam).
 * - `dispose()` disposes in reverse ownership order (presentation ->
 *   lighting -> shadow -> normal -> height -> uploader), never destroys
 *   foreign canvas/device resources twice, and leaves no usable stale
 *   snapshot after disposal or device loss. Resource recovery is explicit:
 *   construct a fresh pipeline with a fresh device/context (the context
 *   recovery seam); nothing is retained beyond the owning pipeline.
 *
 * ## Structural device interface
 *
 * `GpuPipelineDeviceLike` is the intersection of the compute-pass mirror
 * (`GpuComputeDeviceLike`) and the presentation mirror
 * (`GpuCompositeDeviceLike`, the presentation mirror plus the optional
 * `createTexture` for the AA intermediate): the real `GPUDevice` satisfies both (the
 * cast happens at the harness boundary; the Node test mock implements the
 * same surface). The canvas target format is resolved ONCE by the caller
 * from `navigator.gpu.getPreferredCanvasFormat()` at the real API boundary
 * and validated by the presentation pass; the pipeline never calls
 * `navigator.gpu` or a fabricated context method itself.
 */

export type GpuPipelineDeviceLike = GpuComputeDeviceLike & GpuCompositeDeviceLike;

export interface GpuScenePipelineInput {
  /** the EXISTING #13 scene model (no redesign) */
  readonly scene: Scene;
  /** render device pixel ratio (finite > 0; floor-extent rule like the encoder) */
  readonly dpr: number;
  /** CPU-compatible normal options; sanitized like the oracle */
  readonly normalOptions?: NormalOptions;
  /** CPU-compatible shadow options; sanitized like the oracle */
  readonly shadowOptions?: ShadowOptions;
  /** CPU-compatible lighting options (ambient); sanitized like the oracle */
  readonly lightingOptions?: Omit<LightingPassOptions, "basePlane">;
  /** CPU-compatible composite options; sanitized like the CPU compositor */
  readonly compositeOptions?: CompositeOptions;
  /** test-only: request COPY_SRC on the canvas texture usage (never production) */
  readonly debugReadback?: boolean;
  /**
   * #31: when the frame is byte-identical (fully retained), explicitly
   * re-present the retained frame from retained outputs WITHOUT re-running
   * any upload or compute dispatch. Presentation runs normally when a
   * dirty reason already includes it; this flag only adds it otherwise.
   */
  readonly repaint?: boolean;
  /**
   * #32: explicit conservative tile size (texels) for the partial-region
   * planner. Clamped into `[TILE_SIZE_MIN, TILE_SIZE_MAX]` (8..512) with a
   * documented default of 64; benchmark code may configure it. The tile
   * grid is only used for dirty-region binning and the partial/full
   * decision — it never changes the produced pixels.
   */
  readonly tileSize?: number;
  /**
   * #46 benchmark-only execution seam: force this frame's EXECUTION plan to
   * the FULL stage chain regardless of the scheduler's partial decision, so
   * a benchmark can measure a true forced-full comparator on the SAME warm
   * pipeline and state as the normal planner path (a fresh-first-frame
   * comparator has different first-use resource costs and is not a fair
   * baseline). The `planning` report keeps the REAL scheduler decision for
   * diagnostics; only the executed stage set and the dispatch region are
   * promoted to full. Production call paths never set this flag; it is
   * inert unless explicitly passed and has no effect on any other call.
   */
  readonly debugForceFull?: boolean;
  /**
   * Caller-maintained GEOMETRY GENERATION (the frame-value fast path).
   *
   * Pass a number that the caller changes whenever anything other than the
   * per-frame values may have changed: surfaces (count, order, position,
   * size, elevation, shape, profile, flags, material refs), mask CONTENT
   * (including in-place edits of a `MaskSource.alpha` array), the scene's
   * material definitions, or the scene's logical width/height. When the
   * value equals the generation of the last successful frame (and the DPR
   * and logical extent are unchanged), the pipeline trusts that the scene's
   * geometry, masks and materials are byte-identical to the retained
   * encoding and skips `encodeScene`, the scene fingerprint, the exact
   * scene diff, the full validation and the scene upload: it re-encodes
   * ONLY the header frame values (light direction / intensity / color /
   * angular radius, exposure, environment) from `scene`, classifies them
   * byte for byte and uploads just the changed header bytes. The resulting
   * invalidation reasons, executed stages and pixels are identical to the
   * normal path. Any mismatch (a different generation, DPR or extent, a
   * failed previous frame, or omitting the field) takes the normal path.
   */
  readonly geometryGeneration?: number;
  /**
   * Test/oracle seam: ALSO run the #28 lighting compute pass, which writes
   * the packed lighting color and the DEBUG fields (`color` / `diffuse` /
   * `specular` in the lighting snapshot). Off by default — since phase 2-2
   * the composite pass computes the lighting per pixel and no lighting
   * color buffer exists (`snapshot.lightingPass` is null). The presented
   * frame is identical either way.
   */
  readonly debugLightingOutputs?: boolean;
}

/**
 * #32 per-frame partial/full planning report — the deterministic tile
 * binning, dirty-region and cost-policy diagnostics plus the planner's own
 * host wall-clock time (labeled as host time, never GPU time).
 */
export interface PartialPlanReport extends PartialPlan {
  /**
   * Host wall-clock milliseconds spent inside the planner (grid, exact
   * scene diff, halo expansion, binning and the cost decision), reported
   * SEPARATELY from the submitted GPU work.
   */
  readonly planningHostMs: number;
}

export interface GpuScenePipelineFrameStats {
  readonly renderWidth: number;
  readonly renderHeight: number;
  readonly dpr: number;
  /** the #31 scheduler report: reasons + executed/skipped stages */
  readonly invalidation: InvalidationReport;
  /**
   * #46 benchmark-only seam marker: true ONLY when this frame's execution
   * was elevated to the full stage chain via `debugForceFull` (the
   * invalidation reasons list is never extended with a fake reason).
   */
  readonly executionForcedFull: boolean;
  /**
   * How this frame obtained its encoded scene: `"frame-values"` = the
   * `geometryGeneration` fast path (header frame values only), `"retained"`
   * = full encode whose geometry/material bytes matched the retained scene
   * (only changed header/material bytes patched and uploaded), `"encoded"`
   * = a fresh full encoding (first frame / geometry / viewport change).
   */
  readonly sceneSource: "frame-values" | "retained" | "encoded";
  /**
   * #32 deterministic partial/full planning report: tile size/count, dirty
   * tile/texel counts, ACTUAL height-stage candidate/culled surface counts
   * (on a partial frame the height compose shaders genuinely iterate only
   * the band's candidate ORIGINAL indices via the reused maskMeta bin; the
   * normal/shadow/lighting stages perform no per-texel surface iteration),
   * the decision and its reason, and the planner's host wall-clock
   * overhead.
   */
  readonly planning: PartialPlanReport;
  readonly upload: UploadStats;
  readonly height: HeightPassDispatchStats;
  readonly normal: NormalPassDispatchStats;
  readonly shadow: ShadowPassDispatchStats;
  /**
   * #43 reconstruction-stage statistics: zeroed activity when the stage was
   * skipped or BYPASSED (a full-resolution frame with `enabled: false` or a
   * zero radius never dispatches the filter; the half-resolution soft raster
   * always dispatches its upsample — see `reconstructionActive`).
   */
  readonly reconstruction: ReconstructionPassDispatchStats;
  /** whether the frame consumed the reconstructed (true) or raw (false) visibility */
  readonly reconstructionActive: boolean;
  readonly lighting: LightingPassDispatchStats;
  readonly presentation: PresentationPassStats;
  /** per-frame profiling (allocations, uploaded bytes, dispatches, timings) */
  readonly frame: FrameProfile;
  /** cumulative profiling across every successful render()/present() */
  readonly totals: CumulativeProfile;
  /**
   * Host wall-clock breakdown of this `render()` call (debug/benchmark
   * statistics only; labeled HOST time, never GPU time). The per-stage
   * command-encoding/upload time stays in `frame.passDurations`.
   */
  readonly hostPhases: GpuScenePipelineHostPhases;
  /**
   * Actual GPU pass durations resolved asynchronously from WebGPU timestamp
   * queries. Always fulfills: unsupported/no-work/failure are explicit
   * statuses and never masquerade as zero-duration GPU work.
   */
  readonly gpuTiming: Promise<GpuTimestampFrameResult>;
}

/** Host wall-clock ms of the pipeline's own bookkeeping around the stages. */
export interface GpuScenePipelineHostPhases {
  /** `encodeScene()`: scene -> canonical bytes (frame-value path: header values only) */
  readonly encodeMs: number;
  /** `computeFrameKey()`: scene fingerprint + option keys */
  readonly fingerprintMs: number;
  /** invalidation report + exact-byte collision check (scene diff) */
  readonly classifyMs: number;
  /** partial/full planning (same value as `planning.planningHostMs`) */
  readonly planningMs: number;
  /** every executed stage incl. upload (sum of `frame.passDurations`, plus glue) */
  readonly stagesMs: number;
  /** profiler commit + timestamp resolve submission */
  readonly finalizeMs: number;
  /** the whole `render()` call */
  readonly totalMs: number;
}

export interface GpuScenePipelineSnapshot {
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
  readonly heightPass: HeightPassSnapshot;
  readonly normalPass: NormalPassSnapshot;
  readonly shadowPass: ShadowPassSnapshot;
  /**
   * #43 reconstruction snapshot; null when the frame bypassed the stage
   * (a full-resolution raster with `enabled: false` or a zero radius) —
   * lighting/presentation then consume the RAW shadow visibility.
   */
  readonly reconstructionPass: ReconstructionPassSnapshot | null;
  /**
   * The #28 lighting compute pass outputs; null unless the frame set
   * `debugLightingOutputs` (phase 2-2: the default path computes the
   * lighting inside the composite pass and writes no lighting color).
   */
  readonly lightingPass: LightingPassSnapshot | null;
  /** the phase 2-2 composite stage (lighting through presentation) */
  readonly presentationPass: CompositePassSnapshot;
}

const ZERO_UPLOAD: UploadStats = {
  writeCalls: 0,
  bytesUploaded: 0,
  allocationCount: 0,
  newAllocations: 0,
};

const ZERO_HEIGHT: HeightPassDispatchStats = {
  newAllocations: 0,
  allocationCount: 0,
  totalAllocationBytes: 0,
  maskSdfPasses: 0,
  composePasses: 0,
  submissions: 0,
};

const ZERO_FIELD_DISPATCH = {
  newAllocations: 0,
  allocationCount: 0,
  totalAllocationBytes: 0,
  workgroupCountX: 0,
  submissions: 0,
};

const ZERO_RECONSTRUCTION: ReconstructionPassDispatchStats = {
  newAllocations: 0,
  allocationCount: 0,
  totalAllocationBytes: 0,
  workgroupCountX: 0,
  submissions: 0,
};

const ZERO_PRESENTATION: PresentationPassStats = {
  hostEncodeMs: 0,
  configured: false,
  workSubmitted: 0,
  newAllocations: 0,
  allocationCount: 0,
  totalAllocationBytes: 0,
};

export class GpuScenePipeline {
  private readonly device: GpuPipelineDeviceLike;
  private readonly context: GpuCanvasContextLike;
  private readonly canvasFormat: Canvas8BitFormat;
  private readonly uploader: SceneUploader;
  private readonly heightPass: HeightPass;
  private readonly normalPass: NormalPass;
  private readonly shadowPass: ShadowPass;
  private readonly reconstructionPass: ReconstructionPass;
  private readonly lightingPass: LightingPass;
  private readonly compositePass: CompositePass;
  private readonly effectsPass: EmissiveEffectsPass;
  private readonly finishPass: FinishPass;
  /**
   * Generations of the GPU-resident geometry results (bumped whenever the
   * corresponding stage/upload re-runs). Every retained geometry-only GPU
   * result (AO factor, emissive light term, bloom horizontal pass) records
   * the generations it was computed from and is recomputed when they move;
   * the shadow caster tile bounds use the equivalent HeightPass provenance
   * token. See `retainedResultKeys`.
   */
  private heightGeneration = 0;
  private normalGeneration = 0;
  private materialGeneration = 0;
  /** height generation the finishing pass's occlusion factor was computed from */
  private finishFactorGeneration = -1;
  /** one shared command encoder per frame, submitted once */
  private readonly recorder: FrameCommandRecorder;
  /** validation token of `lastEncoded` (validated once, revalidated on patch) */
  private validatedScene: ValidatedSceneToken | null = null;
  /** `fingerprintSceneBody` of `lastEncoded` (unchanged by header/material patches) */
  private lastSceneBody: string | null = null;
  /** caller geometry generation of the last successful frame */
  private lastGeometryGeneration: number | undefined = undefined;
  /** raw `input.dpr` of the last successful frame (fast-path guard) */
  private lastInputDpr: number | null = null;
  private readonly headerScratch = new Uint8Array(HEADER_SIZE);
  private readonly profiler = new GpuPipelineProfiler();
  private readonly timestampProfiler: GpuTimestampProfiler;
  private activeTimestampFrame: GpuTimestampFrame | null = null;
  private lost = false;
  private disposed = false;
  private lastKey: FrameKey | null = null;
  /**
   * The exact `EncodedScene` object whose bytes were last uploaded and
   * dispatched. Reused on content-identical frames: `encodeScene()` always
   * allocates a fresh `bytes` object, but the #24/#28 provenance checks are
   * OBJECT-identity based, so a byte-identical re-encoding must keep the
   * retained bytes object (stable canonical fingerprint comparison proves
   * the content is identical).
   */
  private lastEncoded: EncodedScene | null = null;
  private lastFrame: {
    readonly width: number;
    readonly height: number;
    readonly dpr: number;
    readonly heightPass: HeightPassSnapshot;
    readonly normalPass: NormalPassSnapshot;
    readonly shadowPass: ShadowPassSnapshot;
    /** #43 null when the frame bypassed reconstruction (raw visibility consumed) */
    readonly reconstructionPass: ReconstructionPassSnapshot | null;
    readonly lightingPass: LightingPassSnapshot | null;
  } | null = null;
  /** last known stats per stage (reported with zeroed activity when skipped) */
  private readonly retained = {
    upload: ZERO_UPLOAD,
    height: ZERO_HEIGHT,
    normal: { ...ZERO_FIELD_DISPATCH },
    shadow: { ...ZERO_FIELD_DISPATCH },
    reconstruction: { ...ZERO_RECONSTRUCTION },
    lighting: { ...ZERO_FIELD_DISPATCH },
    presentation: ZERO_PRESENTATION,
  };

  constructor(
    device: GpuPipelineDeviceLike,
    context: GpuCanvasContextLike,
    canvasFormat: Canvas8BitFormat,
  ) {
    // Assigned in declaration order BEFORE the pass fields below, so every
    // pass constructor sees the owning device/context/format initialized.
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.uploader = new SceneUploader(this.device);
    this.heightPass = new HeightPass(this.device);
    this.normalPass = new NormalPass(this.device);
    this.shadowPass = new ShadowPass(this.device);
    this.reconstructionPass = new ReconstructionPass(this.device);
    this.lightingPass = new LightingPass(this.device);
    this.compositePass = new CompositePass(this.device);
    this.effectsPass = new EmissiveEffectsPass(this.device);
    this.finishPass = new FinishPass(this.device);
    this.recorder = new FrameCommandRecorder(this.device);
    this.timestampProfiler = new GpuTimestampProfiler(
      this.device as unknown as GpuTimestampDeviceLike,
    );
    this.device.lost
      .then(() => {
        this.lost = true;
      })
      .catch(() => {
        this.lost = true;
      });
  }

  /**
   * Render one frame through the #31 dirty-pass scheduler: encode, compare
   * stable fingerprints against the previous frame, then execute ONLY the
   * invalidated stages (and their downstream dependencies). Returns the
   * scheduler report, per-pass statistics and the frame/cumulative
   * profiling. No host copies of pixel data are exposed.
   *
   * The frame is TRANSACTIONAL: if any stage throws after the uploader or
   * a pass has mutated its retained state, the scheduler retention
   * (`lastKey`/`lastEncoded`/`lastFrame`) is invalidated conservatively
   * before the error propagates, so the next render always recomputes from
   * a fresh full chain instead of skipping upload or reusing mixed
   * provenance from the partially-executed frame.
   */
  render(input: GpuScenePipelineInput): GpuScenePipelineFrameStats {
    try {
      return this.renderFrame(input);
    } catch (error) {
      this.activeTimestampFrame?.dispose();
      this.activeTimestampFrame = null;
      // Conservative invalidation on ANY failure: a partially-mutated
      // uploader/pass state must never be trusted by the next frame.
      this.lastKey = null;
      this.lastEncoded = null;
      this.lastFrame = null;
      // Work recorded into the frame encoder was never submitted: drop it and
      // forget every retained GPU result the failed frame may have claimed.
      this.recorder.discard();
      this.heightPass.discardRetained();
      this.shadowPass.discardRetained();
      this.finishPass.discardRetained();
      this.effectsPass.discardRetained();
      revokeValidatedScene(this.validatedScene);
      this.validatedScene = null;
      this.lastSceneBody = null;
      this.lastGeometryGeneration = undefined;
      this.lastInputDpr = null;
      this.finishFactorGeneration = -1;
      throw error;
    }
  }

  private renderFrame(input: GpuScenePipelineInput): GpuScenePipelineFrameStats {
    this.assertUsable();
    // Debug statistics only: host phase timestamps (no behavioral effect).
    const frameStart = performance.now();
    const acquired = this.acquireScene(input);
    const { encodedAt, keyedAt } = acquired;
    const key = acquired.key;
    let report = acquired.report;
    // The frame's encoded scene: the fresh encoding on a geometry change,
    // otherwise the RETAINED bytes object (its frame-value header fields /
    // material values patched in place). Reusing the retained object keeps
    // every object-identity provenance check (#24/#28 uploader bindings and
    // HeightPass provenance) valid without re-validating height inputs.
    const scene = acquired.scene;
    const validated = acquired.validated;
    const encoded = scene;
    // A fresh encoding or a material-VALUE change re-uploads the material
    // table: results derived from material values are stale.
    if (acquired.source === "encoded" || report.reasons.includes("material-values")) {
      this.materialGeneration += 1;
    }

    // #32 deterministic partial/full planning. The planner is pure host
    // work: its wall-clock time is reported separately (planningHostMs,
    // labeled HOST time) and never mixed into GPU completion times.
    const planningStart = performance.now();
    const realPlan = this.planFrame(encoded, report, input);
    const planningEnd = performance.now();
    const planningHostMs = planningEnd - planningStart;
    // #46 benchmark-only forced-full seam: the EXECUTION plan is elevated
    // to the full stage chain BEFORE the executed set and the timestamp
    // frame are derived, so
    //   returned report.executed == actual executed Set
    //                             == timestamp-profiled stages
    // always holds. The REAL planner decision stays available in the
    // planning report only as diagnostics on the NORMAL side; the forced
    // side reports mode=full / reason="debugForceFull" (its execution plan
    // IS full). `invalidation.reasons` keeps the ORIGINAL semantic reasons
    // (never a fake cast into the InvalidationReason union) and the frame
    // stats carry the explicit `executionForcedFull` flag.
    const forceFull = input.debugForceFull === true;
    const plan: PartialPlan = forceFull
      ? {
          ...realPlan,
          mode: "full",
          reason: "debugForceFull",
          dirtyTileCount: 0,
          dirtyTexels: 0,
          dispatchTexels: realPlan.totalTexels,
          dirtyRect: null,
          band: null,
          candidateIndices: Array.from(
            { length: parseHeader(encoded.bytes).surfaceCount },
            (_, i) => i,
          ),
          candidateSurfaceCount: parseHeader(encoded.bytes).surfaceCount,
          culledSurfaceCount: 0,
        }
      : realPlan;
    if (forceFull) {
      // The full chain follows the pipeline's own "first-frame"/"scene"
      // report convention (ALL_STAGES incl. reconstruction; the stage loop's
      // soft-shadow activity gate decides whether the reconstruction pass
      // really dispatches, exactly like a first frame on a hard-shadow
      // scene). The reasons list is NOT extended with a fake reason: the
      // elevation is expressed by planning.reason and executionForcedFull.
      report = {
        ...report,
        executed: [...ALL_STAGES],
        skipped: [],
        retained: false,
      };
    }
    const executed = new Set(report.executed);
    const records: ProfilerStageRecord[] = [];
    // Phase 2-2: the lighting stage computes nothing by itself unless the
    // debug lighting compute pass is requested; the composite pass (the
    // scheduler's presentation stage) shades every pixel.
    const debugLighting = input.debugLightingOutputs === true;
    const presented = executed.has("presentation") || input.repaint === true;
    const timedStages: GpuTimestampStage[] = [];
    for (const stage of report.executed) {
      if (stage === "height" || stage === "normal" || stage === "shadow" || stage === "reconstruction") timedStages.push(stage);
      else if (stage === "lighting" && debugLighting) timedStages.push("lighting");
    }
    if (presented) timedStages.push("composite");
    const timestampFrame = this.timestampProfiler.beginFrame(timedStages);
    this.activeTimestampFrame = timestampFrame;
    const region: BandRegion | undefined =
      plan.mode === "partial" && plan.band !== null ? plan.band : undefined;
    // #32 ACTUAL height-stage culling: on a partial frame the HeightPass
    // compose shaders iterate ONLY the band's candidate ORIGINAL surface
    // indices (packed into the reused maskMeta buffer); on full frames the
    // sentinel path iterates every original index.
    const heightOptions =
      plan.mode === "partial" && plan.band !== null
        ? { region: plan.band, candidates: plan.candidateIndices }
        : undefined;
    let upload: UploadStats;
    if (executed.has("upload")) {
      const t0 = performance.now();
      // A fresh encoding (or the forced-full comparator) uploads every
      // section; a retained scene uploads ONLY the patched byte ranges.
      upload =
        acquired.source === "encoded" || forceFull
          ? this.uploader.upload(scene)
          : this.uploader.uploadRanges(scene, acquired.patchedRanges);
      const hostMs = performance.now() - t0;
      records.push({
        stage: "upload",
        hostMs,
        newAllocations: upload.newAllocations,
        bytesUploaded: upload.bytesUploaded,
        dispatches: 0,
        // SceneUploader performs ONLY queue.writeBuffer calls and never a
        // queue.submit, so the upload stage reports zero submissions.
        submissions: 0,
      });
      this.retained.upload = upload;
    } else {
      upload = skippedUpload(this.retained.upload);
    }
    const bindings = this.uploader.getBindings();

    let height: HeightPassDispatchStats;
    if (executed.has("height")) {
      this.heightGeneration += 1;
      const t0 = performance.now();
      height = this.heightPass.dispatch(scene, bindings, {
        ...heightOptions,
        forceMaskSdf: forceFull,
        timestampWrites: timestampFrame.getTimestampWrites("height"),
        recorder: this.recorder,
        validated,
      });
      const hostMs = performance.now() - t0;
      records.push({
        stage: "height",
        hostMs,
        newAllocations: height.newAllocations,
        bytesUploaded: 0,
        dispatches: height.maskSdfPasses + height.composePasses,
        submissions: height.submissions,
      });
      this.retained.height = height;
    } else {
      height = skippedHeight(this.retained.height);
    }
    const heightSnapshot = this.heightPass.getSnapshot();

    // #43 reconstruction gating — computed BEFORE the normal pass because
    // the reconstruction filter reads a radius of neighbors, so on a partial
    // frame the filter's WRITE region and every downstream consumer of its
    // output (normal / reconstruction / lighting) must be EXPANDED by the
    // read radius. #53: the stage now runs on BOTH shadow paths — soft
    // frames (angularRadius > 0 && sanitized samples > 1) run the
    // value-bilateral penumbra reconstruction (read radius = radiusTexels);
    // hard frames run the ring-rule binomial edge refinement (read radius =
    // the fixed 1-texel ring). Both require `enabled !== false`; a disabled
    // option bypasses the stage so the RAW field — and therefore every
    // downstream byte — flows through unchanged (historical presentation
    // bytes); lighting/presentation then consume the RAW shadow output.
    // Half-resolution soft frames run the mandatory upsample instead.
    const parsedFrameHeader = parseHeader(scene.bytes);
    const frameAngularRadius = sanitizeAngularRadius(parsedFrameHeader.lightAngularRadius);
    const frameSamples = sanitizeShadowSamples(input.shadowOptions?.samples);
    const softShadowActive = frameAngularRadius > 0 && frameSamples > 1;
    // Half-resolution soft raster (`resolution: "half"`, the default): the
    // shadow pass marches only the even-x/even-y render texels and the
    // reconstruction stage MUST upsample the raster (mode 2), even when the
    // options disable reconstruction. Same decision as ShadowPass.dispatch.
    const halfResolutionShadow =
      shadowDecimation(
        frameAngularRadius,
        frameSamples,
        sanitizeShadowResolution(input.shadowOptions?.resolution),
      ) === 2;
    const reconEffective = sanitizeReconstructionOptions(
      input.shadowOptions?.reconstruction,
      heightSnapshot.dpr,
    );
    // #53 effective read radius of the display-field stage (halo + partial
    // region expansion): the soft bilateral filter's texel radius, or the
    // hard refinement's fixed 1-texel ring. A zero effective configured
    // radius bypasses either mode before this mode-specific read radius is used.
    const reconstructionActive =
      halfResolutionShadow || (reconEffective.enabled && reconEffective.radiusTexels > 0);
    const reconReadRadiusTexels = softShadowActive ? reconEffective.radiusTexels : 1;
    const reconstructionMode = halfResolutionShadow
      ? RECONSTRUCTION_MODE_UPSAMPLE
      : softShadowActive
        ? RECONSTRUCTION_MODE_SOFT
        : RECONSTRUCTION_MODE_HARD;
    // #43 partial-recompute halo: when the reconstruction filter is active on
    // a PARTIAL frame, its output — and therefore the shading that consumes
    // it — must be recomputed for the band EXPANDED by the texel radius on
    // each side (clipped to the frame). This is the #43 requirement that the
    // reconstruction write region is propagated to downstream stages: without
    // it, lighting would recompute ONLY the original band and the halo rows
    // would keep stale color while their reconstructed visibility changed.
    // Out-of-band READS (raw visibility / height within the filter radius)
    // hit retained texels the #32 planner's shadow halo proves unchanged, so
    // the shadow and height passes keep their historical band. The upsample
    // halo is expressed in half-resolution rows (`upsampleBandRows`).
    const reconRegion: BandRegion | undefined =
      reconstructionActive && region !== undefined
        ? ((halfResolutionShadow
            ? upsampleBandRows(region, upsampleTapRadius(reconEffective), heightSnapshot.height)
            : expandBandRows(region, reconReadRadiusTexels, heightSnapshot.height)) ??
          undefined)
        : undefined;
    const lightingRegion = reconRegion ?? region;

    let normal: NormalPassDispatchStats;
    if (executed.has("normal")) {
      this.normalGeneration += 1;
      const t0 = performance.now();
      normal = this.normalPass.dispatch({
        recorder: this.recorder,
        height: normalHeightBindingFromHeightPass(heightSnapshot),
        options: input.normalOptions,
        // #43: on a partial soft frame the normal field must be fresh across
        // the same expanded region lighting consumes, so the halo rows never
        // read a stale normal computed from pre-edit heights.
        region: lightingRegion,
        timestampWrites: timestampFrame.getTimestampWrites("normal"),
      });
      const hostMs = performance.now() - t0;
      records.push({
        stage: "normal",
        hostMs,
        newAllocations: normal.newAllocations,
        bytesUploaded: 0,
        dispatches: 1,
        submissions: normal.submissions,
      });
      this.retained.normal = normal;
    } else {
      normal = skippedFieldDispatch(this.retained.normal);
    }
    const normalSnapshot = this.normalPass.getSnapshot();

    let shadow: ShadowPassDispatchStats;
    if (executed.has("shadow")) {
      const t0 = performance.now();
      shadow = this.shadowPass.dispatch({
        scene,
        bindings,
        ...shadowHeightBindingsFromHeightPass(heightSnapshot),
        options: input.shadowOptions,
        region,
        timestampWrites: timestampFrame.getTimestampWrites("shadow"),
        recorder: this.recorder,
        validated,
      });
      const hostMs = performance.now() - t0;
      records.push({
        stage: "shadow",
        hostMs,
        newAllocations: shadow.newAllocations,
        bytesUploaded: 0,
        dispatches: 1,
        submissions: shadow.submissions,
      });
      this.retained.shadow = shadow;
    } else {
      shadow = skippedFieldDispatch(this.retained.shadow);
    }
    const shadowSnapshot = this.shadowPass.getSnapshot();

    let reconstruction: ReconstructionPassDispatchStats;
    if (executed.has("reconstruction") && reconstructionActive) {
      const t0 = performance.now();
      reconstruction = this.reconstructionPass.dispatch({
        rawVisibility: {
          buffer: shadowSnapshot.output.buffer,
          byteLength: shadowSnapshot.output.byteLength,
          format: "f32",
          usage: shadowSnapshot.output.usage,
          // the shadow OUTPUT raster (half resolution on the mode 2 path)
          width: shadowSnapshot.outputWidth,
          height: shadowSnapshot.outputHeight,
          provenance: shadowSnapshot.provenance,
        },
        ...shadowHeightBindingsFromHeightPass(heightSnapshot),
        options: input.shadowOptions?.reconstruction,
        // #53: the kernel mode follows the shadow path — full-resolution soft
        // frames run the value-bilateral penumbra reconstruction, hard frames
        // the ring-rule binomial edge refinement, half-resolution soft frames
        // the upsample.
        mode: reconstructionMode,
        dpr: heightSnapshot.dpr,
        region: reconRegion,
        timestampWrites: timestampFrame.getTimestampWrites("reconstruction"),
        recorder: this.recorder,
      });
      const hostMs = performance.now() - t0;
      records.push({
        stage: "reconstruction",
        hostMs,
        newAllocations: reconstruction.newAllocations,
        bytesUploaded: 0,
        dispatches: 1,
        submissions: reconstruction.submissions,
      });
      this.retained.reconstruction = reconstruction;
    } else {
      reconstruction = skippedFieldDispatch(this.retained.reconstruction);
    }
    const reconstructionSnapshot = reconstructionActive
      ? this.reconstructionPass.getSnapshot()
      : null;

    let lighting: LightingPassDispatchStats;
    if (executed.has("lighting") && debugLighting) {
      const t0 = performance.now();
      lighting = this.lightingPass.dispatch({
        scene,
        bindings,
        materialId: lightingMaterialIdBindingFromHeightPass(heightSnapshot),
        objectId: { ...lightingMaterialIdBindingFromHeightPass(heightSnapshot), buffer: heightSnapshot.outputs.objectId.buffer },
        normal: lightingNormalBindingFromNormalPass(normalSnapshot),
        visibility:
          reconstructionSnapshot !== null
            ? lightingVisibilityBindingFromReconstructionPass(reconstructionSnapshot)
            : lightingVisibilityBindingFromShadowPass(shadowSnapshot),
        options: { ...input.lightingOptions, basePlane: input.compositeOptions?.basePlane },
        // #43: lighting recomputes the FULL region the reconstruction wrote
        // (band + filter halo), so the debug color is never stale where the
        // reconstructed visibility changed.
        region: lightingRegion,
        timestampWrites: timestampFrame.getTimestampWrites("lighting"),
        debugOutputs: true,
        recorder: this.recorder,
        validated,
      });
      const hostMs = performance.now() - t0;
      records.push({
        stage: "lighting",
        hostMs,
        newAllocations: lighting.newAllocations,
        bytesUploaded: lighting.grainInputBytesUploaded ?? 0,
        dispatches: 1,
        submissions: lighting.submissions,
      });
      this.retained.lighting = lighting;
    } else {
      lighting = skippedFieldDispatch(this.retained.lighting);
    }
    // The debug lighting outputs exist only while the frames request them
    // (the lighting stage re-runs whenever the flag toggles: it is part of
    // the lighting option key).
    const lightingSnapshot = debugLighting ? this.lightingPass.getSnapshot() : null;
    const visibilityBuffer = reconstructionSnapshot !== null
      ? lightingVisibilityBindingFromReconstructionPass(reconstructionSnapshot)
      : lightingVisibilityBindingFromShadowPass(shadowSnapshot);

    let presentation: PresentationPassStats;
    if (presented) {
      // Resize the canvas backing store (the SAME object the presentation
      // context exposes) to the encoded render extent before presentation
      // (CSS positioning/size stays a DOM-layer responsibility).
      this.resizeCanvas(heightSnapshot.width, heightSnapshot.height);
      const t0 = performance.now();
      const composite = sanitizeCompositeOptions(input.compositeOptions);
      const effects = composite.emissive;
      const active = effects !== undefined && emissiveEffectsActive(effects);
      const width = heightSnapshot.width, rows = heightSnapshot.height, dpr = heightSnapshot.dpr;
      const texelBytes = width * rows * 4;
      // The composite timing spans the retained geometry-only kernels that
      // run on this frame (they precede the render passes) and the render
      // pass(es).
      const timestamps = timestampFrame.getTimestampWrites("composite");
      // The beginning query sits on a dependency-carrying anchor pass ahead
      // of every kernel of the stage (see CompositePass.encodeTimestampAnchor).
      if (timestamps !== undefined) this.compositePass.encodeTimestampAnchor(this.recorder, timestamps, visibilityBuffer.buffer);
      let computeAllocations = 0, computeDispatches = 0;
      let aoFactor: { buffer: GpuBufferLike; byteLength: number } | null = null;
      if (composite.finish !== undefined && composite.finish.aoIntensity > 0) {
        // The occlusion factor is retained until the height field changes
        // (the height generation moved since it was computed).
        const factor = this.finishPass.occlusionFactor(normalHeightBindingFromHeightPass(heightSnapshot).buffer,
          width, rows, dpr, composite.finish, this.finishFactorGeneration !== this.heightGeneration, undefined, this.recorder);
        computeAllocations += factor.newAllocations;
        computeDispatches += factor.dispatches;
        aoFactor = { buffer: factor.buffer!, byteLength: texelBytes };
        this.finishFactorGeneration = this.heightGeneration;
      }
      let emissive: Parameters<CompositePass["compose"]>[0]["emissive"] = null;
      if (active) {
        const keys = this.retainedResultKeys(width, rows, dpr,
          parsedFrameHeader.materialCount, parsedFrameHeader.exposure, effects, composite.basePlane);
        const terms = this.effectsPass.prepareRetained([
          heightSnapshot.outputs.objectId.buffer,
          lightingMaterialIdBindingFromHeightPass(heightSnapshot).buffer,
          normalHeightBindingFromHeightPass(heightSnapshot).buffer,
          lightingNormalBindingFromNormalPass(normalSnapshot).buffer, bindings.materials.buffer,
        ], width, rows, parsedFrameHeader.materialCount, dpr, parsedFrameHeader.exposure, effects,
        undefined, composite.basePlane,
        { lightTermKey: keys.lightTerm, bloomKey: keys.bloomHorizontal, recorder: this.recorder });
        computeAllocations += terms.newAllocations;
        computeDispatches += terms.dispatches;
        emissive = {
          lightTerm: { buffer: terms.lightTerm, byteLength: terms.lightTermByteLength },
          bloomHorizontal: terms.bloomHorizontal === null ? null : { buffer: terms.bloomHorizontal, byteLength: terms.bloomHorizontalByteLength },
          exposure: parsedFrameHeader.exposure,
          lightIntensity: effects.lightIntensity,
          bloomIntensity: effects.bloomIntensity,
          bloomRadius: effects.bloomRadius,
        };
      }
      const composed = this.compositePass.compose({
        scene,
        validated,
        materials: bindings.materials.buffer,
        materialId: { buffer: heightSnapshot.outputs.materialId.buffer, byteLength: texelBytes },
        objectId: { buffer: heightSnapshot.outputs.objectId.buffer, byteLength: texelBytes },
        normal: { buffer: normalSnapshot.output.buffer, byteLength: texelBytes * 3 },
        visibility: { buffer: visibilityBuffer.buffer, byteLength: texelBytes },
        ambient: sanitizeAmbient(input.lightingOptions?.ambient),
        basePlane: input.compositeOptions?.basePlane,
        pointLight: input.lightingOptions?.pointLight,
        composite,
        aoFactor,
        emissive,
        context: this.context,
        canvasFormat: this.canvasFormat,
        debug: input.debugReadback === true,
        timestampWrites: timestamps?.endOfPassWriteIndex === undefined ? undefined : {
          querySet: timestamps.querySet,
          endOfPassWriteIndex: timestamps.endOfPassWriteIndex,
        },
        recorder: this.recorder,
      });
      presentation = {
        hostEncodeMs: composed.hostEncodeMs,
        configured: composed.configured,
        workSubmitted: composed.workSubmitted,
        newAllocations: composed.newAllocations,
        allocationCount: composed.allocationCount,
        totalAllocationBytes: composed.totalAllocationBytes,
      };
      const hostMs = performance.now() - t0;
      records.push({
        stage: "presentation",
        hostMs,
        newAllocations: composed.newAllocations + computeAllocations,
        bytesUploaded: composed.bytesUploaded,
        dispatches: computeDispatches,
        // recorded into the frame encoder; the frame's single submission is
        // attributed to the last executed stage below
        submissions: 0,
      });
      this.retained.presentation = presentation;
    } else {
      presentation = skippedPresentation(this.retained.presentation);
    }

    // ONE submission for the whole frame: every executed stage was recorded
    // into the shared encoder (limit-split chunks flushed earlier, in queue
    // order). The timestamp resolve/copy rides along in the same command
    // buffer; its readback is mapped after the submit.
    if (this.recorder.pending) {
      const flushStart = performance.now();
      // The real GPUCommandEncoder also carries the query-resolve/copy commands.
      timestampFrame.encodeResolve?.(this.recorder.encoder() as unknown as GpuTimestampCommandEncoderLike);
      const flushed = this.recorder.flush();
      const flushMs = performance.now() - flushStart;
      const last = records.length > 0 ? records[records.length - 1] : null;
      if (last !== null) {
        records[records.length - 1] = {
          ...last,
          hostMs: last.hostMs + flushMs,
          submissions: last.submissions + flushed,
        };
      }
    }

    // Only a fully successful frame updates the retained frame and the
    // scheduling key: a thrown stage leaves both stale so the next render
    // recomputes conservatively.
    this.lastFrame = {
      width: heightSnapshot.width,
      height: heightSnapshot.height,
      dpr: heightSnapshot.dpr,
      heightPass: heightSnapshot,
      normalPass: normalSnapshot,
      shadowPass: shadowSnapshot,
      reconstructionPass: reconstructionSnapshot,
      lightingPass: lightingSnapshot,
    };
    this.lastKey = key;
    this.lastEncoded = scene;
    if (this.validatedScene !== validated) revokeValidatedScene(this.validatedScene);
    this.validatedScene = validated;
    this.lastSceneBody = acquired.sceneBody;
    this.lastGeometryGeneration = input.geometryGeneration;
    this.lastInputDpr = input.dpr;
    const stagesEnd = performance.now();
    const { frame, totals } = this.profiler.commitFrame(records, report.retained, presented);
    const gpuTiming = timestampFrame.resolve();
    this.activeTimestampFrame = null;
    const frameEnd = performance.now();
    const hostPhases: GpuScenePipelineHostPhases = {
      encodeMs: encodedAt - frameStart,
      fingerprintMs: keyedAt - encodedAt,
      classifyMs: planningStart - keyedAt,
      planningMs: planningHostMs,
      stagesMs: stagesEnd - planningEnd,
      finalizeMs: frameEnd - stagesEnd,
      totalMs: frameEnd - frameStart,
    };
    return {
      renderWidth: heightSnapshot.width,
      renderHeight: heightSnapshot.height,
      dpr: heightSnapshot.dpr,
      invalidation: report,
      planning: { ...plan, planningHostMs },
      /**
       * #46 benchmark-only seam marker: true ONLY when this frame's
       * execution was elevated to the full chain via debugForceFull. The
       * invalidation reasons list itself is never extended with a fake
       * reason (the InvalidationReason union is production semantics).
       */
      executionForcedFull: forceFull,
      sceneSource: acquired.source,
      upload,
      height,
      normal,
      shadow,
      reconstruction,
      reconstructionActive: reconstructionSnapshot !== null,
      lighting,
      presentation,
      frame,
      totals,
      hostPhases,
      gpuTiming,
    };
  }

  /**
   * Obtain this frame's encoded scene, scheduling key and invalidation
   * report. Three sources (`sceneSource` in the frame stats):
   *
   * - `"frame-values"` — the caller's `geometryGeneration` matches the last
   *   successful frame (and the DPR / logical extent are unchanged): ONLY
   *   the header frame values are re-encoded from `input.scene`
   *   (`writeFrameValues`, the encoder's own routine), compared byte for byte
   *   against the retained header (`classifyFrameValueChange`, the same
   *   regions `classifySceneChange` uses) and patched into the retained
   *   bytes. No `encodeScene`, no body fingerprint, no scene diff, no full
   *   validation; the key reuses the retained body fingerprint.
   * - `"retained"` — the normal path found no geometry/viewport change: the
   *   retained bytes object is kept and only the changed frame-value header
   *   bytes and material values are copied into it (so identity-based
   *   provenance stays valid and only those bytes are uploaded).
   * - `"encoded"` — first frame or a geometry/viewport change: the fresh
   *   encoding is validated once and uploaded in full.
   *
   * Every path validates the bytes the stages consume exactly once per frame
   * (`validateSceneOnce` for a fresh encoding, `revalidatePatchedScene` for
   * the patched fields) and hands the token to the stages.
   */
  private acquireScene(input: GpuScenePipelineInput): {
    readonly scene: EncodedScene;
    readonly validated: ValidatedSceneToken;
    readonly key: FrameKey;
    readonly report: InvalidationReport;
    readonly source: "frame-values" | "retained" | "encoded";
    readonly patchedRanges: readonly SceneByteRegion[];
    readonly sceneBody: string;
    readonly encodedAt: number;
    readonly keyedAt: number;
  } {
    const repaint = input.repaint === true;
    const retained = this.lastEncoded;
    const retainedKey = this.lastKey;
    const token = this.validatedScene;
    const body = this.lastSceneBody;

    // -- frame-value fast path (caller-guaranteed unchanged geometry) ------
    if (
      input.geometryGeneration !== undefined &&
      input.geometryGeneration === this.lastGeometryGeneration &&
      retained !== null &&
      retainedKey !== null &&
      token !== null &&
      token.bytes === retained.bytes &&
      body !== null &&
      this.lastInputDpr === input.dpr &&
      input.scene.width === token.header.logicalWidth &&
      input.scene.height === token.header.logicalHeight
    ) {
      const scratch = this.headerScratch;
      scratch.set(retained.bytes.subarray(0, HEADER_SIZE));
      writeFrameValues(new DataView(scratch.buffer, scratch.byteOffset, scratch.byteLength), input.scene);
      const sceneReasons = classifyFrameValueChange(retained.bytes, scratch);
      const encodedAt = performance.now();
      let validated = token;
      let patchedRanges: readonly SceneByteRegion[] = [];
      if (sceneReasons.length > 0) {
        const span = changedFrameValueSpan(retained.bytes, scratch);
        retained.bytes.set(scratch.subarray(span.offset, span.offset + span.byteLength), span.offset);
        validated = revalidatePatchedScene(token, false);
        patchedRanges = [span];
      }
      const key = computeFrameKey(retained, input, body);
      const keyedAt = performance.now();
      const report = reportInvalidationsForSceneReasons(key, retainedKey, sceneReasons, repaint);
      return {
        scene: retained, validated, key, report, source: "frame-values",
        patchedRanges, sceneBody: body, encodedAt, keyedAt,
      };
    }

    // -- normal path: full encode + exact classification -------------------
    const encoded = encodeScene(input.scene, input.dpr);
    const encodedAt = performance.now();
    const sceneBody = fingerprintSceneBody(encoded.bytes);
    let key = computeFrameKey(encoded, input, sceneBody);
    const keyedAt = performance.now();
    // The scheduler receives BOTH encoded byte buffers so the semantic
    // scene classification runs on EXACT bytes, never the fingerprint alone.
    let report = reportInvalidations(key, retainedKey, encoded.bytes, retained?.bytes ?? null, repaint);
    // #32 hash-collision hardening: the stable scene fingerprint is only an
    // ACCELERATOR for the skip/partial decisions; the exact bytes authorize
    // them. A collision (fingerprint equal, bytes different) must never
    // silently preserve wrong output, so it degrades to a conservative
    // first-frame recompute.
    if (
      retainedKey !== null &&
      retained !== null &&
      key.scene === retainedKey.scene &&
      !bytesEqual(retained.bytes, encoded.bytes)
    ) {
      this.lastKey = null;
      key = computeFrameKey(encoded, input, sceneBody);
      report = reportInvalidations(key, null, encoded.bytes, null, repaint);
    }
    const geometryChanged = report.reasons.some(
      (reason) => reason === "first-frame" || reason === "viewport" || reason === "scene",
    );
    if (geometryChanged || retained === null || token === null || token.bytes !== retained.bytes) {
      const validated = validateSceneOnce(encoded.bytes);
      return {
        scene: encoded, validated, key, report, source: "encoded",
        patchedRanges: [], sceneBody, encodedAt, keyedAt,
      };
    }
    // No geometry/viewport change: the exact classification proved every
    // geometry byte (header geometry, surfaces, masks, mask pixels, material
    // flags) and the byte length identical, so the retained bytes differ at
    // most in the header frame values and the material VALUES. Copy exactly
    // those into the retained object.
    const patchedRanges: SceneByteRegion[] = [];
    const sceneReasons = new Set<InvalidationReason>(report.reasons);
    if (
      sceneReasons.has("light-direction") || sceneReasons.has("light-intensity") ||
      sceneReasons.has("light-angular-radius") || sceneReasons.has("light-color") ||
      sceneReasons.has("environment")
    ) {
      const span = changedFrameValueSpan(retained.bytes, encoded.bytes);
      retained.bytes.set(encoded.bytes.subarray(span.offset, span.offset + span.byteLength), span.offset);
      patchedRanges.push(span);
    }
    const materialsChanged = sceneReasons.has("material-values");
    if (materialsChanged) {
      const layout = sceneSectionLayout(token.header);
      const range = { offset: layout.materialsOffset, byteLength: layout.materialsByteLength };
      retained.bytes.set(encoded.bytes.subarray(range.offset, range.offset + range.byteLength), range.offset);
      patchedRanges.push(range);
    }
    const validated = patchedRanges.length > 0 ? revalidatePatchedScene(token, materialsChanged) : token;
    return {
      scene: retained, validated, key, report, source: "retained",
      patchedRanges, sceneBody, encodedAt, keyedAt,
    };
  }


  /**
   * Retention keys of the geometry-only GPU results of the presentation
   * stage (see `EmissiveEffectsRetention`). Each key names every NON-buffer
   * input of its kernel; buffer identities are compared by the pass.
   *
   * | result                  | recomputed when                                        |
   * |-------------------------|--------------------------------------------------------|
   * | emissive light term     | height / normal / material generation, extent, DPR,    |
   * |                         | material count, quality, illumination radius,          |
   * |                         | illumination on/off, base plane on/off                 |
   * | bloom horizontal pass   | height / material generation, extent, DPR, material    |
   * |                         | count, bloom radius, threshold, exposure               |
   */
  private retainedResultKeys(
    width: number,
    height: number,
    dpr: number,
    materialCount: number,
    exposure: number,
    effects: { readonly quality: number; readonly lightRadius: number; readonly lightIntensity: number; readonly bloomRadius: number; readonly threshold: number },
    basePlane: Parameters<typeof sanitizeBasePlane>[0],
  ): { readonly lightTerm: string; readonly bloomHorizontal: string } {
    const extent = `${width}x${height}@${dpr}:m${materialCount}`;
    return {
      lightTerm:
        `h${this.heightGeneration}:n${this.normalGeneration}:g${this.materialGeneration}:${extent}` +
        `:q${effects.quality}:r${effects.lightRadius}:on${effects.lightIntensity > 0 ? 1 : 0}` +
        `:p${sanitizeBasePlane(basePlane) ? 1 : 0}`,
      bloomHorizontal:
        `h${this.heightGeneration}:g${this.materialGeneration}:${extent}` +
        `:r${effects.bloomRadius}:t${effects.threshold}:e${Math.min(65504, exposure)}`,
    };
  }

  /**
   * #32 deterministic partial/full planning for one frame. Only a frame
   * whose invalidation runs the FULL chain because of a height-input scene
   * change can ever take the partial path; everything else is a
   * conservative full recompute with a deterministic reason (documented
   * planner/fallback rules):
   *
   * - no retained frame, an option-only change, or a viewport/DPR change ->
   *   full
   * - light direction/intensity, exposure, environment or material-table
   *   VALUE changes -> full with the SEMANTIC reason ("light-direction-
   *   change", "light-intensity-change", "environment-change",
   *   "material-values-change"): the height stage is retained, so there is
   *   no dirty geometry region to plan
   * - unknown byte mutations -> full ("no-scene-change" / "unknown"; the
   *   classification only ever emits the conservative full chain for
   *   unknown/structural changes)
   * - GEOMETRY-ONLY scene change -> eligible for partial: the exact
   *   per-surface/mask diff yields the dirty scene rect, expanded by the
   *   shadow receiver halo and the 1-texel profile/normal halo; the
   *   dispatch band covering the dirty tiles is partial only when it covers
   *   at most PARTIAL_DISPATCH_RATIO of the frame (deterministic coverage
   *   ratio, never a timing), otherwise full ("band-coverage ...").
   * - geometry + GLOBAL pass-option/semantic change -> full
   *   ("option-change-with-scene" for shadow/reconstruction/normal/lighting
   *   options; "<semantic>-change" for the encoded header fields AND the
   *   material VALUES table). The partial-locality proof only holds while
   *   the global semantics — light direction/color/radius/intensity/environment,
   *   shadow options, reconstruction options and MATERIAL VALUES — are
   *   IDENTICAL to the retained frame; a partial update would mix new and
   *   retained visibility/lighting semantics frame-wide (#43 review).
   *
   * The scene fingerprint is never trusted alone: `planPartialScene` diffs
   * the EXACT retained bytes against the fresh encoding.
   */
  private planFrame(
    encoded: EncodedScene,
    report: InvalidationReport,
    input: GpuScenePipelineInput,
  ): PartialPlan {
    const full = (reason: string): PartialPlan => {
      const header = parseHeader(encoded.bytes);
      const grid = computeTileGrid(header.renderWidth, header.renderHeight, input.tileSize);
      const totalTexels = header.renderWidth * header.renderHeight;
      return {
        mode: "full",
        reason,
        tileSize: grid.tileSize,
        totalTileCount: grid.tileCount,
        dirtyTileCount: 0,
        dirtyTexels: 0,
        dispatchTexels: totalTexels,
        totalTexels,
        candidateIndices: Array.from({ length: header.surfaceCount }, (_, i) => i),
        candidateSurfaceCount: header.surfaceCount,
        culledSurfaceCount: 0,
        dirtyRect: null,
        band: null,
      };
    };
    if (this.lastEncoded === null || this.lastKey === null) {
      return full("first-frame");
    }
    // Semantic non-geometry scene changes (light/env/exposure/material
    // VALUES, the #41 light angular radius and the #45 light color) never
    // take the partial path: the height stage is retained, so there is no
    // dirty geometry region to plan.
    const semanticChanges = report.reasons.filter(
      (
        reason,
      ): reason is
        | "light-direction"
        | "light-intensity"
        | "light-angular-radius"
        | "light-color"
        | "environment"
        | "material-values" =>
        reason === "light-direction" ||
        reason === "light-intensity" ||
        reason === "light-angular-radius" ||
        reason === "light-color" ||
        reason === "environment" ||
        reason === "material-values",
    );
    if (semanticChanges.length > 0) {
      return full(semanticChanges.map((reason) => `${reason}-change`).join("+"));
    }
    if (!report.reasons.includes("scene")) {
      return full("no-scene-change");
    }
    if (report.reasons.includes("viewport")) {
      return full("viewport-change");
    }
    // #43 review: a geometry change combined with a global PASS-OPTION
    // change (shadow options / reconstruction options / normal / lighting)
    // never takes the partial path: the partial-locality proof only holds
    // while the global shadow/reconstruction semantics are identical to the
    // retained frame — a partial update would mix new and retained
    // visibility semantics frame-wide.
    if (
      report.reasons.some(
        (reason) =>
          reason === "normal-options" ||
          reason === "shadow-options" ||
          reason === "reconstruction-options" ||
          reason === "lighting-options",
      )
    ) {
      return full("option-change-with-scene");
    }
    const header = parseHeader(encoded.bytes);
    return planPartialScene({
      prevBytes: this.lastEncoded.bytes,
      nextBytes: encoded.bytes,
      dpr: header.dpr,
      renderWidth: header.renderWidth,
      renderHeight: header.renderHeight,
      shadowOptions: input.shadowOptions,
      tileSize: input.tileSize,
    });
  }

  /**
   * Re-present the LAST rendered frame without re-running the compute
   * passes (the #29 presentation-only benchmark seam). Throws before the
   * first `render()`.
   */
  present(): PresentationPassStats {
    this.assertUsable();
    const frame = this.lastFrame;
    if (frame === null) {
      throw new Error("no frame rendered: call render() before presenting");
    }
    this.resizeCanvas(frame.width, frame.height);
    const t0 = performance.now();
    // Phase 2-2: re-run the composite pass(es) with the retained uniforms
    // and fields (the composite is a pure function of them).
    const composed = this.compositePass.represent(this.context);
    const stats: PresentationPassStats = {
      hostEncodeMs: composed.hostEncodeMs,
      configured: composed.configured,
      workSubmitted: composed.workSubmitted,
      newAllocations: composed.newAllocations,
      allocationCount: composed.allocationCount,
      totalAllocationBytes: composed.totalAllocationBytes,
    };
    this.profiler.recordPresent(performance.now() - t0);
    return stats;
  }

  /** Cumulative profiler totals across every render()/present() call. */
  getProfile(): CumulativeProfile {
    return this.profiler.getTotals();
  }

  /**
   * Stable structured snapshot of the last successful frame's pass
   * snapshots. Throws before the first `render()`, after `dispose()` and
   * after device loss (no usable stale snapshot).
   */
  getSnapshot(): GpuScenePipelineSnapshot {
    if (this.disposed) {
      throw new Error("GpuScenePipeline is disposed");
    }
    if (this.lost) {
      throw new Error("device is lost: no usable pipeline snapshot");
    }
    const frame = this.lastFrame;
    if (frame === null) {
      throw new Error("no frame rendered: render() has not completed");
    }
    return {
      width: frame.width,
      height: frame.height,
      dpr: frame.dpr,
      heightPass: frame.heightPass,
      normalPass: frame.normalPass,
      shadowPass: frame.shadowPass,
      reconstructionPass: frame.reconstructionPass,
      lightingPass: frame.lightingPass,
      presentationPass: this.compositePass.getSnapshot(),
    };
  }

  /**
   * Dispose in reverse ownership order — presentation, lighting,
   * reconstruction, shadow, normal, height, uploader, then the timestamp
   * profiler — never touching the foreign canvas/device resources twice.
   * Idempotent; leaves no usable stale snapshot. Resource recovery is
   * explicit: construct a fresh pipeline with a fresh device/context after
   * this call (or after device loss).
   */
  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.activeTimestampFrame?.dispose();
    this.activeTimestampFrame = null;
    this.timestampProfiler.dispose();
    this.compositePass.dispose();
    this.effectsPass.dispose();
    this.finishPass.dispose();
    this.lightingPass.dispose();
    this.reconstructionPass.dispose();
    this.shadowPass.dispose();
    this.normalPass.dispose();
    this.heightPass.dispose();
    this.uploader.dispose();
    this.lastFrame = null;
    this.lastKey = null;
    this.lastEncoded = null;
  }

  private resizeCanvas(width: number, height: number): void {
    if (this.context.canvas.width !== width) {
      this.context.canvas.width = width;
    }
    if (this.context.canvas.height !== height) {
      this.context.canvas.height = height;
    }
  }

  private assertUsable(): void {
    if (this.disposed) {
      throw new Error("GpuScenePipeline is disposed: construct a fresh pipeline to render again");
    }
    if (this.lost) {
      throw new Error("device is lost: the pipeline rejects without submitting more work");
    }
  }
}

/**
 * Write band of the half-resolution upsample (mode 2) for a #32 render band
 * `[y0, y1]`. The shadow pass recomputed the low rows
 * `ly0 = floor(y0 / 2) .. ly1 = floor(y1 / 2)` (`ShadowPass.dispatch`), and
 * the guidance fields changed only inside the render band, whose
 * representative rows `2ly` lie in `[ly0, ly1]` as well. Render row `ty`
 * reads the low rows `(ty >> 1) - r .. (ty >> 1) + r`, so the rows whose
 * output can change are exactly those reaching `[ly0, ly1]`:
 * `2 * (ly0 - r) .. 2 * (ly1 + r) + 1`, a superset of `[y0, y1]` (clipped to
 * the frame). Rows outside it read only retained low rows and guidance that
 * the planner proves unchanged, so they keep their retained values.
 */
function upsampleBandRows(
  region: BandRegion | null,
  tapRadius: number,
  frameHeight: number,
): BandRegion | null {
  if (region === null) {
    return null;
  }
  const lowY0 = Math.floor(region.y0 / 2);
  const lowY1 = Math.floor(region.y1 / 2);
  return {
    y0: Math.max(0, 2 * (lowY0 - tapRadius)),
    y1: Math.min(frameHeight - 1, 2 * (lowY1 + tapRadius) + 1),
  };
}

// -- skipped-stage stats (activity zeroed, retained allocation counts) ------

/**
 * #43 reconstruction halo: expand a #32 dispatch band by `halo` rows on each
 * side, clipped to the frame. A full-frame region stays full (null); a null
 * `region` with a halo still returns null (the whole frame is dispatched).
 */
function expandBandRows(
  region: BandRegion | null,
  halo: number,
  frameHeight: number,
): BandRegion | null {
  if (region === null || halo <= 0) {
    return region;
  }
  return {
    y0: Math.max(0, region.y0 - halo),
    y1: Math.min(frameHeight - 1, region.y1 + halo),
  };
}

function skippedUpload(retained: UploadStats): UploadStats {
  return {
    writeCalls: 0,
    bytesUploaded: 0,
    allocationCount: retained.allocationCount,
    newAllocations: 0,
  };
}

function skippedHeight(retained: HeightPassDispatchStats): HeightPassDispatchStats {
  return {
    newAllocations: 0,
    allocationCount: retained.allocationCount,
    totalAllocationBytes: retained.totalAllocationBytes,
    maskSdfPasses: 0,
    composePasses: 0,
    submissions: 0,
  };
}

function skippedFieldDispatch(retained: {
  readonly allocationCount: number;
  readonly totalAllocationBytes: number;
}): NormalPassDispatchStats & ShadowPassDispatchStats & LightingPassDispatchStats {
  return {
    newAllocations: 0,
    allocationCount: retained.allocationCount,
    totalAllocationBytes: retained.totalAllocationBytes,
    workgroupCountX: 0,
    submissions: 0,
  };
}

function skippedPresentation(retained: PresentationPassStats): PresentationPassStats {
  return {
    hostEncodeMs: 0,
    configured: false,
    workSubmitted: retained.workSubmitted,
    newAllocations: 0,
    allocationCount: retained.allocationCount,
    totalAllocationBytes: retained.totalAllocationBytes,
  };
}

/** Header frame-value regions (fixed offsets, see `writeFrameValues`). */
const FRAME_VALUE_REGIONS: readonly SceneByteRegion[] = [
  LIGHT_DIRECTION_REGION,
  LIGHT_INTENSITY_REGION,
  EXPOSURE_REGION,
  LIGHT_ANGULAR_RADIUS_REGION,
  ENVIRONMENT_REGION,
  LIGHT_COLOR_REGION,
];

/**
 * The smallest single byte span covering every header frame-value region
 * whose bytes differ between `prev` and `next` (both hold a full 128-byte
 * header). One span = one `writeBuffer`; bytes between changed regions are
 * equal (or the reserved zero word), so copying them is a no-op. Falls back
 * to the whole frame-value region when nothing differs (never used then).
 */
function changedFrameValueSpan(prev: Uint8Array, next: Uint8Array): SceneByteRegion {
  let start = Number.POSITIVE_INFINITY;
  let end = 0;
  for (const region of FRAME_VALUE_REGIONS) {
    if (!regionEqual(prev, next, region)) {
      start = Math.min(start, region.offset);
      end = Math.max(end, region.offset + region.byteLength);
    }
  }
  if (end === 0) {
    return { offset: FRAME_VALUES_OFFSET, byteLength: FRAME_VALUES_BYTE_LENGTH };
  }
  return { offset: start, byteLength: end - start };
}

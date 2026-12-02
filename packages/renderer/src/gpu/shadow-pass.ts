import type { EncodedScene } from "./encode";
import { parseHeader } from "./encode";
import {
  FLAG_CASTS_SHADOW,
  GPU_USAGE_COPY_DST,
  GPU_USAGE_COPY_SRC,
  GPU_USAGE_STORAGE,
  HEADER_SIZE,
  SURFACE_OFFSET_BOUNDS,
  SURFACE_OFFSET_ELEVATION,
  SURFACE_OFFSET_FLAGS,
  SURFACE_OFFSET_THICKNESS,
  SURFACE_STRIDE,
} from "./layout";
import type { GpuBufferLike, SceneBindings } from "./uploader";
import type { BandRegion } from "./tiles";
import { assertBandRegion } from "./tiles";
import type { GpuTimestampWritesLike } from "./timestamp-profiler";
import { validatedHeaderFor } from "./validate";
import type { ValidatedSceneToken } from "./validate";
import { BindGroupCache, endStage, stageEncoder } from "./frame-recorder";
import type { GpuFrameRecorder } from "./frame-recorder";
import { heightInputsMatchScene } from "./height-inputs";
import {
  COMPUTE_STAGE_VISIBILITY,
  GPU_USAGE_UNIFORM,
} from "./height-pass";
import type {
  GpuBindGroupLayoutLike,
  GpuComputeDeviceLike,
  GpuComputePipelineLike,
  GpuPipelineLayoutLike,
  GpuShaderModuleLike,
  HeightPassProvenance,
  HeightPassSnapshot,
} from "./height-pass";
import type { ShadowOptions } from "../shadow";
import {
  computeShadowSweepDirections,
  planShadowSweeps,
  sanitizeAngularRadius,
  sanitizeShadowSamples,
} from "../shadow-sampling";
import type { ShadowResolution, ShadowSweepFramePlan } from "../shadow-sampling";
import {
  SHADOW_DECIMATED_WORKGROUP_SIZE,
  SHADOW_FINALIZE_WGSL,
  SHADOW_FINALIZE_WORKGROUP_SIZE,
  SHADOW_PACK_DECIMATED_WGSL,
  SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH,
  SHADOW_UPSAMPLE_WGSL,
  shadowFinalizeWgsl,
  SHADOW_TILE,
  SHADOW_PACK_WGSL,
  shadowPlaneWords,
  SHADOW_MAX_ELEVATIONS,
  SHADOW_MAX_SWEEPS,
  SHADOW_OUTPUT_BYTES_PER_TEXEL,
  SHADOW_PARAMS_BYTE_LENGTH,
  SHADOW_SWEEP_RECORD_BYTES,
  SHADOW_SWEEP_WGSL,
  SHADOW_WORKGROUP_SIZE,
} from "./shadow-pass-wgsl";

/**
 * GPU shadow visibility stage (phase 3-1: height-field SWEEPS) — a WebGPU
 * compute pass that produces the GPU-resident visibility field from the #25
 * height / caster-height / object-id fields with no readback. The CPU
 * reference is `shadow.ts` (`computeVisibility`); the shared sweep plan comes
 * from `planShadowSweeps`, so both walk identical lines with identical f32
 * slopes. See `shadow-pass-wgsl.ts` for the kernels.
 *
 * ## One compute pass
 *
 * 0. pack (only when the height fields changed since the last build): the
 *    (caster, receiver) height pairs in row-major and column-major layout,
 *    retained across light-only frames;
 * 1. sweep: one invocation per (sweep, line) — `ceil(totalLines / 64)`
 *    workgroups — writing per-step occlusion bits into per-sweep bit planes
 *    (line layout, no atomics; skipped when the scene has no casting
 *    surface);
 * 2. finalize: one invocation per texel, which gathers the bits of every
 *    sweep into the f32 visibility (receiver rules applied).
 *
 * The output is always the full render extent: a shadow reaches far along
 * the light, and the sweep costs the same for any band, so a #32 band
 * `region` is accepted and ignored (the whole field is recomputed; texels
 * outside the band come out identical to what a full frame computes).
 *
 * ## Validation before any device call
 *
 * Unchanged from the ray-march pass: strict scene validation, binding
 * provenance (exact scene bytes, one HeightPass dispatch for every field),
 * extents / formats / usages / sizes of the height fields, the surfaces
 * section, storage binding and allocation limits.
 *
 * ## Options
 *
 * `sanitizeShadowOptions` maps the options to finite f32 values: `bias`
 * (default 0.5, >= 0), `maxDistance` (default `sceneDiagonal / |L.xy|`),
 * `samples` ({1,4,8,16}, default 4). `stepSize` and `resolution` are
 * deprecated and ignored (reported as 0.5 / "full").
 *
 * ## Retention
 *
 * The packed (caster, receiver) height pairs are retained while the HeightPass
 * provenance (one per height dispatch) and the buffers are unchanged. Every
 * bit-plane word a texel maps to is rewritten each frame (no clearing).
 *
 * ## Phase 3-2: the decimated interactive tier (`input.scale` 2 or 4)
 *
 * With `scale > 1` the same sweep kernel runs on a decimated raster
 * (`ceil(w / scale) x ceil(h / scale)`, planned at `dpr / scale` so every
 * length keeps its scene-unit meaning) built from the height fields by
 * `SHADOW_PACK_DECIMATED_WGSL` (caster MAX, receiver MIN per block; retained
 * like the full-resolution pack, in its own buffer). The finalize writes the
 * decimated coverage without the receiver rules, and `SHADOW_UPSAMPLE_WGSL`
 * writes the render-resolution visibility (receiver rules + height-gated
 * bilinear upsample, gate `bias + scale / dpr`). The output binding, its
 * extent and `decimation` (the OUTPUT raster, always 1) are unchanged;
 * `lastDispatch.sweepScale` reports the scale. `scale` 1 (the default) is
 * the full-quality path, unchanged.
 */
export const SHADOW_PASS_OUTPUT_USAGE =
  GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC | GPU_USAGE_COPY_DST;

/** Largest u32 value; the texel count packed into the uniform must fit it. */
const U32_MAX = 0xffffffff;

/** Default `maxStorageBufferBindingSize` / `maxBufferSize` (spec minimum). */
const DEFAULT_MAX_STORAGE_BYTES = 256 * 1024 * 1024;

/** Default `maxComputeWorkgroupsPerDimension` (spec minimum). */
const DEFAULT_MAX_WORKGROUPS = 65535;

/** Smallest legal allocation for pass-owned buffers. */
const MIN_PASS_ALLOCATION_BYTES = 16;

const DEPRECATED_STEP_SIZE = 0.5;
const DEFAULT_BIAS = 0.5;

/** Host binding view of a #25 scalar field output (narrow structural type). */
export interface ShadowFieldBinding {
  /** the EXACT #25 output buffer (never a copy) */
  readonly buffer: GpuBufferLike;
  /** logical field bytes (== width * height * 4) */
  readonly byteLength: number;
  /** #25 output format; f32 for heights, u32 for objectId */
  readonly format: "f32" | "u32";
  /** must include STORAGE (the shader reads the buffer as storage) */
  readonly usage: number;
  /** render extent width (texels) */
  readonly width: number;
  /** render extent height (texels) */
  readonly height: number;
  /**
   * O(1) identity of the successful #25 dispatch this field came from.
   * Every field in one ShadowPass input must share this exact object; its
   * `sceneBytes` must also match the dispatched encoded scene.
   */
  readonly provenance: HeightPassProvenance;
}

/** Effective (sanitized + f32-rounded) shadow options actually dispatched. */
export interface ShadowEffectiveOptions {
  /** deprecated: always 0.5 (the sweep has no step option) */
  readonly stepSize: number;
  readonly bias: number;
  readonly maxDistance: number;
  /** sanitized area-light sample count ({1,4,8,16}; default 4): azimuth sweeps */
  readonly samples: number;
  /** deprecated: always "full" (the field is always render resolution) */
  readonly resolution: ShadowResolution;
}

/** Sanitization context. */
export interface ShadowSanitizeContext {
  /** logical scene diagonal in scene units (maxDistance default base) */
  readonly sceneDiagonal: number;
  /** |light.xy| of the f32-packed light direction */
  readonly lightXYLength: number;
}

export interface ShadowPassInput {
  /** the EXACT encoded scene (bytes provenance + header, strict-validated) */
  readonly scene: EncodedScene;
  /** the EXACT SceneUploader bindings whose provenance is `scene.bytes` */
  readonly bindings: SceneBindings;
  /** #25 full visible height binding, consumed DIRECTLY */
  readonly height: ShadowFieldBinding;
  /** #27 caster-only height binding, consumed DIRECTLY */
  readonly casterHeight: ShadowFieldBinding;
  /** #25 object-id binding, consumed DIRECTLY */
  readonly objectId: ShadowFieldBinding;
  /** CPU-compatible shadow options; sanitized like the oracle */
  readonly options?: ShadowOptions;
  /**
   * #32 band (inclusive render rows). Validated and then IGNORED: the sweep
   * always recomputes the whole field (identical values outside the band).
   */
  readonly region?: BandRegion;
  /** Optional real GPU timestamp-query writes for this compute pass. */
  readonly timestampWrites?: GpuTimestampWritesLike;
  /** Frame recorder: encode into the frame's shared command encoder. */
  readonly recorder?: GpuFrameRecorder;
  /** Proof that `scene.bytes` was already strictly validated this frame. */
  readonly validated?: ValidatedSceneToken;
  /**
   * Phase 3-2 interactive tier: sweep raster decimation (1 = full quality,
   * the default; 2 or 4). Any other value is treated as 1.
   */
  readonly scale?: number;
}

/** Stable read-only output binding for later lighting/presentation. */
export interface ShadowOutputBinding {
  readonly buffer: GpuBufferLike;
  /** logical bytes == 4 * width * height (tightly packed f32 scalars) */
  readonly byteLength: number;
  readonly format: "f32";
  readonly channels: 1;
  /** `STORAGE | COPY_SRC | COPY_DST` */
  readonly usage: number;
}

export interface ShadowPassLastDispatch {
  readonly renderWidth: number;
  readonly renderHeight: number;
  /** always 1 (render-resolution field) */
  readonly decimation: number;
  readonly outputWidth: number;
  readonly outputHeight: number;
  /** sweep workgroups (ceil(totalLines / SHADOW_WORKGROUP_SIZE); 0 without casters) */
  readonly workgroupCountX: number;
  /** finalize workgroups (grid stride over texels) */
  readonly finalizeWorkgroups: number;
  /** deprecated: 0 (no march steps) */
  readonly stepCount: number;
  /** active sweeps / lines over all sweeps */
  readonly sweepCount: number;
  readonly lineCount: number;
  /** whether any sweep had a finite maxDistance window */
  readonly windowed: boolean;
  readonly surfaceCount: number;
  /** number of ABI surfaces with FLAG_CASTS_SHADOW */
  readonly casterSurfaceCount: number;
  /** host-derived conservative caster-top bound (f32) */
  readonly maxCasterHeight: number;
  /** false when every texel is lit without sweeping */
  readonly hasCasters: boolean;
  /** phase 3-2: sweep raster decimation of the dispatch (1 = full quality) */
  readonly sweepScale: number;
}

/** Stable read-only snapshot of the visibility field after the last dispatch. */
export interface ShadowPassSnapshot {
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
  readonly workgroupSize: number;
  /** always 1 (render-resolution field) */
  readonly decimation: number;
  readonly outputWidth: number;
  readonly outputHeight: number;
  readonly output: ShadowOutputBinding;
  readonly options: ShadowEffectiveOptions;
  readonly lastDispatch: ShadowPassLastDispatch;
  /** the per-HeightPass-dispatch provenance of the consumed height bindings */
  readonly provenance: HeightPassProvenance;
}

export interface ShadowPassDispatchStats {
  readonly newAllocations: number;
  readonly allocationCount: number;
  readonly totalAllocationBytes: number;
  /** sweep workgroups dispatched (0 when the scene has no casters) */
  readonly workgroupCountX: number;
  /** queue.submit calls (0 when recorded into a frame recorder) */
  readonly submissions: number;
  /**
   * Column-major height-field copies built by this dispatch: 1 when rebuilt
   * (an x-major sweep runs and the height fields changed), 0 when retained or
   * not needed. Absent on skipped-stage reports.
   */
  readonly packBuilds?: number;
}

/**
 * Sanitize `ShadowOptions` to the effective values. `maxDistance` defaults
 * to `sceneDiagonal / |L.xy|` (or `sceneDiagonal` for a vertical light);
 * every value is judged after f32 rounding.
 */
export function sanitizeShadowOptions(
  options: ShadowOptions = {},
  ctx: ShadowSanitizeContext,
): ShadowEffectiveOptions {
  const defaultMaxDistance = Math.fround(
    ctx.lightXYLength > 1e-6 ? ctx.sceneDiagonal / ctx.lightXYLength : ctx.sceneDiagonal,
  );
  return {
    stepSize: DEPRECATED_STEP_SIZE,
    bias: sanitizeF32NonNegative(options.bias, DEFAULT_BIAS),
    maxDistance: sanitizeF32StrictPositive(options.maxDistance, defaultMaxDistance),
    samples: sanitizeShadowSamples(options.samples),
    resolution: "full",
  };
}

/**
 * Build the narrow height/casterHeight/objectId bindings consumed by
 * `ShadowPass` from the #25 output snapshot — the exact output buffers, the
 * snapshot render extent, and its per-dispatch O(1) provenance token so
 * `ShadowPass` can reject foreign scenes or fields mixed across executions.
 */
export function shadowHeightBindingsFromHeightPass(snapshot: HeightPassSnapshot): {
  readonly height: ShadowFieldBinding;
  readonly casterHeight: ShadowFieldBinding;
  readonly objectId: ShadowFieldBinding;
} {
  const field = (binding: HeightPassSnapshot["outputs"]["height"]): ShadowFieldBinding => ({
    buffer: binding.buffer,
    byteLength: binding.byteLength,
    format: binding.format as "f32" | "u32",
    usage: binding.usage,
    width: snapshot.width,
    height: snapshot.height,
    provenance: snapshot.provenance,
  });
  return {
    height: field(snapshot.outputs.height),
    casterHeight: field(snapshot.outputs.casterHeight),
    objectId: field(snapshot.outputs.objectId),
  };
}

type ShadowAllocationName =
  | "uniform"
  | "outVisibility"
  | "planes"
  | "fields"
  // phase 3-2 decimated tier (allocated on first use only)
  | "fieldsLow"
  | "lowVisibility"
  | "upsampleUniform";

interface CachedShadowPipeline {
  sweepLayout: GpuBindGroupLayoutLike;
  sweepPipelineLayout: GpuPipelineLayoutLike;
  sweepPipeline: GpuComputePipelineLike;
  sweepModule: GpuShaderModuleLike;
  finalizeLayout: GpuBindGroupLayoutLike;
  finalizePipelineLayout: GpuPipelineLayoutLike;
  finalizePipeline: GpuComputePipelineLike;
  finalizeModule: GpuShaderModuleLike;
  packLayout: GpuBindGroupLayoutLike;
  packPipelineLayout: GpuPipelineLayoutLike;
  packPipeline: GpuComputePipelineLike;
  packModule: GpuShaderModuleLike;
}

/** Phase 3-2 decimated-tier pipelines (built on first use only). */
interface CachedDecimatedPipeline {
  finalizePipeline: GpuComputePipelineLike;
  finalizeModule: GpuShaderModuleLike;
  packLayout: GpuBindGroupLayoutLike;
  packPipeline: GpuComputePipelineLike;
  packModule: GpuShaderModuleLike;
  upsampleLayout: GpuBindGroupLayoutLike;
  upsamplePipeline: GpuComputePipelineLike;
  upsampleModule: GpuShaderModuleLike;
}

interface CasterInfo {
  readonly hasCasters: boolean;
  readonly casterSurfaceCount: number;
  readonly maxCasterHeight: number;
}

export class ShadowPass {
  private readonly allocations = new Map<ShadowAllocationName, GpuBufferLike>();
  private readonly allocationSizes = new Map<ShadowAllocationName, number>();
  private readonly uniformBytes = new Uint8Array(SHADOW_PARAMS_BYTE_LENGTH);
  private newAllocations = 0;
  private lastDispatch: ShadowPassLastDispatch | null = null;
  private lastOptions: ShadowEffectiveOptions | null = null;
  private lastDpr = 0;
  private lastProvenance: HeightPassProvenance | null = null;
  private cached: CachedShadowPipeline | null = null;
  private readonly sweepGroup = new BindGroupCache();
  private readonly finalizeGroup = new BindGroupCache();
  private readonly packGroup = new BindGroupCache();
  /**
   * The packed height pairs depend only on the height fields:
   * rebuilt when the HeightPass provenance (one per height dispatch), an
   * input buffer or the copy allocation changed, retained otherwise.
   */
  private packSource: {
    readonly provenance: HeightPassProvenance;
    readonly height: GpuBufferLike;
    readonly casterHeight: GpuBufferLike;
    readonly fields: GpuBufferLike;
    readonly width: number;
    readonly height_: number;
  } | null = null;
  private lastPackBuilds = 0;
  private cachedDecimated: CachedDecimatedPipeline | null = null;
  private readonly lowSweepGroup = new BindGroupCache();
  private readonly lowFinalizeGroup = new BindGroupCache();
  private readonly lowPackGroup = new BindGroupCache();
  private readonly upsampleGroup = new BindGroupCache();
  private readonly upsampleUniformBytes = new Uint8Array(SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH);
  /** retention of the decimated pairs (same rule as `packSource`, plus the scale) */
  private lowPackSource: {
    readonly provenance: HeightPassProvenance;
    readonly height: GpuBufferLike;
    readonly casterHeight: GpuBufferLike;
    readonly fields: GpuBufferLike;
    readonly width: number;
    readonly height_: number;
    readonly scale: number;
  } | null = null;

  constructor(private readonly device: GpuComputeDeviceLike) {}

  /**
   * Compute the visibility field for one #25 snapshot bound to the exact
   * encoded scene/upload. Validation, limits and allocation bounds run
   * BEFORE any device call; execution is one uniform write and one compute
   * pass (sweep + finalize).
   */
  dispatch(input: ShadowPassInput): ShadowPassDispatchStats {
    const scene = input.scene;
    const header = validatedHeaderFor(scene.bytes, input.validated);
    if (input.bindings.provenance !== scene.bytes) {
      throw new Error(
        "bindings provenance does not match the dispatched scene: " +
          "upload the exact EncodedScene being dispatched and reuse its bindings",
      );
    }
    if (input.bindings.sceneByteLength !== header.totalByteLength) {
      throw new Error(
        `bindings.sceneByteLength ${input.bindings.sceneByteLength} != scene byte length ${header.totalByteLength}`,
      );
    }
    this.assertSurfacesSection(header.surfaceCount, input.bindings);
    this.assertExtent(header, scene.bytes, input);
    assertBandRegion(input.region, header.renderHeight);

    const width = header.renderWidth;
    const height = header.renderHeight;
    const texelCount = width * height;
    const lightXYLength = Math.hypot(header.lightDirection.x, header.lightDirection.y);
    const sceneDiagonal = Math.hypot(width / header.dpr, height / header.dpr);
    const options = sanitizeShadowOptions(input.options, { sceneDiagonal, lightXYLength });
    const angularRadius = sanitizeAngularRadius(header.lightAngularRadius);
    const soft = angularRadius > 0 && options.samples > 1;
    const caster = this.readCasterInfo(scene.bytes, header);
    const scale = input.scale === 2 || input.scale === 4 ? input.scale : 1;
    if (scale !== 1) {
      return this.dispatchDecimated(input, header, options, angularRadius, soft, caster, scale);
    }
    const plan = planShadowSweeps(
      computeShadowSweepDirections(header.lightDirection, soft ? angularRadius : 0, soft ? options.samples : 1),
      width,
      height,
      header.dpr,
      options.maxDistance,
      { maxCasterHeight: caster.maxCasterHeight, bias: options.bias },
    );
    if (plan.sweeps.length > SHADOW_MAX_SWEEPS || plan.elevations > SHADOW_MAX_ELEVATIONS) {
      throw new Error(`shadow plan exceeds the uniform capacity (${plan.sweeps.length} sweeps, ${plan.elevations} elevations)`);
    }
    const windowed = plan.sweeps.some((s) => s.window !== 0);
    let totalLines = 0;
    let planeWords = 0;
    const planeOffsets: number[] = [];
    for (const sweep of plan.sweeps) {
      totalLines += sweep.lineCount;
      planeOffsets.push(planeWords);
      planeWords += shadowPlaneWords(sweep.xMajor ? width : height, sweep.lineCount);
    }

    const sweepWorkgroups = caster.hasCasters ? Math.ceil(totalLines / SHADOW_WORKGROUP_SIZE) : 0;

    const maxWorkgroups = this.assertDeviceLimits();
    if (sweepWorkgroups > maxWorkgroups) {
      throw new Error(
        `shadow sweep needs ${sweepWorkgroups} workgroups > maxComputeWorkgroupsPerDimension ${maxWorkgroups}`,
      );
    }
    const tilesX = Math.ceil(width / SHADOW_TILE);
    const tilesY = Math.ceil(height / SHADOW_TILE);
    if (tilesX > maxWorkgroups || tilesY > maxWorkgroups) {
      throw new Error(`shadow pack tiles ${tilesX}x${tilesY} exceed maxComputeWorkgroupsPerDimension ${maxWorkgroups}`);
    }
    const finalizeWorkgroups = Math.max(
      1,
      Math.min(Math.ceil(texelCount / SHADOW_FINALIZE_WORKGROUP_SIZE), maxWorkgroups),
    );
    const needsPack = caster.hasCasters && plan.sweeps.length > 0;
    const fieldsBytes = texelCount * 2 * 8;
    const outputBytes = texelCount * SHADOW_OUTPUT_BYTES_PER_TEXEL;
    const fieldBindingBytes = texelCount * 4;
    const planeBytes = Math.max(planeWords * 4, MIN_PASS_ALLOCATION_BYTES);
    const surfacesBindingBytes = Math.max(header.surfaceCount * SURFACE_STRIDE, SURFACE_STRIDE);
    this.assertStorageBindingsWithinLimit([
      ["height input", fieldBindingBytes],
      ["casterHeight input", fieldBindingBytes],
      ["objectId input", fieldBindingBytes],
      ["surfaces input", surfacesBindingBytes],
      ["shadow output", outputBytes],
      ["shadow bit planes", planeBytes],
      ["shadow packed heights", fieldsBytes],

    ]);
    this.assertAllocationWithinLimits(SHADOW_PARAMS_BYTE_LENGTH, "params uniform");
    this.assertAllocationWithinLimits(outputBytes, "shadow output");
    this.assertAllocationWithinLimits(planeBytes, "shadow bit planes");

    this.ensureAllocation("uniform", SHADOW_PARAMS_BYTE_LENGTH, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.ensureAllocation("outVisibility", outputBytes, SHADOW_PASS_OUTPUT_USAGE);
    this.ensureAllocation("planes", planeBytes, GPU_USAGE_STORAGE);
    this.assertAllocationWithinLimits(fieldsBytes, "shadow packed heights");
    this.ensureAllocation("fields", fieldsBytes, GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC);

    const uniform = this.allocation("uniform");
    const planes = this.allocation("planes");
    const fields = this.allocation("fields");
    const cached = this.ensurePipeline();
    const sweepGroup = this.sweepGroup.get(this.device, {
      label: "ukibori-shadow-sweep",
      layout: cached.sweepLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform, size: SHADOW_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: fields, size: fieldsBytes } },
        { binding: 2, resource: { buffer: planes, size: planeBytes } },
      ],
    });
    const packGroup = this.packGroup.get(this.device, {
      label: "ukibori-shadow-pack",
      layout: cached.packLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform, size: SHADOW_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: input.height.buffer, size: fieldBindingBytes } },
        { binding: 2, resource: { buffer: input.casterHeight.buffer, size: fieldBindingBytes } },
        { binding: 3, resource: { buffer: fields, size: fieldsBytes } },
      ],
    });
    const retained = this.packSource;
    const buildPack =
      needsPack &&
      (retained === null ||
        retained.provenance !== input.height.provenance ||
        retained.height !== input.height.buffer ||
        retained.casterHeight !== input.casterHeight.buffer ||
        retained.fields !== fields ||
        retained.width !== width ||
        retained.height_ !== height);
    // A failed encode/submit must never leave copies that were not rebuilt
    // marked as current.
    if (buildPack) this.packSource = null;
    const finalizeGroup = this.finalizeGroup.get(this.device, {
      label: "ukibori-shadow-finalize",
      layout: cached.finalizeLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform, size: SHADOW_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: planes, size: planeBytes } },
        { binding: 2, resource: { buffer: input.objectId.buffer, size: fieldBindingBytes } },
        { binding: 3, resource: { buffer: input.bindings.surfaces.buffer, size: surfacesBindingBytes } },
        { binding: 4, resource: { buffer: this.allocation("outVisibility"), size: outputBytes } },
      ],
    });

    this.packUniform(header, options, plan, caster, totalLines, windowed, planeOffsets);
    this.device.queue.writeBuffer(uniform, 0, this.uniformBytes);
    const encoder = stageEncoder(this.device, input.recorder, "ukibori-shadow-pass");
    const pass = encoder.beginComputePass(
      input.timestampWrites === undefined ? undefined : { timestampWrites: input.timestampWrites },
    );
    if (buildPack) {
      pass.setPipeline(cached.packPipeline);
      pass.setBindGroup(0, packGroup);
      pass.dispatchWorkgroups(tilesX, tilesY);
    }
    if (sweepWorkgroups > 0) {
      pass.setPipeline(cached.sweepPipeline);
      pass.setBindGroup(0, sweepGroup);
      pass.dispatchWorkgroups(sweepWorkgroups);
    }
    pass.setPipeline(cached.finalizePipeline);
    pass.setBindGroup(0, finalizeGroup);
    pass.dispatchWorkgroups(finalizeWorkgroups);
    pass.end();
    const submissions = endStage(this.device, input.recorder, encoder, false);
    if (buildPack) {
      this.packSource = {
        provenance: input.height.provenance,
        height: input.height.buffer,
        casterHeight: input.casterHeight.buffer,
        fields,
        width,
        height_: height,
      };
    }
    this.lastPackBuilds = buildPack ? 1 : 0;

    this.lastDispatch = {
      renderWidth: width,
      renderHeight: height,
      decimation: 1,
      outputWidth: width,
      outputHeight: height,
      workgroupCountX: sweepWorkgroups,
      finalizeWorkgroups,
      stepCount: 0,
      sweepCount: plan.sweeps.length,
      lineCount: totalLines,
      windowed,
      surfaceCount: header.surfaceCount,
      casterSurfaceCount: caster.casterSurfaceCount,
      maxCasterHeight: caster.maxCasterHeight,
      hasCasters: caster.hasCasters,
      sweepScale: 1,
    };
    this.lastOptions = options;
    this.lastDpr = header.dpr;
    this.lastProvenance = input.height.provenance;
    const stats: ShadowPassDispatchStats = {
      newAllocations: this.newAllocations,
      allocationCount: this.allocations.size,
      totalAllocationBytes: sumOf(this.allocationSizes),
      workgroupCountX: sweepWorkgroups,
      submissions,
      packBuilds: this.lastPackBuilds,
    };
    this.newAllocations = 0;
    return stats;
  }

  /**
   * Phase 3-2 decimated tier (`scale` 2 or 4): pack (retained) -> sweep ->
   * finalize (decimated coverage, no receiver rules) -> upsample (render
   * extent, receiver rules), one compute pass. The input validation already
   * ran in `dispatch`.
   */
  private dispatchDecimated(
    input: ShadowPassInput,
    header: ReturnType<typeof validatedHeaderFor>,
    options: ShadowEffectiveOptions,
    angularRadius: number,
    soft: boolean,
    caster: CasterInfo,
    scale: number,
  ): ShadowPassDispatchStats {
    const width = header.renderWidth;
    const height = header.renderHeight;
    const texelCount = width * height;
    const lowWidth = Math.ceil(width / scale);
    const lowHeight = Math.ceil(height / scale);
    const lowCount = lowWidth * lowHeight;
    const lowDpr = header.dpr / scale;
    const plan = planShadowSweeps(
      computeShadowSweepDirections(header.lightDirection, soft ? angularRadius : 0, soft ? options.samples : 1),
      lowWidth,
      lowHeight,
      lowDpr,
      options.maxDistance,
      { maxCasterHeight: caster.maxCasterHeight, bias: options.bias },
    );
    if (plan.sweeps.length > SHADOW_MAX_SWEEPS || plan.elevations > SHADOW_MAX_ELEVATIONS) {
      throw new Error(`shadow plan exceeds the uniform capacity (${plan.sweeps.length} sweeps, ${plan.elevations} elevations)`);
    }
    const windowed = plan.sweeps.some((s) => s.window !== 0);
    let totalLines = 0;
    let planeWords = 0;
    const planeOffsets: number[] = [];
    for (const sweep of plan.sweeps) {
      totalLines += sweep.lineCount;
      planeOffsets.push(planeWords);
      planeWords += shadowPlaneWords(sweep.xMajor ? lowWidth : lowHeight, sweep.lineCount);
    }
    const sweepWorkgroups = caster.hasCasters ? Math.ceil(totalLines / SHADOW_WORKGROUP_SIZE) : 0;
    const maxWorkgroups = this.assertDeviceLimits();
    if (sweepWorkgroups > maxWorkgroups) {
      throw new Error(
        `shadow sweep needs ${sweepWorkgroups} workgroups > maxComputeWorkgroupsPerDimension ${maxWorkgroups}`,
      );
    }
    const finalizeWorkgroups = Math.max(1, Math.min(Math.ceil(lowCount / SHADOW_FINALIZE_WORKGROUP_SIZE), maxWorkgroups));
    const packWorkgroups = Math.max(1, Math.min(Math.ceil(lowCount / SHADOW_DECIMATED_WORKGROUP_SIZE), maxWorkgroups));
    const upsampleWorkgroups = Math.max(1, Math.min(Math.ceil(texelCount / SHADOW_DECIMATED_WORKGROUP_SIZE), maxWorkgroups));
    const needsPack = caster.hasCasters && plan.sweeps.length > 0;
    const fieldsBytes = lowCount * 2 * 8;
    const lowBytes = lowCount * 4;
    const outputBytes = texelCount * SHADOW_OUTPUT_BYTES_PER_TEXEL;
    const fieldBindingBytes = texelCount * 4;
    const planeBytes = Math.max(planeWords * 4, MIN_PASS_ALLOCATION_BYTES);
    const surfacesBindingBytes = Math.max(header.surfaceCount * SURFACE_STRIDE, SURFACE_STRIDE);
    this.assertStorageBindingsWithinLimit([
      ["height input", fieldBindingBytes],
      ["casterHeight input", fieldBindingBytes],
      ["objectId input", fieldBindingBytes],
      ["surfaces input", surfacesBindingBytes],
      ["shadow output", outputBytes],
      ["shadow bit planes", planeBytes],
      ["shadow decimated heights", fieldsBytes],
      ["shadow decimated visibility", lowBytes],
    ]);
    this.assertAllocationWithinLimits(SHADOW_PARAMS_BYTE_LENGTH, "params uniform");
    this.assertAllocationWithinLimits(outputBytes, "shadow output");
    this.assertAllocationWithinLimits(planeBytes, "shadow bit planes");
    this.assertAllocationWithinLimits(fieldsBytes, "shadow decimated heights");
    this.assertAllocationWithinLimits(lowBytes, "shadow decimated visibility");
    this.ensureAllocation("uniform", SHADOW_PARAMS_BYTE_LENGTH, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.ensureAllocation("upsampleUniform", SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.ensureAllocation("outVisibility", outputBytes, SHADOW_PASS_OUTPUT_USAGE);
    this.ensureAllocation("planes", planeBytes, GPU_USAGE_STORAGE);
    this.ensureAllocation("fieldsLow", fieldsBytes, GPU_USAGE_STORAGE);
    this.ensureAllocation("lowVisibility", lowBytes, GPU_USAGE_STORAGE);
    const uniform = this.allocation("uniform");
    const upsampleUniform = this.allocation("upsampleUniform");
    const planes = this.allocation("planes");
    const fields = this.allocation("fieldsLow");
    const lowVisibility = this.allocation("lowVisibility");
    const output = this.allocation("outVisibility");
    const cached = this.ensurePipeline();
    const decimated = this.ensureDecimatedPipeline(cached);
    const sweepGroup = this.lowSweepGroup.get(this.device, {
      label: "ukibori-shadow-sweep-decimated",
      layout: cached.sweepLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform, size: SHADOW_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: fields, size: fieldsBytes } },
        { binding: 2, resource: { buffer: planes, size: planeBytes } },
      ],
    });
    const packGroup = this.lowPackGroup.get(this.device, {
      label: "ukibori-shadow-pack-decimated",
      layout: decimated.packLayout,
      entries: [
        { binding: 0, resource: { buffer: upsampleUniform, size: SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: input.height.buffer, size: fieldBindingBytes } },
        { binding: 2, resource: { buffer: input.casterHeight.buffer, size: fieldBindingBytes } },
        { binding: 3, resource: { buffer: fields, size: fieldsBytes } },
      ],
    });
    const finalizeGroup = this.lowFinalizeGroup.get(this.device, {
      label: "ukibori-shadow-finalize-decimated",
      layout: cached.finalizeLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform, size: SHADOW_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: planes, size: planeBytes } },
        { binding: 2, resource: { buffer: input.objectId.buffer, size: fieldBindingBytes } },
        { binding: 3, resource: { buffer: input.bindings.surfaces.buffer, size: surfacesBindingBytes } },
        { binding: 4, resource: { buffer: lowVisibility, size: lowBytes } },
      ],
    });
    const upsampleGroup = this.upsampleGroup.get(this.device, {
      label: "ukibori-shadow-upsample",
      layout: decimated.upsampleLayout,
      entries: [
        { binding: 0, resource: { buffer: upsampleUniform, size: SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH } },
        { binding: 1, resource: { buffer: lowVisibility, size: lowBytes } },
        { binding: 2, resource: { buffer: fields, size: fieldsBytes } },
        { binding: 3, resource: { buffer: input.height.buffer, size: fieldBindingBytes } },
        { binding: 4, resource: { buffer: input.objectId.buffer, size: fieldBindingBytes } },
        { binding: 5, resource: { buffer: input.bindings.surfaces.buffer, size: surfacesBindingBytes } },
        { binding: 6, resource: { buffer: output, size: outputBytes } },
      ],
    });
    const retained = this.lowPackSource;
    const buildPack =
      needsPack &&
      (retained === null ||
        retained.provenance !== input.height.provenance ||
        retained.height !== input.height.buffer ||
        retained.casterHeight !== input.casterHeight.buffer ||
        retained.fields !== fields ||
        retained.width !== width ||
        retained.height_ !== height ||
        retained.scale !== scale);
    // A failed encode/submit must never leave copies that were not rebuilt
    // marked as current.
    if (buildPack) this.lowPackSource = null;
    this.packUniform(
      { dpr: lowDpr, surfaceCount: header.surfaceCount, renderWidth: lowWidth, renderHeight: lowHeight },
      options, plan, caster, totalLines, windowed, planeOffsets,
    );
    this.device.queue.writeBuffer(uniform, 0, this.uniformBytes);
    const upView = new DataView(this.upsampleUniformBytes.buffer);
    upView.setUint32(0, width, true);
    upView.setUint32(4, height, true);
    upView.setUint32(8, lowWidth, true);
    upView.setUint32(12, lowHeight, true);
    upView.setUint32(16, scale, true);
    upView.setUint32(20, header.surfaceCount, true);
    upView.setUint32(24, caster.hasCasters ? 1 : 0, true);
    upView.setFloat32(28, Math.fround(options.bias + scale / header.dpr), true);
    this.device.queue.writeBuffer(upsampleUniform, 0, this.upsampleUniformBytes);
    const encoder = stageEncoder(this.device, input.recorder, "ukibori-shadow-pass");
    const pass = encoder.beginComputePass(
      input.timestampWrites === undefined ? undefined : { timestampWrites: input.timestampWrites },
    );
    if (buildPack) {
      pass.setPipeline(decimated.packPipeline);
      pass.setBindGroup(0, packGroup);
      pass.dispatchWorkgroups(packWorkgroups);
    }
    if (sweepWorkgroups > 0) {
      pass.setPipeline(cached.sweepPipeline);
      pass.setBindGroup(0, sweepGroup);
      pass.dispatchWorkgroups(sweepWorkgroups);
    }
    if (caster.hasCasters) {
      // also without sweeps (a vertical light: every sample lit), so the
      // decimated coverage is never stale
      pass.setPipeline(decimated.finalizePipeline);
      pass.setBindGroup(0, finalizeGroup);
      pass.dispatchWorkgroups(finalizeWorkgroups);
    }
    pass.setPipeline(decimated.upsamplePipeline);
    pass.setBindGroup(0, upsampleGroup);
    pass.dispatchWorkgroups(upsampleWorkgroups);
    pass.end();
    const submissions = endStage(this.device, input.recorder, encoder, false);
    if (buildPack) {
      this.lowPackSource = {
        provenance: input.height.provenance,
        height: input.height.buffer,
        casterHeight: input.casterHeight.buffer,
        fields,
        width,
        height_: height,
        scale,
      };
    }
    this.lastPackBuilds = buildPack ? 1 : 0;
    this.lastDispatch = {
      renderWidth: width,
      renderHeight: height,
      decimation: 1,
      outputWidth: width,
      outputHeight: height,
      workgroupCountX: sweepWorkgroups,
      finalizeWorkgroups,
      stepCount: 0,
      sweepCount: plan.sweeps.length,
      lineCount: totalLines,
      windowed,
      surfaceCount: header.surfaceCount,
      casterSurfaceCount: caster.casterSurfaceCount,
      maxCasterHeight: caster.maxCasterHeight,
      hasCasters: caster.hasCasters,
      sweepScale: scale,
    };
    this.lastOptions = options;
    this.lastDpr = header.dpr;
    this.lastProvenance = input.height.provenance;
    const stats: ShadowPassDispatchStats = {
      newAllocations: this.newAllocations,
      allocationCount: this.allocations.size,
      totalAllocationBytes: sumOf(this.allocationSizes),
      workgroupCountX: sweepWorkgroups,
      submissions,
      packBuilds: this.lastPackBuilds,
    };
    this.newAllocations = 0;
    return stats;
  }

  /**
   * Forget the retained packed height pairs so the next dispatch
   * rebuilds them (called by the pipeline when a frame failed before its
   * recorded work was submitted).
   */
  discardRetained(): void {
    this.packSource = null;
    this.lowPackSource = null;
  }

  /** Stable read-only snapshot; throws before the first successful dispatch. */
  getSnapshot(): ShadowPassSnapshot {
    if (this.lastDispatch === null || this.lastOptions === null) {
      throw new Error("no dispatch: dispatch() has not completed or dispose() was called");
    }
    const texelCount = this.lastDispatch.outputWidth * this.lastDispatch.outputHeight;
    return {
      width: this.lastDispatch.renderWidth,
      height: this.lastDispatch.renderHeight,
      dpr: this.lastDpr,
      workgroupSize: SHADOW_WORKGROUP_SIZE,
      decimation: 1,
      outputWidth: this.lastDispatch.outputWidth,
      outputHeight: this.lastDispatch.outputHeight,
      output: {
        buffer: this.allocation("outVisibility"),
        byteLength: texelCount * SHADOW_OUTPUT_BYTES_PER_TEXEL,
        format: "f32",
        channels: 1,
        usage: SHADOW_PASS_OUTPUT_USAGE,
      },
      options: this.lastOptions,
      lastDispatch: this.lastDispatch,
      provenance: this.lastProvenance as HeightPassProvenance,
    };
  }

  /** Destroy every owned GPU allocation (never foreign input buffers). Idempotent. */
  dispose(): void {
    for (const buffer of this.allocations.values()) {
      buffer.destroy();
    }
    this.allocations.clear();
    this.allocationSizes.clear();
    this.sweepGroup.clear();
    this.finalizeGroup.clear();
    this.packGroup.clear();
    this.packSource = null;
    this.lowSweepGroup.clear();
    this.lowFinalizeGroup.clear();
    this.lowPackGroup.clear();
    this.upsampleGroup.clear();
    this.lowPackSource = null;
    this.newAllocations = 0;
    this.lastDispatch = null;
    this.lastOptions = null;
    this.lastDpr = 0;
    this.lastProvenance = null;
  }

  // -- validation (all BEFORE any device call) ------------------------------

  private assertSurfacesSection(surfaceCount: number, bindings: SceneBindings): void {
    const expectedByteLength = surfaceCount * SURFACE_STRIDE;
    if (!Number.isSafeInteger(expectedByteLength) || expectedByteLength < 0) {
      throw new Error(
        `scene surfaces section byte length ${expectedByteLength} is invalid`,
      );
    }
    if (bindings.surfaces.byteLength !== expectedByteLength) {
      throw new Error(
        `scene surfaces binding byteLength ${bindings.surfaces.byteLength} != expected ${expectedByteLength}`,
      );
    }
    // The WGSL layout has a one-record minimum even for an empty logical
    // section; SceneUploader allocates the same ABI floor.
    const required = Math.max(expectedByteLength, SURFACE_STRIDE);
    if (bindings.surfaces.buffer.size < required) {
      throw new Error(
        `scene surfaces buffer size ${bindings.surfaces.buffer.size} < required ${required}`,
      );
    }
  }

  private assertExtent(
    header: { renderWidth: number; renderHeight: number; dpr: number },
    sceneBytes: Uint8Array,
    input: ShadowPassInput,
  ): void {
    if (!Number.isInteger(header.renderWidth) || header.renderWidth <= 0) {
      throw new Error(`renderWidth must be a positive integer, got ${header.renderWidth}`);
    }
    if (!Number.isInteger(header.renderHeight) || header.renderHeight <= 0) {
      throw new Error(`renderHeight must be a positive integer, got ${header.renderHeight}`);
    }
    const texelCount = header.renderWidth * header.renderHeight;
    if (!Number.isSafeInteger(texelCount) || texelCount > U32_MAX) {
      throw new Error(
        `render texel count ${header.renderWidth}x${header.renderHeight} exceeds ` +
          `u32 (${U32_MAX}) or safe integers`,
      );
    }
    const provenance = input.height.provenance;
    if (
      input.casterHeight.provenance !== provenance ||
      input.objectId.provenance !== provenance
    ) {
      throw new Error(
        "mixed HeightPass provenance: height, casterHeight and objectId must come " +
          "from one successful HeightPass dispatch",
      );
    }
    if (
      provenance.sceneBytes !== sceneBytes &&
      !heightInputsMatchScene(provenance, sceneBytes)
    ) {
      throw new Error(
        "height field provenance does not match the dispatched scene: the height-dependent " +
          "encoded sections differ — consume a complete HeightPass snapshot produced from " +
          "this exact EncodedScene (only light/env/exposure/material-VALUE-only changes may " +
          "combine a freshly uploaded scene with retained height fields)",
      );
    }
    if (
      provenance.width !== header.renderWidth ||
      provenance.height !== header.renderHeight ||
      provenance.dpr !== header.dpr
    ) {
      throw new Error(
        `HeightPass provenance extent ${provenance.width}x${provenance.height} at dpr ` +
          `${provenance.dpr} != render extent ${header.renderWidth}x${header.renderHeight} ` +
          `at dpr ${header.dpr}`,
      );
    }
    for (const [name, binding] of [
      ["height", input.height],
      ["casterHeight", input.casterHeight],
      ["objectId", input.objectId],
    ] as const) {
      if (binding.width !== header.renderWidth || binding.height !== header.renderHeight) {
        throw new Error(
          `${name} binding extent ${binding.width}x${binding.height} != render extent ` +
            `${header.renderWidth}x${header.renderHeight}`,
        );
      }
      const expectedBytes = texelCount * 4;
      if (binding.byteLength !== expectedBytes) {
        throw new Error(
          `${name} binding byteLength ${binding.byteLength} != expected ${expectedBytes} ` +
            `(${header.renderWidth}x${header.renderHeight} field)`,
        );
      }
      const expectedFormat = name === "objectId" ? "u32" : "f32";
      if (binding.format !== expectedFormat) {
        throw new Error(
          `${name} binding format ${String(binding.format)} != ${expectedFormat}`,
        );
      }
      if ((binding.usage & GPU_USAGE_STORAGE) === 0) {
        throw new Error(
          `${name} binding usage 0x${binding.usage.toString(16)} lacks STORAGE`,
        );
      }
      const required = Math.max(expectedBytes, MIN_PASS_ALLOCATION_BYTES);
      if (binding.buffer.size < required) {
        throw new Error(
          `${name} buffer size ${binding.buffer.size} < required ${required} ` +
            `(${header.renderWidth}x${header.renderHeight} field)`,
        );
      }
    }
  }

  /** Device-capability checks; returns `maxComputeWorkgroupsPerDimension`. */
  private assertDeviceLimits(): number {
    const limits = this.device.limits;
    const maxWorkgroupX = positiveLimit(limits.maxComputeWorkgroupSizeX, 256);
    const maxInvocations = positiveLimit(limits.maxComputeInvocationsPerWorkgroup, 256);
    const largest = Math.max(SHADOW_WORKGROUP_SIZE, SHADOW_FINALIZE_WORKGROUP_SIZE, SHADOW_TILE * SHADOW_TILE);
    if (largest > maxWorkgroupX || largest > maxInvocations) {
      throw new Error(
        `workgroup size ${largest} exceeds device limits ` +
          `(maxComputeWorkgroupSizeX ${maxWorkgroupX}, ` +
          `maxComputeInvocationsPerWorkgroup ${maxInvocations})`,
      );
    }
    return positiveLimit(limits.maxComputeWorkgroupsPerDimension, DEFAULT_MAX_WORKGROUPS);
  }

  private assertAllocationWithinLimits(byteLength: number, label: string): void {
    const limits = this.device.limits;
    const maxStorage = positiveLimit(limits.maxStorageBufferBindingSize, DEFAULT_MAX_STORAGE_BYTES);
    const maxBuffer = positiveLimit(limits.maxBufferSize, DEFAULT_MAX_STORAGE_BYTES);
    const bound = Math.min(maxStorage, maxBuffer);
    if (!Number.isSafeInteger(byteLength) || byteLength < 0 || byteLength > bound) {
      throw new Error(
        `${label} allocation of ${byteLength} bytes exceeds device limits ` +
          `(maxStorageBufferBindingSize ${maxStorage}, maxBufferSize ${maxBuffer})`,
      );
    }
  }

  /** Validate every exact range later supplied in `GPUBufferBinding.size`. */
  private assertStorageBindingsWithinLimit(
    bindings: ReadonlyArray<readonly [label: string, byteLength: number]>,
  ): void {
    const maxStorage = positiveLimit(
      this.device.limits.maxStorageBufferBindingSize,
      DEFAULT_MAX_STORAGE_BYTES,
    );
    const invalid = bindings.filter(([, byteLength]) =>
      !Number.isSafeInteger(byteLength) || byteLength <= 0 || byteLength > maxStorage,
    );
    if (invalid.length > 0) {
      throw new Error(
        `storage binding ranges exceed maxStorageBufferBindingSize ${maxStorage}: ` +
          invalid.map(([label, byteLength]) => `${label} ${byteLength} bytes`).join(", "),
      );
    }
  }

  /**
   * The conservative caster bound and caster presence from the CPU-resident,
   * strictly validated ABI surface records (never a GPU scan).
   */
  private readCasterInfo(
    bytes: Uint8Array,
    header: { surfaceCount: number },
  ): CasterInfo {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let casterSurfaceCount = 0;
    let maxCasterHeight = 0;
    for (let i = 0; i < header.surfaceCount; i++) {
      const record = HEADER_SIZE + i * SURFACE_STRIDE;
      const flags = view.getUint32(record + SURFACE_OFFSET_FLAGS, true);
      if ((flags & FLAG_CASTS_SHADOW) === 0) {
        continue;
      }
      casterSurfaceCount += 1;
      const elevation = view.getFloat32(record + SURFACE_OFFSET_ELEVATION, true);
      const thickness = view.getFloat32(record + SURFACE_OFFSET_THICKNESS, true);
      maxCasterHeight = Math.max(maxCasterHeight, Math.fround(elevation + thickness));
    }
    return { hasCasters: casterSurfaceCount > 0, casterSurfaceCount, maxCasterHeight };
  }

  // -- allocations ----------------------------------------------------------

  private ensureAllocation(
    name: ShadowAllocationName,
    byteLength: number,
    usage: number,
  ): GpuBufferLike {
    const required = Math.max(byteLength, MIN_PASS_ALLOCATION_BYTES);
    const current = this.allocations.get(name);
    if (current !== undefined && current.size >= required) {
      return current;
    }
    if (current !== undefined) {
      current.destroy();
    }
    const created = this.device.createBuffer({ size: required, usage, label: `ukibori-${name}` });
    this.allocations.set(name, created);
    this.allocationSizes.set(name, created.size);
    this.newAllocations += 1;
    return created;
  }

  private allocation(name: ShadowAllocationName): GpuBufferLike {
    const buffer = this.allocations.get(name);
    if (buffer === undefined) {
      throw new Error(`missing allocation for ${name}`);
    }
    return buffer;
  }

  // -- host packing (little-endian, offsets pinned by shadow-pass-wgsl.ts) --

  private packUniform(
    header: { dpr: number; surfaceCount: number; renderWidth: number; renderHeight: number },
    options: ShadowEffectiveOptions,
    plan: ShadowSweepFramePlan,
    caster: CasterInfo,
    totalLines: number,
    windowed: boolean,
    planeOffsets: readonly number[],
  ): void {
    const view = new DataView(this.uniformBytes.buffer);
    this.uniformBytes.fill(0);
    view.setFloat32(0, header.dpr, true);
    view.setFloat32(4, options.bias, true);
    view.setUint32(8, header.renderWidth, true);
    view.setUint32(12, header.renderHeight, true);
    view.setUint32(16, plan.sweeps.length, true);
    view.setUint32(20, totalLines, true);
    view.setUint32(24, windowed ? 1 : 0, true);
    view.setUint32(28, caster.hasCasters ? 1 : 0, true);
    view.setUint32(32, plan.litSamples, true);
    view.setUint32(36, plan.totalSamples, true);
    view.setUint32(40, plan.elevations, true);
    view.setUint32(44, header.surfaceCount, true);
    let lineOffset = 0;
    plan.sweeps.forEach((sweep, s) => {
      const o = 64 + s * SHADOW_SWEEP_RECORD_BYTES;
      view.setInt32(o, sweep.slopeFixed, true);
      view.setUint32(o + 4, sweep.xMajor ? 1 : 0, true);
      view.setUint32(o + 8, sweep.up ? 1 : 0, true);
      view.setUint32(o + 12, sweep.window, true);
      view.setInt32(o + 16, sweep.lineMin, true);
      view.setUint32(o + 20, sweep.lineCount, true);
      view.setUint32(o + 24, lineOffset, true);
      view.setUint32(o + 28, planeOffsets[s] ?? 0, true);
      for (let e = 0; e < sweep.slopeSteps.length; e++) {
        view.setFloat32(o + 32 + e * 4, sweep.slopeSteps[e], true);
      }
      lineOffset += sweep.lineCount;
    });
  }

  // -- pipelines ------------------------------------------------------------

  private ensurePipeline(): CachedShadowPipeline {
    if (this.cached !== null) {
      return this.cached;
    }
    const uniformEntry = {
      binding: 0,
      visibility: COMPUTE_STAGE_VISIBILITY,
      buffer: { type: "uniform", hasDynamicOffset: false, minBindingSize: SHADOW_PARAMS_BYTE_LENGTH },
    } as const;
    const storage = (binding: number, type: "storage" | "read-only-storage", minBindingSize: number) =>
      ({
        binding,
        visibility: COMPUTE_STAGE_VISIBILITY,
        buffer: { type, hasDynamicOffset: false, minBindingSize },
      }) as const;
    const sweepLayout = this.device.createBindGroupLayout({
      label: "ukibori-shadow-sweep",
      entries: [
        uniformEntry,
        storage(1, "read-only-storage", 8),
        storage(2, "storage", 4),
      ],
    });
    const packLayout = this.device.createBindGroupLayout({
      label: "ukibori-shadow-pack",
      entries: [
        uniformEntry,
        storage(1, "read-only-storage", 4),
        storage(2, "read-only-storage", 4),
        storage(3, "storage", 8),
      ],
    });
    const finalizeLayout = this.device.createBindGroupLayout({
      label: "ukibori-shadow-finalize",
      entries: [
        uniformEntry,
        storage(1, "read-only-storage", 4),
        storage(2, "read-only-storage", 4),
        storage(3, "read-only-storage", SURFACE_STRIDE),
        storage(4, "storage", SHADOW_OUTPUT_BYTES_PER_TEXEL),
      ],
    });
    const sweepModule = this.device.createShaderModule({ code: SHADOW_SWEEP_WGSL, label: "ukibori-shadow-sweep" });
    const finalizeModule = this.device.createShaderModule({ code: SHADOW_FINALIZE_WGSL, label: "ukibori-shadow-finalize" });
    const sweepPipelineLayout = this.device.createPipelineLayout({
      label: "ukibori-shadow-sweep",
      bindGroupLayouts: [sweepLayout],
    });
    const finalizePipelineLayout = this.device.createPipelineLayout({
      label: "ukibori-shadow-finalize",
      bindGroupLayouts: [finalizeLayout],
    });
    const sweepPipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-sweep",
      layout: sweepPipelineLayout,
      compute: { module: sweepModule, entryPoint: "main" },
    });
    const packModule = this.device.createShaderModule({ code: SHADOW_PACK_WGSL, label: "ukibori-shadow-pack" });
    const packPipelineLayout = this.device.createPipelineLayout({
      label: "ukibori-shadow-pack",
      bindGroupLayouts: [packLayout],
    });
    const packPipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-pack",
      layout: packPipelineLayout,
      compute: { module: packModule, entryPoint: "main" },
    });
    const finalizePipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-finalize",
      layout: finalizePipelineLayout,
      compute: { module: finalizeModule, entryPoint: "main" },
    });
    this.cached = {
      sweepLayout,
      sweepPipelineLayout,
      sweepPipeline,
      sweepModule,
      finalizeLayout,
      finalizePipelineLayout,
      finalizePipeline,
      finalizeModule,
      packLayout,
      packPipelineLayout,
      packPipeline,
      packModule,
    };
    return this.cached;
  }

  /** Phase 3-2: the decimated-tier pipelines, built on the first decimated dispatch. */
  private ensureDecimatedPipeline(cached: CachedShadowPipeline): CachedDecimatedPipeline {
    if (this.cachedDecimated !== null) {
      return this.cachedDecimated;
    }
    const entry = (binding: number, type: "uniform" | "storage" | "read-only-storage", minBindingSize: number) =>
      ({
        binding,
        visibility: COMPUTE_STAGE_VISIBILITY,
        buffer: { type, hasDynamicOffset: false, minBindingSize },
      }) as const;
    const packLayout = this.device.createBindGroupLayout({
      label: "ukibori-shadow-pack-decimated",
      entries: [
        entry(0, "uniform", SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH),
        entry(1, "read-only-storage", 4),
        entry(2, "read-only-storage", 4),
        entry(3, "storage", 8),
      ],
    });
    const upsampleLayout = this.device.createBindGroupLayout({
      label: "ukibori-shadow-upsample",
      entries: [
        entry(0, "uniform", SHADOW_UPSAMPLE_PARAMS_BYTE_LENGTH),
        entry(1, "read-only-storage", 4),
        entry(2, "read-only-storage", 8),
        entry(3, "read-only-storage", 4),
        entry(4, "read-only-storage", 4),
        entry(5, "read-only-storage", SURFACE_STRIDE),
        entry(6, "storage", SHADOW_OUTPUT_BYTES_PER_TEXEL),
      ],
    });
    const finalizeModule = this.device.createShaderModule({
      code: shadowFinalizeWgsl(false),
      label: "ukibori-shadow-finalize-decimated",
    });
    const finalizePipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-finalize-decimated",
      layout: cached.finalizePipelineLayout,
      compute: { module: finalizeModule, entryPoint: "main" },
    });
    const packModule = this.device.createShaderModule({ code: SHADOW_PACK_DECIMATED_WGSL, label: "ukibori-shadow-pack-decimated" });
    const packPipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-pack-decimated",
      layout: this.device.createPipelineLayout({ label: "ukibori-shadow-pack-decimated", bindGroupLayouts: [packLayout] }),
      compute: { module: packModule, entryPoint: "main" },
    });
    const upsampleModule = this.device.createShaderModule({ code: SHADOW_UPSAMPLE_WGSL, label: "ukibori-shadow-upsample" });
    const upsamplePipeline = this.device.createComputePipeline({
      label: "ukibori-shadow-upsample",
      layout: this.device.createPipelineLayout({ label: "ukibori-shadow-upsample", bindGroupLayouts: [upsampleLayout] }),
      compute: { module: upsampleModule, entryPoint: "main" },
    });
    this.cachedDecimated = {
      finalizePipeline,
      finalizeModule,
      packLayout,
      packPipeline,
      packModule,
      upsampleLayout,
      upsamplePipeline,
      upsampleModule,
    };
    return this.cachedDecimated;
  }
}

// -- helpers ----------------------------------------------------------------

function sanitizeF32StrictPositive(v: number | undefined, fallback: number): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    return fallback;
  }
  const rounded = Math.fround(v);
  if (!Number.isFinite(rounded) || rounded <= 0) {
    return fallback;
  }
  return rounded;
}

function sanitizeF32NonNegative(v: number | undefined, fallback: number): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    return fallback;
  }
  const rounded = Math.fround(v);
  if (!Number.isFinite(rounded) || rounded < 0) {
    return fallback;
  }
  return rounded;
}

function sumOf(sizes: Map<string, number>): number {
  let total = 0;
  for (const size of sizes.values()) {
    total += size;
  }
  return total;
}

function positiveLimit(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

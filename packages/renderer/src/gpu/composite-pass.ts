import { sanitizeBasePlane } from "../base-plane";
import { sanitizePointLight } from "../point-light";
import type { PointLightOptions } from "../point-light";
import type { BasePlaneOptions } from "../base-plane";
import type { EncodedScene } from "./encode";
import { compositeShadowAlphaByte } from "./composite";
import type { EffectiveCompositeOptions } from "./composite";
import {
  COMPOSITE_BINDING,
  COMPOSITE_PARAMS_BYTE_LENGTH,
  compositeBindings,
  compositeStorageBufferCount,
  compositeVariantKey,
  compositeWgsl,
} from "./composite-pass-wgsl";
import type { CompositeBindingName, CompositePhase, CompositeVariant } from "./composite-pass-wgsl";
import { endStage, stageEncoder } from "./frame-recorder";
import type { GpuFrameRecorder } from "./frame-recorder";
import { hasGrain, packGrainInputs, SHADING_RECORD_STRIDE } from "./grain-inputs";
import type { GpuBindGroupLayoutLike, GpuBindGroupLike, GpuShaderModuleLike } from "./height-pass";
import { GPU_USAGE_COPY_DST, GPU_USAGE_STORAGE, HEADER_SIZE, MATERIAL_STRIDE, sceneSectionLayout } from "./layout";
import {
  FRAGMENT_STAGE_VISIBILITY,
  GPU_TEXTURE_USAGE_COPY_SRC,
  GPU_USAGE_RENDER_ATTACHMENT,
  PRESENTATION_ALPHA_MODE,
  PRESENTATION_COLOR_SPACE,
} from "./presentation-pass";
import type {
  Canvas8BitFormat,
  GpuCanvasContextLike,
  GpuPresentationDeviceLike,
  GpuRenderPipelineLike,
  GpuTextureLike,
  GpuTextureViewLike,
  PresentationPassSnapshot,
  PresentationPassStats,
} from "./presentation-pass";
import type { GpuTimestampWritesLike } from "./timestamp-profiler";
import type { GpuBufferLike } from "./uploader";
import { validatedHeaderFor } from "./validate";
import { effectiveBloomStride } from "./quality";
import type { ValidatedSceneToken } from "./validate";

/**
 * Phase 2-2 composite stage: lighting -> ambient-occlusion apply ->
 * emissive apply -> bloom vertical -> floor shadow -> presentation in ONE
 * fullscreen fragment pass that writes the swapchain directly
 * (`composite-pass-wgsl.ts`). With anti-aliasing on, the stage is two render
 * passes: lighting + AO into an `r32uint` texture, then AA (which needs the
 * neighborhood) + the rest into the swapchain. No full-resolution color
 * storage buffer is written in either case.
 *
 * The geometry-only inputs (AO factor, emissive light term, bloom
 * horizontal pass) are computed and RETAINED by `FinishPass` /
 * `EmissiveEffectsPass`; this pass only reads them.
 *
 * The pass always draws the WHOLE frame: the swapchain texture is a fresh
 * texture every frame (nothing to preserve outside a band), and the result
 * is a pure function of the GPU-resident fields, so a #32 partial frame —
 * which updates the fields only inside its band — composites to exactly the
 * same pixels as a forced full frame.
 */

/** Structural texture surface used for the AA intermediate (r32uint). */
export interface GpuOwnedTextureLike extends GpuTextureLike {
  destroy(): void;
}

export interface GpuCompositeDeviceLike extends GpuPresentationDeviceLike {
  /** required only when anti-aliasing is on (the r32uint intermediate) */
  createTexture?(desc: {
    readonly size: readonly [number, number];
    readonly format: string;
    readonly usage: number;
    readonly label?: string;
  }): GpuOwnedTextureLike;
}

/** GPUTextureUsage.TEXTURE_BINDING (spec bit value). */
const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x4;
/** GPUBufferUsage.UNIFORM (spec bit value). */
const GPU_USAGE_UNIFORM = 0x40;
const DEFAULT_MAX_STORAGE_BYTES = 256 * 1024 * 1024;
const MIN_ALLOCATION_BYTES = 16;
/** The AA intermediate holds the packed RGBA8 lit color as one u32. */
export const COMPOSITE_LIT_TEXTURE_FORMAT = "r32uint";

/** One field buffer read by the composite pass. */
export interface CompositeFieldBuffer {
  readonly buffer: GpuBufferLike;
  /** logical bytes of the field (validated against the extent) */
  readonly byteLength: number;
}

export interface CompositeEmissiveInput {
  /** retained emitter light term (three f32 per texel) */
  readonly lightTerm: CompositeFieldBuffer;
  /** retained bloom horizontal pass (vec4<f32> per texel), or null without bloom */
  readonly bloomHorizontal: CompositeFieldBuffer | null;
  /** encoded scene exposure (clamped to 65504 like the emissive pass) */
  readonly exposure: number;
  readonly lightIntensity: number;
  readonly bloomIntensity: number;
  readonly bloomRadius: number;
}

export interface CompositePassInput {
  /** the exact encoded scene (header bytes + grain inputs) */
  readonly scene: EncodedScene;
  readonly validated?: ValidatedSceneToken;
  /** the uploaded material table (non-grain lighting / emissive base color) */
  readonly materials: GpuBufferLike;
  readonly materialId: CompositeFieldBuffer;
  readonly objectId: CompositeFieldBuffer;
  readonly normal: CompositeFieldBuffer;
  readonly visibility: CompositeFieldBuffer;
  /** sanitized ambient (lighting) */
  readonly ambient: number;
  readonly basePlane?: BasePlaneOptions;
  readonly pointLight?: PointLightOptions;
  /** sanitized composite options (shadow tint, floor, finish, emissive) */
  readonly composite: EffectiveCompositeOptions;
  /** retained occlusion factor (one f32 per texel), or null when AO is off */
  readonly aoFactor: CompositeFieldBuffer | null;
  /** emissive inputs, or null when the effects are inactive */
  readonly emissive: CompositeEmissiveInput | null;
  readonly context: GpuCanvasContextLike;
  readonly canvasFormat: Canvas8BitFormat;
  /** test-only: COPY_SRC on the canvas texture */
  readonly debug?: boolean;
  /**
   * Timestamp writes of the stage: the beginning index lands on the first
   * render pass, the end index on the last one.
   */
  readonly timestampWrites?: GpuTimestampWritesLike;
  readonly recorder?: GpuFrameRecorder;
  /**
   * Phase 3-2 interactive tier: the maximum tap stride of the bloom vertical
   * gather (absent / 1 = full quality). The stride used is
   * `effectiveBloomStride(bloomStride, bloomRadius * dpr)`.
   */
  readonly bloomStride?: number;
}

export interface CompositePassStats extends PresentationPassStats {
  /** render passes encoded (1, or 2 with anti-aliasing) */
  readonly renderPasses: number;
  /** bytes written with queue.writeBuffer (params, header, grain table) */
  readonly bytesUploaded: number;
}

export interface CompositePassSnapshot extends PresentationPassSnapshot {
  /** the effective ambient the composite lighting used */
  readonly ambient: number;
  /** render passes of the last frame (1, or 2 with anti-aliasing) */
  readonly renderPasses: number;
  /** shader variant keys of the last frame, in pass order */
  readonly variants: readonly string[];
}

interface CachedVariant {
  readonly layout: GpuBindGroupLayoutLike;
  readonly pipelines: Map<string, GpuRenderPipelineLike>;
  readonly module: GpuShaderModuleLike;
  readonly bindings: readonly CompositeBindingName[];
}

interface PlannedPass {
  readonly variant: CompositeVariant;
  readonly pipeline: GpuRenderPipelineLike;
  readonly group: GpuBindGroupLike;
  readonly target: "swapchain" | "lit";
}

type Resource = GpuBufferLike | GpuTextureViewLike;

export class CompositePass {
  private params: GpuBufferLike | null = null;
  private header: GpuBufferLike | null = null;
  private grainTable: GpuBufferLike | null = null;
  private litTexture: GpuOwnedTextureLike | null = null;
  private litView: GpuTextureViewLike | null = null;
  private anchor: { layout: GpuBindGroupLayoutLike; scratch: GpuBufferLike; pipeline: unknown; visibility: GpuBufferLike | null; group: GpuBindGroupLike | null } | null = null;
  private readonly paramBytes = new Uint8Array(COMPOSITE_PARAMS_BYTE_LENGTH);
  private readonly variants = new Map<string, CachedVariant>();
  /** bind group cache per variant key: resource identities + group */
  private readonly groups = new Map<string, { resources: readonly (Resource | number)[]; group: GpuBindGroupLike }>();
  private allocationBytes = 0;
  private allocationCount = 0;
  private newAllocations = 0;
  private workSubmitted = 0;
  private configurationGeneration = 0;
  private configKey: string | null = null;
  private lastContext: GpuCanvasContextLike | null = null;
  private hostEncodeMs = 0;
  private lost = false;
  private disposed = false;
  private last: {
    width: number;
    height: number;
    dpr: number;
    canvasFormat: Canvas8BitFormat;
    debug: boolean;
    composite: EffectiveCompositeOptions;
    ambient: number;
    passes: readonly PlannedPass[];
  } | null = null;

  constructor(private readonly device: GpuCompositeDeviceLike) {
    this.device.lost
      .then(() => {
        this.lost = true;
      })
      .catch(() => {
        this.lost = true;
      });
  }

  /** Composite and present one frame (see class docs). */
  compose(input: CompositePassInput): CompositePassStats {
    this.assertUsable();
    const header = validatedHeaderFor(input.scene.bytes, input.validated);
    const width = header.renderWidth;
    const height = header.renderHeight;
    const texels = width * height;
    const canvasFormat = assertCanvasFormat(input.canvasFormat);
    const { width: cw, height: ch } = input.context.canvas;
    if (cw !== width || ch !== height) {
      throw new Error(
        `canvas backing store ${cw}x${ch} != render extent ${width}x${height}: resize the canvas ` +
          `backing store to the encoded render extent before presenting`,
      );
    }
    const composite = input.composite;
    const finish = composite.finish;
    const antialias = finish?.antialias === true;
    const ao = input.aoFactor !== null;
    const emissive = input.emissive !== null;
    const bloom = emissive && input.emissive!.bloomHorizontal !== null;
    const layout = sceneSectionLayout(header);
    const grain = hasGrain(input.scene.bytes, header, layout);
    const materialsBytes = grain
      ? Math.max(header.surfaceCount * SHADING_RECORD_STRIDE, SHADING_RECORD_STRIDE)
      : Math.max(header.materialCount * MATERIAL_STRIDE, MATERIAL_STRIDE);

    // -- validation (before any device call) --------------------------------
    const field = (name: string, binding: CompositeFieldBuffer | null, bytes: number) => {
      if (binding === null) return;
      if (binding.byteLength !== bytes || binding.buffer.size < bytes) {
        throw new Error(`composite ${name} field ${binding.byteLength} bytes (buffer ${binding.buffer.size}) != ${bytes} (${width}x${height})`);
      }
    };
    field("materialId", input.materialId, texels * 4);
    field("objectId", input.objectId, texels * 4);
    field("normal", input.normal, texels * 12);
    field("visibility", input.visibility, texels * 4);
    field("aoFactor", input.aoFactor, texels * 4);
    if (input.emissive !== null) {
      field("lightTerm", input.emissive.lightTerm, texels * 12);
      field("bloomHorizontal", input.emissive.bloomHorizontal, texels * 16);
    }
    if (!grain && input.materials.size < materialsBytes) {
      throw new Error(`composite materials buffer ${input.materials.size} < ${materialsBytes}`);
    }
    const limits = this.device.limits;
    const maxStorage = positive(limits.maxStorageBufferBindingSize, DEFAULT_MAX_STORAGE_BYTES);
    for (const bytes of [texels * 12, bloom ? texels * 16 : 0, materialsBytes]) {
      if (!Number.isSafeInteger(bytes) || bytes > maxStorage) {
        throw new Error(`composite binding range of ${bytes} bytes exceeds maxStorageBufferBindingSize ${maxStorage}`);
      }
    }
    const phases: CompositePhase[] = antialias ? ["lit", "finish"] : ["full"];
    // Phase 3-2 interactive tier: a strided bloom gather is its own module
    // (stride 1 keeps the full-quality variant and key).
    const bloomStride = bloom
      ? effectiveBloomStride(input.bloomStride ?? 1, input.emissive!.bloomRadius * header.dpr)
      : 1;
    const plan: CompositeVariant[] = phases.map((phase) =>
      bloomStride > 1 ? { phase, grain, ao, emissive, bloom, bloomStride } : { phase, grain, ao, emissive, bloom });
    const maxStorageBuffers = positive((limits as { maxStorageBuffersPerShaderStage?: number }).maxStorageBuffersPerShaderStage, 8);
    for (const variant of plan) {
      const count = compositeStorageBufferCount(variant);
      if (count > maxStorageBuffers) {
        throw new Error(`composite variant ${compositeVariantKey(variant)} binds ${count} storage buffers > maxStorageBuffersPerShaderStage ${maxStorageBuffers}`);
      }
    }
    if (antialias && typeof this.device.createTexture !== "function") {
      throw new Error("anti-aliasing needs device.createTexture (the r32uint lit intermediate)");
    }

    // -- uniforms, grain table, AA intermediate -----------------------------
    this.params = this.ensureBuffer(this.params, COMPOSITE_PARAMS_BYTE_LENGTH, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, "ukibori-composite-params");
    this.header = this.ensureBuffer(this.header, HEADER_SIZE, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, "ukibori-composite-header");
    this.packParams(input, header.dpr);
    this.device.queue.writeBuffer(this.params, 0, this.paramBytes);
    this.device.queue.writeBuffer(this.header, 0, input.scene.bytes.subarray(0, HEADER_SIZE));
    let bytesUploaded = COMPOSITE_PARAMS_BYTE_LENGTH + HEADER_SIZE;
    let materials = input.materials;
    if (grain) {
      this.grainTable = this.ensureBuffer(this.grainTable, materialsBytes, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST, "ukibori-composite-shading");
      const table = packGrainInputs(input.scene.bytes, header, layout);
      this.device.queue.writeBuffer(this.grainTable, 0, table);
      bytesUploaded += table.byteLength;
      materials = this.grainTable;
    }
    if (antialias) this.ensureLitTexture(width, height);

    // -- pipelines and bind groups -------------------------------------------
    const resources: Record<CompositeBindingName, Resource | null> = {
      params: this.params,
      header: this.header,
      materials,
      materialId: grain ? input.objectId.buffer : input.materialId.buffer,
      objectId: input.objectId.buffer,
      normal: input.normal.buffer,
      visibility: input.visibility.buffer,
      aoFactor: input.aoFactor?.buffer ?? null,
      lightTerm: input.emissive?.lightTerm.buffer ?? null,
      bloomH: input.emissive?.bloomHorizontal?.buffer ?? null,
      litTexture: this.litView,
    };
    const sizes: Record<CompositeBindingName, number> = {
      params: COMPOSITE_PARAMS_BYTE_LENGTH,
      header: HEADER_SIZE,
      materials: materialsBytes,
      materialId: texels * 4,
      objectId: texels * 4,
      normal: texels * 12,
      visibility: texels * 4,
      aoFactor: texels * 4,
      lightTerm: texels * 12,
      bloomH: texels * 16,
      litTexture: 0,
    };
    const passes: PlannedPass[] = plan.map((variant) => {
      const cached = this.ensureVariant(variant);
      const target = variant.phase === "lit" ? COMPOSITE_LIT_TEXTURE_FORMAT : canvasFormat;
      const pipeline = this.ensurePipeline(cached, target);
      const group = this.bindGroup(variant, cached, resources, sizes);
      return { variant, pipeline, group, target: variant.phase === "lit" ? "lit" : "swapchain" };
    });

    const configured = this.configure(input.context, canvasFormat, input.debug === true);
    const encodeStart = performance.now();
    this.encode(passes, input.context, input.timestampWrites, input.recorder, input.visibility.buffer);
    this.hostEncodeMs = performance.now() - encodeStart;
    this.workSubmitted += 1;
    this.last = {
      width,
      height,
      dpr: header.dpr,
      canvasFormat,
      debug: input.debug === true,
      composite,
      ambient: input.ambient,
      passes,
    };
    const stats: CompositePassStats = {
      hostEncodeMs: this.hostEncodeMs,
      configured,
      workSubmitted: this.workSubmitted,
      newAllocations: this.newAllocations,
      allocationCount: this.allocationCount,
      totalAllocationBytes: this.allocationBytes,
      renderPasses: passes.length,
      bytesUploaded,
    };
    this.newAllocations = 0;
    return stats;
  }

  /**
   * Re-present the last composited frame (same uniforms, same retained
   * fields) into a fresh swapchain texture — the `GpuScenePipeline.present()`
   * seam. Submits its own encoder.
   */
  represent(context: GpuCanvasContextLike): CompositePassStats {
    this.assertUsable();
    const last = this.last;
    if (last === null) {
      throw new Error("no composite: compose() has not completed or dispose() was called");
    }
    const { width, height } = context.canvas;
    if (width !== last.width || height !== last.height) {
      throw new Error(`canvas backing store ${width}x${height} != render extent ${last.width}x${last.height}`);
    }
    const configured = this.configure(context, last.canvasFormat, last.debug);
    const encodeStart = performance.now();
    this.encode(last.passes, context, undefined, undefined);
    this.hostEncodeMs = performance.now() - encodeStart;
    this.workSubmitted += 1;
    return {
      hostEncodeMs: this.hostEncodeMs,
      configured,
      workSubmitted: this.workSubmitted,
      newAllocations: 0,
      allocationCount: this.allocationCount,
      totalAllocationBytes: this.allocationBytes,
      renderPasses: last.passes.length,
      bytesUploaded: 0,
    };
  }

  getSnapshot(): CompositePassSnapshot {
    if (this.disposed) throw new Error("composite pass is disposed");
    if (this.lost) throw new Error("device is lost: no usable composite snapshot");
    const last = this.last;
    if (last === null) throw new Error("no composite: compose() has not completed or dispose() was called");
    return {
      width: last.width,
      height: last.height,
      dpr: last.dpr,
      canvasFormat: last.canvasFormat,
      alphaMode: PRESENTATION_ALPHA_MODE,
      colorSpace: PRESENTATION_COLOR_SPACE,
      debug: last.debug,
      composite: last.composite,
      workSubmitted: this.workSubmitted,
      configurationGeneration: this.configurationGeneration,
      hostEncodeMs: this.hostEncodeMs,
      ambient: last.ambient,
      renderPasses: last.passes.length,
      variants: last.passes.map((pass) => compositeVariantKey(pass.variant)),
    };
  }

  /** Unconfigure the context and destroy owned allocations. Idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (!this.lost) {
      try {
        this.lastContext?.unconfigure();
      } catch {
        // disposal must never mask the primary outcome
      }
    }
    this.lastContext = null;
    this.params?.destroy();
    this.header?.destroy();
    this.grainTable?.destroy();
    this.litTexture?.destroy();
    this.params = this.header = this.grainTable = null;
    this.litTexture = null;
    this.litView = null;
    this.groups.clear();
    this.variants.clear();
    this.anchor?.scratch.destroy();
    this.anchor = null;
    this.last = null;
  }

  // -- encoding ----------------------------------------------------------------

  private encode(
    passes: readonly PlannedPass[],
    context: GpuCanvasContextLike,
    timestampWrites: GpuTimestampWritesLike | undefined,
    recorder: GpuFrameRecorder | undefined,
    anchor?: GpuBufferLike,
  ): void {
    const encoder = stageEncoder(this.device, recorder, "ukibori-composite-pass");
    const anchorBegin = timestampWrites?.beginningOfPassWriteIndex !== undefined && anchor !== undefined;
    if (anchorBegin) this.encodeTimestampAnchor(encoder, timestampWrites!, anchor!);
    passes.forEach((planned, index) => {
      const first = index === 0 && !anchorBegin;
      const lastPass = index === passes.length - 1;
      const writes = timestampWrites === undefined
        ? undefined
        : {
            querySet: timestampWrites.querySet,
            ...(first && timestampWrites.beginningOfPassWriteIndex !== undefined
              ? { beginningOfPassWriteIndex: timestampWrites.beginningOfPassWriteIndex }
              : {}),
            ...(lastPass && timestampWrites.endOfPassWriteIndex !== undefined
              ? { endOfPassWriteIndex: timestampWrites.endOfPassWriteIndex }
              : {}),
          };
      const timed = writes !== undefined && (writes.beginningOfPassWriteIndex !== undefined || writes.endOfPassWriteIndex !== undefined);
      const view = planned.target === "lit" ? this.litView! : context.getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({
        label: `ukibori-composite-${planned.variant.phase}`,
        ...(timed ? { timestampWrites: writes } : {}),
        colorAttachments: [
          {
            view,
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(planned.pipeline);
      pass.setBindGroup(0, planned.group);
      pass.draw(3);
      pass.end();
    });
    endStage(this.device, recorder, encoder, false);
  }

  /**
   * Encode the stage's BEGINNING timestamp on a tiny compute pass that READS
   * the visibility field. The timestamp must not go on the first render
   * pass: the fullscreen triangle's vertex stage depends on no buffer, and a
   * pass without a resource dependency on the preceding shadow /
   * reconstruction work may start (and write its beginning timestamp) while
   * that work is still running on a tile-based GPU (Apple). Measured in the
   * phase 2-2 bench: without the dependency the stage reported the whole
   * shadow + reconstruction time again (~4 ms of overlap). The pipeline
   * calls this before the retained geometry-only kernels of the stage (they
   * read only height/normal fields and could overlap the shadow work too).
   */
  encodeTimestampAnchor(encoderOrRecorder: unknown, timestampWrites: GpuTimestampWritesLike, visibility: GpuBufferLike): void {
    if (timestampWrites.beginningOfPassWriteIndex === undefined) return;
    const recorder = encoderOrRecorder as { encoder?: () => unknown };
    const encoder = (typeof recorder.encoder === "function" ? recorder.encoder() : encoderOrRecorder) as {
      beginComputePass(desc?: unknown): { setPipeline(p: unknown): void; setBindGroup(i: number, g: unknown): void; dispatchWorkgroups(x: number): void; end(): void };
    };
    const compute = encoder.beginComputePass({
      label: "ukibori-composite-timestamp",
      timestampWrites: { querySet: timestampWrites.querySet, beginningOfPassWriteIndex: timestampWrites.beginningOfPassWriteIndex },
    });
    const { pipeline, group } = this.ensureAnchor(visibility);
    compute.setPipeline(pipeline);
    compute.setBindGroup(0, group);
    compute.dispatchWorkgroups(1);
    compute.end();
  }

  /**
   * The timestamp anchor (see `encodeTimestampAnchor`): one invocation reads the first
   * visibility texel into a 16-byte scratch buffer, which orders the pass
   * after the work that writes the visibility field.
   */
  private ensureAnchor(visibility: GpuBufferLike): { pipeline: unknown; group: unknown } {
    const device = this.device as unknown as {
      createPipelineLayout(desc: { bindGroupLayouts: readonly unknown[]; label?: string }): unknown;
      createComputePipeline(desc: { layout: unknown; compute: { module: unknown; entryPoint: string }; label?: string }): unknown;
    };
    if (this.anchor === null) {
      const layout = this.device.createBindGroupLayout({
        label: "ukibori-composite-timestamp",
        entries: [
          { binding: 0, visibility: 0x4, buffer: { type: "read-only-storage", minBindingSize: 4 } },
          { binding: 1, visibility: 0x4, buffer: { type: "storage", minBindingSize: 4 } },
        ],
      });
      const scratch = this.ensureBuffer(null, MIN_ALLOCATION_BYTES, GPU_USAGE_STORAGE, "ukibori-composite-timestamp");
      const pipeline = device.createComputePipeline({
        label: "ukibori-composite-timestamp",
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout], label: "ukibori-composite-timestamp" }),
        compute: {
          module: this.device.createShaderModule({
            code: "@group(0) @binding(0) var<storage, read> v: array<f32>;\n" +
              "@group(0) @binding(1) var<storage, read_write> o: array<f32>;\n" +
              "@compute @workgroup_size(1) fn main() { o[0] = v[0]; }",
            label: "ukibori-composite-timestamp",
          }),
          entryPoint: "main",
        },
      });
      this.anchor = { layout, scratch, pipeline, visibility: null, group: null };
    }
    const anchor = this.anchor;
    if (anchor.visibility !== visibility || anchor.group === null) {
      anchor.group = this.device.createBindGroup({
        label: "ukibori-composite-timestamp",
        layout: anchor.layout,
        entries: [
          { binding: 0, resource: { buffer: visibility, size: 4 } },
          { binding: 1, resource: { buffer: anchor.scratch, size: 4 } },
        ],
      });
      anchor.visibility = visibility;
    }
    return { pipeline: anchor.pipeline, group: anchor.group };
  }

  private configure(context: GpuCanvasContextLike, format: Canvas8BitFormat, debug: boolean): boolean {
    const configKey = `${format}|${debug ? "copy-src" : "none"}`;
    if (this.lastContext === context && this.configKey === configKey) return false;
    if (this.lastContext !== null && this.lastContext !== context && !this.lost) {
      try {
        this.lastContext.unconfigure();
      } catch {
        // a stale context must never block configuration of the new one
      }
    }
    context.configure({
      device: this.device,
      format,
      usage: GPU_USAGE_RENDER_ATTACHMENT | (debug ? GPU_TEXTURE_USAGE_COPY_SRC : 0),
      alphaMode: PRESENTATION_ALPHA_MODE,
      colorSpace: PRESENTATION_COLOR_SPACE,
    });
    this.lastContext = context;
    this.configKey = configKey;
    this.configurationGeneration += 1;
    return true;
  }

  // -- packing -----------------------------------------------------------------

  private packParams(input: CompositePassInput, dpr: number): void {
    this.paramBytes.fill(0);
    const view = new DataView(this.paramBytes.buffer);
    const composite = input.composite;
    view.setFloat32(0, input.ambient, true);
    view.setUint32(4, composite.basePlane ? 1 : 0, true);
    view.setFloat32(8, dpr, true);
    // The lighting floor (lighting-pass.ts packUniform) and the emissive /
    // presentation floor flags are the same sanitized base plane.
    const plane = sanitizeBasePlane(input.basePlane);
    view.setFloat32(16, plane?.baseColor.r ?? 0, true);
    view.setFloat32(20, plane?.baseColor.g ?? 0, true);
    view.setFloat32(24, plane?.baseColor.b ?? 0, true);
    view.setFloat32(28, plane ? 1 : 0, true);
    const point = sanitizePointLight(input.pointLight);
    view.setFloat32(32, point?.x ?? 0, true);
    view.setFloat32(36, point?.y ?? 0, true);
    view.setFloat32(40, point?.z ?? 0, true);
    view.setFloat32(44, point ? 1 : 0, true);
    // presentation-pass.ts packUniform (NaN channel bytes coerce to 0)
    view.setUint32(48, composite.shadowColor[0] | 0, true);
    view.setUint32(52, composite.shadowColor[1] | 0, true);
    view.setUint32(56, composite.shadowColor[2] | 0, true);
    view.setUint32(60, compositeShadowAlphaByte(composite.shadowAlpha), true);
    // emissive-effects-pass.ts params (same f32 roundings)
    const emissive = input.emissive;
    if (emissive !== null) {
      view.setFloat32(64, Math.min(65504, emissive.exposure), true);
      view.setFloat32(68, emissive.lightIntensity, true);
      view.setFloat32(72, emissive.bloomIntensity, true);
      view.setFloat32(76, emissive.bloomRadius, true);
      view.setFloat32(80, composite.shadowColor[0] / 255, true);
      view.setFloat32(84, composite.shadowColor[1] / 255, true);
      view.setFloat32(88, composite.shadowColor[2] / 255, true);
      view.setFloat32(92, Math.round(composite.shadowAlpha * 255) / 255, true);
    }
  }

  // -- resources -----------------------------------------------------------------

  private ensureBuffer(current: GpuBufferLike | null, byteLength: number, usage: number, label: string): GpuBufferLike {
    const required = Math.max(byteLength, MIN_ALLOCATION_BYTES);
    if (current !== null && current.size >= required) return current;
    if (current !== null) {
      this.allocationBytes -= current.size;
      this.allocationCount -= 1;
      current.destroy();
    }
    const created = this.device.createBuffer({ size: required, usage, label });
    this.allocationBytes += created.size;
    this.allocationCount += 1;
    this.newAllocations += 1;
    return created;
  }

  private ensureLitTexture(width: number, height: number): void {
    const current = this.litTexture;
    if (current !== null && current.width === width && current.height === height) return;
    if (current !== null) {
      this.allocationBytes -= current.width * current.height * 4;
      this.allocationCount -= 1;
      current.destroy();
    }
    const texture = this.device.createTexture!({
      size: [width, height],
      format: COMPOSITE_LIT_TEXTURE_FORMAT,
      usage: GPU_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_TEXTURE_BINDING,
      label: "ukibori-composite-lit",
    });
    this.litTexture = texture;
    this.litView = texture.createView();
    this.allocationBytes += width * height * 4;
    this.allocationCount += 1;
    this.newAllocations += 1;
  }

  private ensureVariant(variant: CompositeVariant): CachedVariant {
    const key = compositeVariantKey(variant);
    const cached = this.variants.get(key);
    if (cached !== undefined) return cached;
    const bindings = compositeBindings(variant);
    const layout = this.device.createBindGroupLayout({
      label: `ukibori-composite-${key}`,
      entries: bindings.map((name) => {
        const binding = COMPOSITE_BINDING[name];
        if (name === "litTexture") {
          return { binding, visibility: FRAGMENT_STAGE_VISIBILITY, texture: { sampleType: "uint", viewDimension: "2d" } };
        }
        const uniform = name === "params" || name === "header";
        return {
          binding,
          visibility: FRAGMENT_STAGE_VISIBILITY,
          buffer: {
            type: uniform ? "uniform" : "read-only-storage",
            hasDynamicOffset: false,
            minBindingSize:
              name === "params" ? COMPOSITE_PARAMS_BYTE_LENGTH
              : name === "header" ? HEADER_SIZE
              : name === "materials" ? (variant.grain ? SHADING_RECORD_STRIDE : MATERIAL_STRIDE)
              : name === "bloomH" ? 16
              : 4,
          },
        };
      }) as never,
    });
    const module = this.device.createShaderModule({ code: compositeWgsl(variant), label: `ukibori-composite-${key}` });
    const entry: CachedVariant = { layout, pipelines: new Map(), module, bindings };
    this.variants.set(key, entry);
    return entry;
  }

  private ensurePipeline(cached: CachedVariant, format: string): GpuRenderPipelineLike {
    const existing = cached.pipelines.get(format);
    if (existing !== undefined) return existing;
    const pipelineLayout = this.device.createPipelineLayout({
      label: "ukibori-composite-pass",
      bindGroupLayouts: [cached.layout],
    });
    const pipeline = this.device.createRenderPipeline({
      label: "ukibori-composite-pass",
      layout: pipelineLayout,
      vertex: { module: cached.module, entryPoint: "vs_main" },
      fragment: {
        module: cached.module,
        entryPoint: "fs_main",
        targets: [{ format, label: "ukibori-composite-pass" }],
      },
      primitive: { topology: "triangle-list" },
    });
    cached.pipelines.set(format, pipeline);
    return pipeline;
  }

  private bindGroup(
    variant: CompositeVariant,
    cached: CachedVariant,
    resources: Record<CompositeBindingName, Resource | null>,
    sizes: Record<CompositeBindingName, number>,
  ): GpuBindGroupLike {
    const key = compositeVariantKey(variant);
    const identity: (Resource | number)[] = [];
    const entries = cached.bindings.map((name) => {
      const resource = resources[name];
      if (resource === null) throw new Error(`composite variant ${key} is missing its ${name} input`);
      identity.push(resource, sizes[name]);
      const binding = COMPOSITE_BINDING[name];
      return name === "litTexture"
        ? { binding, resource }
        : { binding, resource: { buffer: resource as GpuBufferLike, size: sizes[name] } };
    });
    const retained = this.groups.get(key);
    if (retained !== undefined && retained.resources.length === identity.length && retained.resources.every((r, i) => r === identity[i])) {
      return retained.group;
    }
    const group = this.device.createBindGroup({
      label: `ukibori-composite-${key}`,
      layout: cached.layout,
      entries: entries as never,
    });
    this.groups.set(key, { resources: identity, group });
    return group;
  }

  private assertUsable(): void {
    if (this.disposed) throw new Error("composite pass is disposed: construct a fresh pass to present again");
    if (this.lost) throw new Error("device is lost: composition is rejected without touching a stale context");
  }
}

function assertCanvasFormat(format: string): Canvas8BitFormat {
  if (format !== "rgba8unorm" && format !== "bgra8unorm") {
    throw new Error(
      `canvas format ${format} is not an 8-bit RGBA/BGRA format (rgba8unorm or bgra8unorm): resolve ` +
        `the browser-preferred format once via navigator.gpu.getPreferredCanvasFormat()`,
    );
  }
  return format;
}

function positive(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

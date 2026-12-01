import type { EffectiveFinish } from "../finish";
import { FINISH_AA_WGSL, FINISH_AO_APPLY_WGSL, FINISH_AO_WGSL, FINISH_PARAMS_BYTE_LENGTH, FINISH_WORKGROUP_SIZE } from "./finish-wgsl";
import type { GpuTimestampWritesLike } from "./timestamp-profiler";
import type { GpuBindGroupLayoutLike, GpuComputeDeviceLike, GpuComputePipelineLike } from "./height-pass";
import type { GpuBufferLike } from "./uploader";
import { BindGroupCache, endStage, stageEncoder } from "./frame-recorder";
import type { GpuFrameRecorder } from "./frame-recorder";

const STORAGE_COPY = 0x80 | 0x04 | 0x08; // STORAGE | COPY_SRC | COPY_DST
const UNIFORM_COPY_DST = 0x40 | 0x08;
const COMPUTE = 4;

interface Stage { layout: GpuBindGroupLayoutLike; pipeline: GpuComputePipelineLike; groups: BindGroupCache }

/**
 * Ambient occlusion and edge anti-aliasing over the lit color buffer (CPU
 * twin: ../finish.ts). Nothing is read back.
 *
 * Occlusion depends on the height field alone, so its factor field is
 * computed once and retained: it is recomputed only when the caller reports
 * that the height field changed, or when the extent, density or occlusion
 * settings differ. Otherwise a frame pays one multiply per texel.
 */
export class FinishPass {
  private params: GpuBufferLike | null = null;
  private factor: GpuBufferLike | null = null;
  private factorKey: string | null = null;
  private factorHeight: GpuBufferLike | null = null;
  private occluded: GpuBufferLike | null = null;
  private smoothed: GpuBufferLike | null = null;
  private ao: Stage | null = null;
  private apply: Stage | null = null;
  private aa: Stage | null = null;
  /** reused uniform staging bytes (no per-frame ArrayBuffer) */
  private readonly paramBytes = new Uint8Array(FINISH_PARAMS_BYTE_LENGTH);

  constructor(private readonly device: GpuComputeDeviceLike) {}

  /**
   * Returns the buffer holding the finished color (RGBA8 packed as u32).
   * `heightChanged` must be true whenever the height buffer's contents may
   * differ from the previous call. `timestampWrites` is attached to the first
   * compute pass so a caller can time the whole finishing sequence.
   * `recorder` encodes into the frame's shared encoder instead of submitting
   * one encoder per stage.
   */
  dispatch(color: GpuBufferLike, height: GpuBufferLike, width: number, rows: number, dpr: number, finish: EffectiveFinish, heightChanged: boolean, timestampWrites?: GpuTimestampWritesLike, recorder?: GpuFrameRecorder, factorOnly = false): {
    buffer: GpuBufferLike;
    byteLength: number;
    newAllocations: number;
    dispatches: number;
    /** queue submissions performed (0 with a recorder) */
    submissions: number;
    occlusionRecomputed: boolean;
  } {
    const bytes = width * rows * 4, limits = this.device.limits;
    if (!Number.isInteger(width) || !Number.isInteger(rows) || width <= 0 || rows <= 0 || !Number.isFinite(dpr) || dpr <= 0) throw new RangeError("invalid finish extent or dpr");
    if (!Number.isSafeInteger(bytes) || bytes > limits.maxStorageBufferBindingSize || bytes > (limits.maxBufferSize ?? Infinity)) throw new Error("finish output exceeds device limits");
    const groups = Math.max(Math.ceil(width / FINISH_WORKGROUP_SIZE), Math.ceil(rows / FINISH_WORKGROUP_SIZE));
    if (groups > (limits.maxComputeWorkgroupsPerDimension ?? 65535)) throw new Error("finish dispatch exceeds device limits");
    if (color.size < bytes || height.size < bytes) throw new RangeError("invalid finish input buffer");

    let newAllocations = 0, dispatches = 0, occlusionRecomputed = false;
    const ensure = (current: GpuBufferLike | null): GpuBufferLike => {
      if (current && current.size >= bytes) return current;
      current?.destroy();
      newAllocations++;
      return this.device.createBuffer({ size: bytes, usage: STORAGE_COPY });
    };
    if (!this.params) {
      this.params = this.device.createBuffer({ size: FINISH_PARAMS_BYTE_LENGTH, usage: UNIFORM_COPY_DST });
      newAllocations++;
    }
    this.paramBytes.fill(0);
    const view = new DataView(this.paramBytes.buffer);
    view.setUint32(0, width, true);
    view.setUint32(4, rows, true);
    view.setFloat32(16, Math.fround(finish.aoRadius * Math.fround(dpr)), true);
    view.setFloat32(20, finish.aoIntensity, true);
    view.setFloat32(24, dpr, true);
    this.device.queue.writeBuffer(this.params, 0, this.paramBytes);

    let submissions = 0;
    const run = (stage: Stage, buffers: readonly GpuBufferLike[]) => {
      const group = stage.groups.get(this.device, {
        layout: stage.layout,
        entries: [...buffers, this.params!].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = stageEncoder(this.device, recorder, "ukibori-finish-pass");
      const pass = encoder.beginComputePass(dispatches === 0 && timestampWrites ? { timestampWrites } : undefined);
      pass.setPipeline(stage.pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / FINISH_WORKGROUP_SIZE), Math.ceil(rows / FINISH_WORKGROUP_SIZE));
      pass.end();
      submissions += endStage(this.device, recorder, encoder, false);
      dispatches++;
    };

    let current = color;
    if (finish.aoIntensity > 0) {
      const key = `${width}x${rows}@${dpr}:${finish.aoRadius}:${finish.aoIntensity}`;
      const stale = heightChanged || this.factor === null || this.factor.size < bytes || this.factorKey !== key || this.factorHeight !== height;
      if (stale) {
        // never leave a factor marked current if this frame fails to submit
        this.factorKey = null;
        this.ao ??= this.createStage(FINISH_AO_WGSL, 1);
        this.factor = ensure(this.factor);
        run(this.ao, [height, this.factor]);
        this.factorKey = key;
        this.factorHeight = height;
        occlusionRecomputed = true;
      }
      if (!factorOnly) {
        this.apply ??= this.createStage(FINISH_AO_APPLY_WGSL, 2);
        this.occluded = ensure(this.occluded);
        run(this.apply, [current, this.factor!, this.occluded]);
        current = this.occluded;
      }
    }
    if (finish.antialias) {
      this.aa ??= this.createStage(FINISH_AA_WGSL, 1);
      this.smoothed = ensure(this.smoothed);
      run(this.aa, [current, this.smoothed]);
      current = this.smoothed;
    }
    return { buffer: current, byteLength: bytes, newAllocations, dispatches, submissions, occlusionRecomputed };
  }

  /**
   * Phase 2-2: compute (or keep) ONLY the retained occlusion factor field —
   * the composite pass applies it per pixel instead of the color-to-color
   * apply kernel. Returns the factor buffer (one f32 per texel, 1 = open),
   * or null when occlusion is off. Same retention rule as `dispatch`.
   * `timestampWrites` is attached to the factor pass when it runs.
   */
  occlusionFactor(height: GpuBufferLike, width: number, rows: number, dpr: number, finish: EffectiveFinish, heightChanged: boolean, timestampWrites?: GpuTimestampWritesLike, recorder?: GpuFrameRecorder): {
    buffer: GpuBufferLike | null;
    byteLength: number;
    newAllocations: number;
    dispatches: number;
    submissions: number;
    occlusionRecomputed: boolean;
  } {
    const bytes = width * rows * 4;
    if (finish.aoIntensity <= 0) {
      return { buffer: null, byteLength: bytes, newAllocations: 0, dispatches: 0, submissions: 0, occlusionRecomputed: false };
    }
    const result = this.dispatch(height, height, width, rows, dpr, { ...finish, antialias: false }, heightChanged, timestampWrites, recorder, true);
    return { buffer: this.factor, byteLength: bytes, newAllocations: result.newAllocations, dispatches: result.dispatches, submissions: result.submissions, occlusionRecomputed: result.occlusionRecomputed };
  }

  /** `inputs` read-only storage buffers, then one output, then the uniform. */
  private createStage(code: string, inputs: number): Stage {
    const layout = this.device.createBindGroupLayout({
      entries: [
        ...Array.from({ length: inputs + 1 }, (_, binding) => ({
          binding,
          visibility: COMPUTE,
          buffer: { type: binding === inputs ? "storage" as const : "read-only-storage" as const },
        })),
        { binding: inputs + 1, visibility: COMPUTE, buffer: { type: "uniform" as const } },
      ],
    });
    const pipeline = this.device.createComputePipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: this.device.createShaderModule({ code }), entryPoint: "main" },
    });
    return { layout, pipeline, groups: new BindGroupCache() };
  }

  /** Forget the retained occlusion factor (the next dispatch recomputes it). */
  discardRetained(): void {
    this.factorKey = null;
    this.factorHeight = null;
  }

  dispose(): void {
    this.params?.destroy();
    this.factor?.destroy();
    this.occluded?.destroy();
    this.smoothed?.destroy();
    this.params = this.factor = this.occluded = this.smoothed = null;
    this.factorKey = null;
    this.factorHeight = null;
    this.ao = this.apply = this.aa = null;
  }
}

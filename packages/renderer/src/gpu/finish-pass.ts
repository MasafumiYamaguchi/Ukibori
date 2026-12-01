import type { EffectiveFinish } from "../finish";
import { FINISH_AA_WGSL, FINISH_AO_WGSL, FINISH_PARAMS_BYTE_LENGTH, FINISH_WORKGROUP_SIZE } from "./finish-wgsl";
import type { GpuBindGroupLayoutLike, GpuComputeDeviceLike, GpuComputePipelineLike } from "./height-pass";
import type { GpuBufferLike } from "./uploader";

const STORAGE_COPY = 0x80 | 0x04 | 0x08; // STORAGE | COPY_SRC | COPY_DST
const UNIFORM_COPY_DST = 0x40 | 0x08;
const COMPUTE = 4;

interface Stage { layout: GpuBindGroupLayoutLike; pipeline: GpuComputePipelineLike }

/**
 * Ambient occlusion and edge anti-aliasing over the lit color buffer (CPU
 * twin: ../finish.ts). Each active stage is one compute dispatch into a
 * retained output buffer; nothing is read back.
 */
export class FinishPass {
  private params: GpuBufferLike | null = null;
  private occluded: GpuBufferLike | null = null;
  private smoothed: GpuBufferLike | null = null;
  private ao: Stage | null = null;
  private aa: Stage | null = null;

  constructor(private readonly device: GpuComputeDeviceLike) {}

  /** Returns the buffer holding the finished color (RGBA8 packed as u32). */
  dispatch(color: GpuBufferLike, height: GpuBufferLike, width: number, rows: number, dpr: number, finish: EffectiveFinish): {
    buffer: GpuBufferLike;
    byteLength: number;
    newAllocations: number;
    dispatches: number;
  } {
    const bytes = width * rows * 4, limits = this.device.limits;
    if (!Number.isInteger(width) || !Number.isInteger(rows) || width <= 0 || rows <= 0 || !Number.isFinite(dpr) || dpr <= 0) throw new RangeError("invalid finish extent or dpr");
    if (!Number.isSafeInteger(bytes) || bytes > limits.maxStorageBufferBindingSize || bytes > (limits.maxBufferSize ?? Infinity)) throw new Error("finish output exceeds device limits");
    const groups = Math.max(Math.ceil(width / FINISH_WORKGROUP_SIZE), Math.ceil(rows / FINISH_WORKGROUP_SIZE));
    if (groups > (limits.maxComputeWorkgroupsPerDimension ?? 65535)) throw new Error("finish dispatch exceeds device limits");
    if (color.size < bytes || height.size < bytes) throw new RangeError("invalid finish input buffer");

    let newAllocations = 0, dispatches = 0;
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
    const data = new ArrayBuffer(FINISH_PARAMS_BYTE_LENGTH), view = new DataView(data);
    view.setUint32(0, width, true);
    view.setUint32(4, rows, true);
    view.setFloat32(16, Math.fround(finish.aoRadius * Math.fround(dpr)), true);
    view.setFloat32(20, finish.aoIntensity, true);
    view.setFloat32(24, dpr, true);
    this.device.queue.writeBuffer(this.params, 0, new Uint8Array(data));

    const run = (stage: Stage, buffers: readonly GpuBufferLike[]) => {
      const group = this.device.createBindGroup({
        layout: stage.layout,
        entries: [...buffers, this.params!].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(stage.pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / FINISH_WORKGROUP_SIZE), Math.ceil(rows / FINISH_WORKGROUP_SIZE));
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      dispatches++;
    };

    let current = color;
    if (finish.aoIntensity > 0) {
      this.ao ??= this.createStage(FINISH_AO_WGSL, 2);
      this.occluded = ensure(this.occluded);
      run(this.ao, [current, height, this.occluded]);
      current = this.occluded;
    }
    if (finish.antialias) {
      this.aa ??= this.createStage(FINISH_AA_WGSL, 1);
      this.smoothed = ensure(this.smoothed);
      run(this.aa, [current, this.smoothed]);
      current = this.smoothed;
    }
    return { buffer: current, byteLength: bytes, newAllocations, dispatches };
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
    return { layout, pipeline };
  }

  dispose(): void {
    this.params?.destroy();
    this.occluded?.destroy();
    this.smoothed?.destroy();
    this.params = this.occluded = this.smoothed = null;
    this.ao = this.aa = null;
  }
}

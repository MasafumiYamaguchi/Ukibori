import { sanitizeBasePlane } from "../base-plane";
import type { BasePlaneOptions } from "../base-plane";
import { EmissiveBloomPass } from "./emissive-bloom-pass";
import type { GpuComputeDeviceLike, GpuComputePipelineLike, GpuBindGroupLayoutLike } from './height-pass';
import type { GpuBufferLike } from './uploader';
import type { GpuTimestampWritesLike } from './timestamp-profiler';
import type { EffectiveEmissiveEffects } from '../emissive-effects';
import { EMISSIVE_APPLY_WGSL, EMISSIVE_LIGHT_TERM_WGSL } from './emissive-effects-wgsl';
import { BindGroupCache, endStage, stageEncoder } from "./frame-recorder";
import type { GpuFrameRecorder } from "./frame-recorder";

/**
 * Retention / recording options of one `EmissiveEffectsPass.dispatch`.
 *
 * `lightTermKey` / `bloomKey` are caller-computed identities of everything
 * the retained kernels read besides their bound buffers (the pipeline builds
 * them from its height/normal/material generations plus the effect options
 * that feed each kernel). When a key is absent the kernel ALWAYS runs (a
 * standalone caller never gets a stale result); when present the retained
 * result is reused while the key, the bound input buffers and the output
 * allocation are all unchanged.
 */
export interface EmissiveEffectsRetention {
  /** identity of the light-term inputs (geometry, normals, emission, options) */
  readonly lightTermKey?: string;
  /** identity of the bloom horizontal-pass inputs (material ids, emission, exposure, options) */
  readonly bloomKey?: string;
  /** frame recorder: encode into the frame's shared encoder (no per-pass submit) */
  readonly recorder?: GpuFrameRecorder;
}

export interface EmissiveEffectsResult {
  buffer: GpuBufferLike;
  newAllocations: number;
  byteLength: number;
  /** compute dispatches encoded by this call */
  dispatches: number;
  /** queue submissions performed (0 with a recorder) */
  submissions: number;
  /** true when the emitter light term was recomputed (false = retained) */
  lightTermRecomputed: boolean;
  /** true when the bloom horizontal pass ran (false = retained or no bloom) */
  bloomHorizontalRecomputed: boolean;
}

/** Bytes of the retained light term per texel (three exact f32). */
const LIGHT_TERM_BYTES_PER_TEXEL = 12;
const PARAMS_BYTE_LENGTH = 80;

/**
 * Screen-space illumination followed by optional separable HDR bloom; no
 * readbacks. The emitter light term (the expensive (2q+1)^2-sample gather)
 * depends only on geometry, normals, emission and options, so it is
 * retained across light/exposure/color-only frames (see
 * `EmissiveEffectsRetention`); the cheap per-frame apply kernel always runs.
 */
export class EmissiveEffectsPass {
  private output: GpuBufferLike | null = null;
  private lightTerm: GpuBufferLike | null = null;
  private params: GpuBufferLike | null = null;
  private lightLayout: GpuBindGroupLayoutLike | null = null;
  private lightPipeline: GpuComputePipelineLike | null = null;
  private applyLayout: GpuBindGroupLayoutLike | null = null;
  private applyPipeline: GpuComputePipelineLike | null = null;
  private readonly lightGroup = new BindGroupCache();
  private readonly applyGroup = new BindGroupCache();
  private readonly paramBytes = new Uint8Array(PARAMS_BYTE_LENGTH);
  private readonly bloomParamBytes = new Uint8Array(PARAMS_BYTE_LENGTH);
  private lightTermSource: { key: string; inputs: readonly GpuBufferLike[]; target: GpuBufferLike } | null = null;
  private readonly bloom: EmissiveBloomPass;
  constructor(private readonly device: GpuComputeDeviceLike) { this.bloom = new EmissiveBloomPass(device); }
  dispatch(buffers: readonly GpuBufferLike[], width: number, height: number, materialCount: number, dpr: number, exposure: number, options: EffectiveEmissiveEffects, shadowColor: readonly number[], shadowAlpha: number, timestampWrites?: GpuTimestampWritesLike, basePlane?: BasePlaneOptions, retention?: EmissiveEffectsRetention): EmissiveEffectsResult {
    const bytes = width * height * 4, limits = this.device.limits;
    if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes > limits.maxStorageBufferBindingSize || bytes > (limits.maxBufferSize ?? Infinity))
      throw new Error('emissive output exceeds device limits');
    const lightBytes = width * height * LIGHT_TERM_BYTES_PER_TEXEL;
    if (!Number.isSafeInteger(lightBytes) || lightBytes > limits.maxStorageBufferBindingSize || lightBytes > (limits.maxBufferSize ?? Infinity))
      throw new Error('emissive light term exceeds device limits');
    if (Math.ceil(width / 8) > (limits.maxComputeWorkgroupsPerDimension ?? 65535) || Math.ceil(height / 8) > (limits.maxComputeWorkgroupsPerDimension ?? 65535) || (limits.maxStorageBuffersPerShaderStage ?? 8) < 8)
      throw new Error('emissive dispatch exceeds device limits');
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || !Number.isFinite(dpr) || dpr <= 0) throw new RangeError('invalid emissive extent or dpr');
    const required = [bytes, bytes, bytes, bytes, bytes * 3, Math.max(4, materialCount * 64), bytes];
    if (buffers.length !== 7 || buffers.some((buffer, i) => buffer.size < required[i])) throw new RangeError('invalid emissive input buffer');
    if (options.bloomIntensity > 0 && options.bloomRadius > 0 && (bytes * 4 > limits.maxStorageBufferBindingSize || bytes * 4 > (limits.maxBufferSize ?? Infinity))) throw new RangeError('bloom intermediate exceeds device limits');
    const recorder = retention?.recorder;
    let newAllocations = 0;
    if (!this.output || this.output.size < bytes) {
      this.output?.destroy();
      this.output = this.device.createBuffer({ size: bytes, usage: 140 });
      newAllocations++;
    }
    if (!this.lightTerm || this.lightTerm.size < lightBytes) {
      this.lightTerm?.destroy();
      this.lightTerm = this.device.createBuffer({ size: lightBytes, usage: 128 });
      this.lightTermSource = null;
      newAllocations++;
    }
    if (!this.params) {
      this.params = this.device.createBuffer({ size: PARAMS_BYTE_LENGTH, usage: 72 });
      newAllocations++;
    }
    if (!this.lightPipeline || !this.applyPipeline) this.createPipelines();
    this.packParams(width, height, materialCount, dpr, exposure, options, shadowColor, shadowAlpha, basePlane);
    this.bloomParamBytes.set(this.paramBytes);
    new DataView(this.paramBytes.buffer).setFloat32(32, 0, true); // Gaussian bloom runs after illumination.
    this.device.queue.writeBuffer(this.params, 0, this.paramBytes);

    // The light term reads owners, material ids, heights, normals and the
    // material table (inputs 1..5).
    const lightInputs = buffers.slice(1, 6);
    const retained = this.lightTermSource;
    const lightKey = retention?.lightTermKey;
    const recomputeLight = lightKey === undefined || retained === null || retained.key !== lightKey ||
      retained.target !== this.lightTerm || retained.inputs.some((buffer, i) => buffer !== lightInputs[i]);
    if (recomputeLight) this.lightTermSource = null;

    let dispatches = 0, submissions = 0;
    const encoder = stageEncoder(this.device, recorder, 'ukibori-emissive-effects');
    const groups = { x: Math.ceil(width / 8), y: Math.ceil(height / 8) };
    if (recomputeLight) {
      const group = this.lightGroup.get(this.device, { layout: this.lightLayout!, entries: [...lightInputs, this.lightTerm, this.params].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites: { querySet: timestampWrites.querySet, beginningOfPassWriteIndex: timestampWrites.beginningOfPassWriteIndex } } : undefined);
      pass.setPipeline(this.lightPipeline!);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(groups.x, groups.y);
      pass.end();
      dispatches++;
    }
    const applyGroup = this.applyGroup.get(this.device, { layout: this.applyLayout!, entries: [buffers[0], buffers[1], buffers[2], buffers[5], buffers[6], this.lightTerm, this.output, this.params].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const applyTimestamps = timestampWrites === undefined ? undefined : recomputeLight
      ? (timestampWrites.endOfPassWriteIndex === undefined ? undefined : { querySet: timestampWrites.querySet, endOfPassWriteIndex: timestampWrites.endOfPassWriteIndex })
      : timestampWrites;
    const pass = encoder.beginComputePass(applyTimestamps ? { timestampWrites: applyTimestamps } : undefined);
    pass.setPipeline(this.applyPipeline!);
    pass.setBindGroup(0, applyGroup);
    pass.dispatchWorkgroups(groups.x, groups.y);
    pass.end();
    dispatches++;
    submissions += endStage(this.device, recorder, encoder, false);
    if (recomputeLight && lightKey !== undefined) {
      this.lightTermSource = { key: lightKey, inputs: lightInputs, target: this.lightTerm };
    }
    if (options.bloomIntensity > 0 && options.bloomRadius > 0) {
      const result = this.bloom.dispatch([this.output, ...buffers.slice(1)], width, height, this.bloomParamBytes, retention?.bloomKey, recorder);
      return {
        buffer: result.buffer, byteLength: result.byteLength,
        newAllocations: newAllocations + result.newAllocations,
        dispatches: dispatches + result.dispatches,
        submissions: submissions + result.submissions,
        lightTermRecomputed: recomputeLight,
        bloomHorizontalRecomputed: result.horizontalRecomputed,
      };
    }
    return { buffer: this.output, newAllocations, byteLength: bytes, dispatches, submissions, lightTermRecomputed: recomputeLight, bloomHorizontalRecomputed: false };
  }
  /**
   * Phase 2-2: compute (or keep) ONLY the retained geometry-only terms — the
   * emitter light term (three f32 per texel) and, when bloom is on, the
   * bloom horizontal pass (vec4<f32> per texel). The composite pass then
   * performs the per-frame apply and the bloom vertical gather itself, so no
   * per-frame color buffer is written here. `inputs` are
   * `[objectId, materialId, height, normal, materials]`. The retention rules
   * are those of `dispatch` (keys + bound buffers + allocations).
   * `timestampWrites` (beginning only) goes on the first pass that runs.
   */
  prepareRetained(inputs: readonly GpuBufferLike[], width: number, height: number, materialCount: number, dpr: number, exposure: number, options: EffectiveEmissiveEffects, timestampWrites?: GpuTimestampWritesLike, basePlane?: BasePlaneOptions, retention?: EmissiveEffectsRetention): {
    lightTerm: GpuBufferLike;
    lightTermByteLength: number;
    bloomHorizontal: GpuBufferLike | null;
    bloomHorizontalByteLength: number;
    newAllocations: number;
    dispatches: number;
    submissions: number;
    lightTermRecomputed: boolean;
    bloomHorizontalRecomputed: boolean;
  } {
    const bytes = width * height * 4, limits = this.device.limits;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || !Number.isFinite(dpr) || dpr <= 0) throw new RangeError('invalid emissive extent or dpr');
    const lightBytes = width * height * LIGHT_TERM_BYTES_PER_TEXEL;
    if (!Number.isSafeInteger(lightBytes) || lightBytes > limits.maxStorageBufferBindingSize || lightBytes > (limits.maxBufferSize ?? Infinity))
      throw new Error('emissive light term exceeds device limits');
    if (Math.ceil(width / 8) > (limits.maxComputeWorkgroupsPerDimension ?? 65535) || Math.ceil(height / 8) > (limits.maxComputeWorkgroupsPerDimension ?? 65535))
      throw new Error('emissive dispatch exceeds device limits');
    const required = [bytes, bytes, bytes, bytes * 3, Math.max(4, materialCount * 64)];
    if (inputs.length !== 5 || inputs.some((buffer, i) => buffer.size < required[i])) throw new RangeError('invalid emissive input buffer');
    const bloom = options.bloomIntensity > 0 && options.bloomRadius > 0;
    if (bloom && (bytes * 4 > limits.maxStorageBufferBindingSize || bytes * 4 > (limits.maxBufferSize ?? Infinity))) throw new RangeError('bloom intermediate exceeds device limits');
    const recorder = retention?.recorder;
    let newAllocations = 0;
    if (!this.lightTerm || this.lightTerm.size < lightBytes) {
      this.lightTerm?.destroy();
      this.lightTerm = this.device.createBuffer({ size: lightBytes, usage: 128 });
      this.lightTermSource = null;
      newAllocations++;
    }
    if (!this.params) {
      this.params = this.device.createBuffer({ size: PARAMS_BYTE_LENGTH, usage: 72 });
      newAllocations++;
    }
    if (!this.lightPipeline) this.createPipelines();
    // Identical params packing to `dispatch` (the shadow fields are unused
    // by the light-term and bloom-horizontal kernels).
    this.packParams(width, height, materialCount, dpr, exposure, options, [0, 0, 0], 0, basePlane);
    this.bloomParamBytes.set(this.paramBytes);
    new DataView(this.paramBytes.buffer).setFloat32(32, 0, true); // as in `dispatch`
    const lightKey = retention?.lightTermKey;
    const retained = this.lightTermSource;
    const lightInputs = inputs;
    const recomputeLight = lightKey === undefined || retained === null || retained.key !== lightKey ||
      retained.target !== this.lightTerm || retained.inputs.some((buffer, i) => buffer !== lightInputs[i]);
    let dispatches = 0, submissions = 0;
    let pendingBegin = timestampWrites;
    if (recomputeLight) {
      this.lightTermSource = null;
      this.device.queue.writeBuffer(this.params!, 0, this.paramBytes);
      const encoder = stageEncoder(this.device, recorder, 'ukibori-emissive-light-term');
      const group = this.lightGroup.get(this.device, { layout: this.lightLayout!, entries: [...lightInputs, this.lightTerm, this.params].map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const pass = encoder.beginComputePass(pendingBegin ? { timestampWrites: pendingBegin } : undefined);
      pendingBegin = undefined;
      pass.setPipeline(this.lightPipeline!);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      dispatches++;
      submissions += endStage(this.device, recorder, encoder, false);
      if (lightKey !== undefined) this.lightTermSource = { key: lightKey, inputs: lightInputs, target: this.lightTerm };
    }
    let bloomHorizontal: GpuBufferLike | null = null, bloomHorizontalRecomputed = false;
    if (bloom) {
      const result = this.bloom.horizontalOnly(inputs[1], inputs[4], width, height, this.bloomParamBytes, retention?.bloomKey, recorder, pendingBegin);
      if (result.dispatches > 0) pendingBegin = undefined;
      bloomHorizontal = result.buffer;
      bloomHorizontalRecomputed = result.horizontalRecomputed;
      newAllocations += result.newAllocations;
      dispatches += result.dispatches;
      submissions += result.submissions;
    }
    return { lightTerm: this.lightTerm, lightTermByteLength: lightBytes, bloomHorizontal, bloomHorizontalByteLength: bytes * 4,
      newAllocations, dispatches, submissions, lightTermRecomputed: recomputeLight, bloomHorizontalRecomputed };
  }

  private createPipelines(): void {
    const create = (code: string, storage: number) => {
      const layout = this.device.createBindGroupLayout({ entries: [...Array.from({ length: storage }, (_, binding) => ({ binding, visibility: 4, buffer: { type: binding === storage - 1 ? 'storage' as const : 'read-only-storage' as const } })), { binding: storage, visibility: 4, buffer: { type: 'uniform' } }] });
      const pipeline = this.device.createComputePipeline({ layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module: this.device.createShaderModule({ code }), entryPoint: 'main' } });
      return { layout, pipeline };
    };
    const light = create(EMISSIVE_LIGHT_TERM_WGSL, 6), apply = create(EMISSIVE_APPLY_WGSL, 7);
    this.lightLayout = light.layout; this.lightPipeline = light.pipeline;
    this.applyLayout = apply.layout; this.applyPipeline = apply.pipeline;
  }

  private packParams(width: number, height: number, materialCount: number, dpr: number, exposure: number, options: EffectiveEmissiveEffects, shadowColor: readonly number[], shadowAlpha: number, basePlane?: BasePlaneOptions): void {
    const v = new DataView(this.paramBytes.buffer);
    [width, height, options.quality, materialCount].forEach((n, i) => v.setUint32(i * 4, n, true));
    [dpr, Math.min(65504, exposure), options.lightIntensity, options.lightRadius, options.bloomIntensity, options.bloomRadius, options.threshold, Math.round(shadowAlpha * 255) / 255, ...shadowColor.map(n => n / 255), 0].forEach((n, i) => v.setFloat32(16 + i * 4, n, true));
    const plane = sanitizeBasePlane(basePlane);
    [plane?.baseColor.r ?? 0, plane?.baseColor.g ?? 0, plane?.baseColor.b ?? 0, plane ? 1 : 0].forEach((n, i) => v.setFloat32(64 + i * 4, n, true));
  }

  /** Forget every retained intermediate (the next dispatch recomputes it). */
  discardRetained(): void { this.lightTermSource = null; this.bloom.discardRetained(); }
  dispose() {
    this.bloom.dispose(); this.output?.destroy(); this.lightTerm?.destroy(); this.params?.destroy();
    this.output = null; this.lightTerm = null; this.params = null;
    this.lightPipeline = null; this.lightLayout = null; this.applyPipeline = null; this.applyLayout = null;
    this.lightGroup.clear(); this.applyGroup.clear(); this.lightTermSource = null;
  }
}

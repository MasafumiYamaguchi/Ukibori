import type { GpuComputeDeviceLike, GpuComputePipelineLike, GpuBindGroupLayoutLike } from './height-pass';
import type { GpuBufferLike } from './uploader';
import { BindGroupCache, endStage, stageEncoder } from './frame-recorder';
import type { GpuFrameRecorder } from './frame-recorder';
import type { GpuTimestampWritesLike } from './timestamp-profiler';
import { ZeroOutsideRegion, packRect, rectEquals } from './emissive-region';
import type { TileRect } from './tiles';
/** Params block shared with emissive-effects-pass.ts (rect/origin at 80/96). */
export const BLOOM_PARAMS_BYTE_LENGTH = 112;
const SHARED = /* wgsl */ `
struct Params { width:u32, height:u32, quality:u32, materialCount:u32,
 dpr:f32, exposure:f32, lightIntensity:f32, lightRadius:f32,
 bloomIntensity:f32, bloomRadius:f32, threshold:f32, shadowAlpha:f32,
 shadowR:f32, shadowG:f32, shadowB:f32, pad:f32, basePlane:vec4<f32>,
 rect:vec4<u32>, origin:vec4<u32> }
fn encode(x:f32)->f32{let v=clamp(x,0.0,1.0);if(v<=0.0031308){return 12.92*v;}return 1.055*pow(v,1.0/2.4)-0.055;}
fn decode(v:f32)->f32{if(v<=0.04045){return v/12.92;}return pow((v+0.055)/1.055,2.4);}
`;
const HORIZONTAL = SHARED + /* wgsl */ `
@group(0) @binding(0) var<storage,read> materialIds:array<u32>;
@group(0) @binding(1) var<storage,read> materials:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p:Params;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let id=vec3<u32>(gid.x+p.origin.x,gid.y+p.origin.y,gid.z);
 if(id.x>=p.width||id.y>=p.height){return;}
 if(id.x<p.rect.x||id.y<p.rect.y||id.x>=p.rect.z||id.y>=p.rect.w){output[id.y*p.width+id.x]=vec4<f32>(0.0);return;}
 let radius=p.bloomRadius*p.dpr;let count=i32(ceil(radius));var total=0.0;var sum=vec3<f32>(0.0);
 for(var k=-count;k<=count;k++){
  let t=f32(k)/radius;let w=exp(-4.5*t*t);total+=w;
  let x=i32(id.x)+k;if(x<0||x>=i32(p.width)){continue;}
  let m=materialIds[id.y*p.width+u32(x)];if(m>=p.materialCount){continue;}
  let a=m*16u+8u;let rgb=min(vec3<f32>(materials[a],materials[a+1u],materials[a+2u]),vec3<f32>(65504.0))*p.exposure;
  let peak=max(rgb.r,max(rgb.g,rgb.b));if(peak>0.0){sum+=rgb*(max(0.0,peak-p.threshold)/peak)*w;}
 }
 output[id.y*p.width+id.x]=vec4<f32>(sum/total,0.0);
}
`;
const VERTICAL = SHARED + /* wgsl */ `
@group(0) @binding(0) var<storage,read> horizontal:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> colors:array<u32>;
@group(0) @binding(2) var<storage,read> owners:array<u32>;
@group(0) @binding(3) var<storage,read> visibility:array<f32>;
@group(0) @binding(4) var<storage,read_write> output:array<u32>;
@group(0) @binding(5) var<uniform> p:Params;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=p.width||id.y>=p.height){return;}
 let radius=p.bloomRadius*p.dpr;let count=i32(ceil(radius));var total=0.0;var sum=vec3<f32>(0.0);
 for(var k=-count;k<=count;k++){
  let t=f32(k)/radius;let w=exp(-4.5*t*t);total+=w;
  let y=i32(id.y)+k;if(y<0||y>=i32(p.height)){continue;}
  sum+=horizontal[u32(y)*p.width+id.x].rgb*w;
 }
 let g=id.y*p.width+id.x;let raw=unpack4x8unorm(colors[g]);let glow=sum/total*p.bloomIntensity;
 var rgb=vec3<f32>(0.0);var alpha=1.0;
 if(owners[g]!=0xffffffffu||p.basePlane.w!=0.0){rgb=vec3<f32>(encode(decode(raw.r)+glow.r),encode(decode(raw.g)+glow.g),encode(decode(raw.b)+glow.b));}
 else{
  let a0=p.shadowAlpha*(1.0-clamp(visibility[g],0.0,1.0));let shadow=vec3<f32>(p.shadowR,p.shadowG,p.shadowB)*a0;
  let spill=max(vec3<f32>(0.0),raw.rgb-shadow);
  rgb=min(vec3<f32>(1.0),shadow+vec3<f32>(encode(decode(spill.r)+glow.r),encode(decode(spill.g)+glow.g),encode(decode(spill.b)+glow.b)));
  alpha=max(a0,max(rgb.r,max(rgb.g,rgb.b)));
 }
 let bytes=vec4<u32>(floor(clamp(vec4<f32>(rgb,alpha),vec4<f32>(0.0),vec4<f32>(1.0))*255.0+vec4<f32>(0.5)));
 output[g]=bytes.r|(bytes.g<<8u)|(bytes.b<<16u)|(bytes.a<<24u);
}
`;
/**
 * Full-resolution separable Gaussian: no sparse-grid bands around
 * silhouettes. The horizontal pass reads only the material ids, the
 * emission table and the params it uses (extent, DPR, radius, threshold,
 * exposure, material count), so its result is retained while the caller's
 * `horizontalKey`, the compute rect and the bound buffers are unchanged; the
 * vertical pass (which composites over the per-frame color) always runs.
 *
 * `horizontalOnly` may restrict the horizontal pass to a compute rect
 * (`bloomHorizontalRect` of `emissive-region.ts`): texels outside it are
 * exactly zero in the full-frame result, and the retained buffer is kept
 * zero there by dispatching over the union with the previous run's rect.
 */
export class EmissiveBloomPass {
  private horizontal: GpuBufferLike | null = null;
  private output: GpuBufferLike | null = null;
  private params: GpuBufferLike | null = null;
  private pipelines: Array<{
    pipeline: GpuComputePipelineLike;
    layout: GpuBindGroupLayoutLike;
    groups: BindGroupCache;
  }> = [];
  private horizontalSource: { key: string; materialIds: GpuBufferLike; materials: GpuBufferLike; target: GpuBufferLike; rect: TileRect | null } | null = null;
  private readonly horizontalRegion = new ZeroOutsideRegion();
  private readonly paramScratch = new Uint8Array(BLOOM_PARAMS_BYTE_LENGTH);
  constructor(private readonly device: GpuComputeDeviceLike) { }
  dispatch(inputs: readonly GpuBufferLike[], width: number, height: number, params: Uint8Array, horizontalKey?: string, recorder?: GpuFrameRecorder) {
    const bytes = width * height * 4;
    if (bytes * 4 > this.device.limits.maxStorageBufferBindingSize || bytes * 4 > (this.device.limits.maxBufferSize ?? Infinity))
      throw new RangeError('bloom intermediate exceeds device limits');
    let newAllocations = 0;
    if (!this.horizontal || this.horizontal.size < bytes * 4) {
      this.horizontal?.destroy();
      this.horizontal = this.device.createBuffer({ size: bytes * 4, usage: 128 });
      this.horizontalSource = null;
      this.horizontalRegion.zeroFilled(width, height);
      newAllocations++;
    }
    if (!this.output || this.output.size < bytes) {
      this.output?.destroy();
      this.output = this.device.createBuffer({ size: bytes, usage: 140 });
      newAllocations++;
    }
    if (!this.params) {
      this.params = this.device.createBuffer({ size: BLOOM_PARAMS_BYTE_LENGTH, usage: 72 });
      newAllocations++;
    }
    // The standalone chain always computes the whole frame.
    const full: TileRect = { x: 0, y: 0, width, height };
    this.device.queue.writeBuffer(this.params, 0, this.packRegion(params, full, full));
    if (!this.pipelines.length) this.createPipelines();
    const retained = this.horizontalSource;
    const runHorizontal = horizontalKey === undefined || retained === null || retained.key !== horizontalKey ||
      retained.materialIds !== inputs[2] || retained.materials !== inputs[5] || retained.target !== this.horizontal ||
      !rectEquals(retained.rect, full);
    if (runHorizontal) this.horizontalSource = null;
    const stages = [[inputs[2], inputs[5], this.horizontal, this.params], [this.horizontal, inputs[0], inputs[1], inputs[6], this.output!, this.params]];
    const encoder = stageEncoder(this.device, recorder, 'ukibori-emissive-bloom');
    let dispatches = 0;
    stages.forEach((buffers, i) => {
      if (i === 0 && !runHorizontal) return;
      const { pipeline, layout, groups } = this.pipelines[i];
      const group = groups.get(this.device, { layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      dispatches++;
    });
    const submissions = endStage(this.device, recorder, encoder, false);
    if (runHorizontal) this.horizontalRegion.commit(width, height, full);
    if (runHorizontal && horizontalKey !== undefined) {
      this.horizontalSource = { key: horizontalKey, materialIds: inputs[2], materials: inputs[5], target: this.horizontal, rect: full };
    }
    return { buffer: this.output!, newAllocations, byteLength: bytes, dispatches, submissions, horizontalRecomputed: runHorizontal };
  }
  /**
   * Phase 2-2: run (or keep) ONLY the retained horizontal pass; the
   * composite pass performs the vertical gather. Same retention rule as
   * `dispatch`, plus the compute rect. Returns the horizontal buffer
   * (vec4<f32> per texel), exactly zero outside `rect`.
   *
   * `rect` is the region to compute (`undefined` = the whole frame, `null`
   * = nothing: the result is all zero). Only the union of `rect` and the
   * previous run's rect is dispatched; the rest of the frame keeps its zero.
   */
  horizontalOnly(materialIds: GpuBufferLike, materials: GpuBufferLike, width: number, height: number, params: Uint8Array, horizontalKey?: string, recorder?: GpuFrameRecorder, timestampWrites?: GpuTimestampWritesLike, rect?: TileRect | null) {
    const bytes = width * height * 4;
    if (bytes * 4 > this.device.limits.maxStorageBufferBindingSize || bytes * 4 > (this.device.limits.maxBufferSize ?? Infinity))
      throw new RangeError('bloom intermediate exceeds device limits');
    let newAllocations = 0;
    if (!this.horizontal || this.horizontal.size < bytes * 4) {
      this.horizontal?.destroy();
      this.horizontal = this.device.createBuffer({ size: bytes * 4, usage: 128 });
      this.horizontalSource = null;
      this.horizontalRegion.zeroFilled(width, height);
      newAllocations++;
    }
    if (!this.params) {
      this.params = this.device.createBuffer({ size: BLOOM_PARAMS_BYTE_LENGTH, usage: 72 });
      newAllocations++;
    }
    if (!this.pipelines.length) this.createPipelines();
    const compute = rect === undefined ? { x: 0, y: 0, width, height } : rect;
    const retained = this.horizontalSource;
    const runHorizontal = horizontalKey === undefined || retained === null || retained.key !== horizontalKey ||
      retained.materialIds !== materialIds || retained.materials !== materials || retained.target !== this.horizontal ||
      !rectEquals(retained.rect, compute);
    let dispatches = 0, submissions = 0;
    if (runHorizontal) {
      this.horizontalSource = null;
      const region = this.horizontalRegion.dispatchRegion(width, height, compute);
      if (region !== null) {
        this.device.queue.writeBuffer(this.params, 0, this.packRegion(params, compute, region));
        const { pipeline, layout, groups } = this.pipelines[0];
        const group = groups.get(this.device, { layout, entries: [materialIds, materials, this.horizontal, this.params].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const encoder = stageEncoder(this.device, recorder, 'ukibori-emissive-bloom');
        const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : undefined);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(region.width / 8), Math.ceil(region.height / 8));
        pass.end();
        dispatches++;
        submissions += endStage(this.device, recorder, encoder, false);
      }
      this.horizontalRegion.commit(width, height, compute);
      if (horizontalKey !== undefined) this.horizontalSource = { key: horizontalKey, materialIds, materials, target: this.horizontal, rect: compute };
    }
    return { buffer: this.horizontal, newAllocations, dispatches, submissions, horizontalRecomputed: runHorizontal, rect: compute };
  }

  /** `params` with the compute rect (offset 80) and the dispatch origin (offset 96). */
  private packRegion(params: Uint8Array, compute: TileRect | null, region: TileRect): Uint8Array {
    const out = this.paramScratch;
    out.fill(0);
    out.set(params.subarray(0, Math.min(params.byteLength, 80)));
    const view = new DataView(out.buffer);
    packRect(compute).forEach((n, i) => view.setUint32(80 + i * 4, n, true));
    view.setUint32(96, region.x, true);
    view.setUint32(100, region.y, true);
    return out;
  }

  private createPipelines(): void {
    this.pipelines = [HORIZONTAL, VERTICAL].map((code, index) => {
      const outputBinding = index === 0 ? 2 : 4;
      const layout = this.device.createBindGroupLayout({ entries: Array.from({ length: outputBinding + 2 }, (_, binding) => ({ binding, visibility: 4, buffer: { type: binding > outputBinding ? 'uniform' as const : binding === outputBinding ? 'storage' as const : 'read-only-storage' as const } })) });
      const pipeline = this.device.createComputePipeline({ layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module: this.device.createShaderModule({ code }), entryPoint: 'main' } });
      return { pipeline, layout, groups: new BindGroupCache() };
    });
  }

  /** Forget the retained horizontal pass (the next dispatch recomputes it). */
  discardRetained(): void { this.horizontalSource = null; this.horizontalRegion.invalidate(); }
  dispose() { this.horizontal?.destroy(); this.output?.destroy(); this.params?.destroy(); this.horizontal = this.output = this.params = null; this.pipelines = []; this.horizontalSource = null; this.horizontalRegion.invalidate(); }
}

import { describe, expect, it } from "vitest";
import { createScene } from "../scene";
import type { Scene } from "../scene";
import type { ShadowOptions } from "../shadow";
import { encodeScene, parseHeader } from "./encode";
import { HEADER_SIZE, SURFACE_STRIDE } from "./layout";
import { SceneUploader } from "./uploader";
import type { GpuBufferLike, SceneBindings } from "./uploader";
import { COMPUTE_STAGE_VISIBILITY, HeightPass } from "./height-pass";
import type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuCommandBufferLike,
  GpuCommandEncoderLike,
  GpuComputeDeviceLike,
  GpuComputePassEncoderLike,
  GpuComputePipelineLike,
  GpuLimitsLike,
  GpuPipelineLayoutLike,
  GpuShaderModuleLike,
  HeightPassSnapshot,
} from "./height-pass";
import {
  SHADOW_FINALIZE_WGSL,
  SHADOW_FINALIZE_WORKGROUP_SIZE,
  SHADOW_OUTPUT_BYTES_PER_TEXEL,
  SHADOW_PACK_WGSL,
  SHADOW_PARAMS_BYTE_LENGTH,
  SHADOW_STEPS_PER_WORD,
  SHADOW_SWEEP_RECORD_BYTES,
  SHADOW_SWEEP_WGSL,
  SHADOW_TILE,
  SHADOW_WORKGROUP_SIZE,
  shadowPlaneWords,
} from "./shadow-pass-wgsl";
import {
  SHADOW_PASS_OUTPUT_USAGE,
  ShadowPass,
  sanitizeShadowOptions,
  shadowHeightBindingsFromHeightPass,
} from "./shadow-pass";
import type { ShadowPassInput } from "./shadow-pass";
import { GPU_USAGE_STORAGE } from "./layout";
import {
  SHADOW_SWEEP_ELEVATIONS,
  computeShadowSweepDirections,
  planShadowSweeps,
} from "../shadow-sampling";
import { lightingVisibilityBindingFromShadowPass } from "./lighting-pass";
import { presentationVisibilityBindingFromShadowPass } from "./presentation-pass";

// ---------------------------------------------------------------------------
// Realistic structural mock: implements the same GpuComputeDeviceLike surface
// the real GPUDevice is cast into, with no fabricated WebGPU methods. It
// records every call; it does NOT execute shaders (numeric parity is a
// real-GPU browser test, not a mock claim).
// ---------------------------------------------------------------------------

class MockBuffer implements GpuBufferLike {
  destroyed = false;
  constructor(
    readonly size: number,
    readonly usage: number,
    readonly label?: string,
  ) {}
  destroy(): void {
    this.destroyed = true;
  }
}

class MockComputePass implements GpuComputePassEncoderLike {
  readonly log: string[] = [];
  readonly calls: { pipeline: unknown; bindGroups: Array<{ index: number; bindGroup: unknown }>; dispatch: Array<{ x: number; y: number; z: number }> } = {
    pipeline: null,
    bindGroups: [],
    dispatch: [],
  };

  setPipeline(pipeline: GpuComputePipelineLike): void {
    this.calls.pipeline = pipeline;
    this.log.push("setPipeline");
  }
  setBindGroup(index: number, bindGroup: GpuBindGroupLike): void {
    this.calls.bindGroups.push({ index, bindGroup });
    this.log.push(`setBindGroup(${index})`);
  }
  dispatchWorkgroups(x: number, y = 1, z = 1): void {
    this.calls.dispatch.push({ x, y, z });
    this.log.push(`dispatch(${x})`);
  }
  end(): void {
    this.log.push("end");
  }
}

class MockEncoder implements GpuCommandEncoderLike {
  readonly passes: MockComputePass[] = [];
  finished = false;
  beginComputePass(): GpuComputePassEncoderLike {
    const pass = new MockComputePass();
    this.passes.push(pass);
    return pass;
  }
  finish(): GpuCommandBufferLike {
    this.finished = true;
    return { label: "mock-cmd" };
  }
}

class MockDevice implements GpuComputeDeviceLike {
  readonly limits: GpuLimitsLike;
  readonly created: Array<{ desc: { size: number; usage: number; label?: string }; buffer: MockBuffer }> = [];
  readonly shaderModules: string[] = [];
  readonly pipelines: Array<{
    layout: GpuPipelineLayoutLike;
    module: GpuShaderModuleLike;
    entryPoint: string;
    pipeline: GpuComputePipelineLike;
  }> = [];
  readonly bindGroupLayouts: Array<{
    entries: GpuBindGroupLayoutEntryLike[];
    layout: GpuBindGroupLayoutLike;
  }> = [];
  readonly pipelineLayouts: Array<{
    bindGroupLayouts: GpuBindGroupLayoutLike[];
    layout: GpuPipelineLayoutLike;
  }> = [];
  readonly bindGroups: Array<{
    layout: GpuBindGroupLayoutLike;
    entries: GpuBindGroupEntryLike[];
    bindGroup: GpuBindGroupLike;
  }> = [];
  readonly encoders: MockEncoder[] = [];
  readonly writes: Array<{ buffer: MockBuffer; dstByteOffset: number; bytes: Uint8Array }> = [];
  readonly submits: GpuCommandBufferLike[][] = [];

  constructor(limits: Partial<GpuLimitsLike> = {}) {
    this.limits = {
      maxStorageBufferBindingSize: 1 << 28,
      maxBufferSize: 1 << 28,
      maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBuffersPerShaderStage: 8,
      ...limits,
    };
  }

  readonly queue = {
    writeBuffer: (buffer: GpuBufferLike, dstByteOffset: number, source: Uint8Array): void => {
      const mock = buffer as MockBuffer;
      this.writes.push({ buffer: mock, dstByteOffset, bytes: source.slice() });
    },
    submit: (commandBuffers: readonly GpuCommandBufferLike[]): void => {
      this.submits.push([...commandBuffers]);
    },
  };

  createBuffer(desc: { size: number; usage: number; label?: string }): GpuBufferLike {
    const buffer = new MockBuffer(desc.size, desc.usage, desc.label);
    this.created.push({ desc, buffer });
    return buffer;
  }

  createShaderModule(desc: { code: string; label?: string }): GpuShaderModuleLike {
    this.shaderModules.push(desc.code);
    return { label: desc.label };
  }

  createComputePipeline(desc: {
    layout: GpuPipelineLayoutLike;
    compute: { module: GpuShaderModuleLike; entryPoint: string };
    label?: string;
  }): GpuComputePipelineLike {
    const pipeline = { label: desc.label };
    this.pipelines.push({
      layout: desc.layout,
      module: desc.compute.module,
      entryPoint: desc.compute.entryPoint,
      pipeline,
    });
    return pipeline;
  }

  createBindGroupLayout(desc: {
    entries: readonly GpuBindGroupLayoutEntryLike[];
    label?: string;
  }): GpuBindGroupLayoutLike {
    const layout = { label: desc.label };
    this.bindGroupLayouts.push({ entries: [...desc.entries], layout });
    return layout;
  }

  createPipelineLayout(desc: {
    bindGroupLayouts: readonly GpuBindGroupLayoutLike[];
    label?: string;
  }): GpuPipelineLayoutLike {
    const layout = { label: desc.label };
    this.pipelineLayouts.push({ bindGroupLayouts: [...desc.bindGroupLayouts], layout });
    return layout;
  }

  createBindGroup(desc: {
    layout: GpuBindGroupLayoutLike;
    entries: readonly GpuBindGroupEntryLike[];
    label?: string;
  }): GpuBindGroupLike {
    const bindGroup = { label: desc.label };
    this.bindGroups.push({ layout: desc.layout, entries: [...desc.entries], bindGroup });
    return bindGroup;
  }

  createCommandEncoder(desc?: { label?: string }): GpuCommandEncoderLike {
    const encoder = new MockEncoder();
    this.encoders.push(encoder);
    return encoder;
  }
}

// ---------------------------------------------------------------------------
// Fixture scenes
// ---------------------------------------------------------------------------

function shadowScene(angularRadius?: number): Scene {
  return createScene({
    width: 100,
    height: 80,
    surfaces: [
      {
        id: "panel",
        position: { x: 0, y: 0 },
        size: { x: 100, y: 80 },
        elevation: 0,
        thickness: 0,
        shape: { kind: "roundedRect", radius: 0 },
        profile: { kind: "flat" },
        material: "silicone",
        castsShadow: false,
        receivesShadow: true,
      },
      {
        id: "btn",
        position: { x: 30, y: 30 },
        size: { x: 20, y: 20 },
        elevation: 4,
        thickness: 0,
        shape: { kind: "roundedRect", radius: 0 },
        profile: { kind: "flat" },
        material: "silicone",
        castsShadow: true,
        receivesShadow: true,
      },
    ],
    light: {
      direction: { x: -0.70710678, y: 0, z: 0.70710678 },
      intensity: 1,
      ...(angularRadius !== undefined ? { angularRadius } : {}),
    },
  });
}

/**
 * Dispatch the height pass on `heightMock` (a normal-limit device) and
 * build the full ShadowPass input through the public helper. The ShadowPass
 * under test may use a DIFFERENT (constrained) mock: MockBuffers are
 * structural, so bindings created on one mock bind cleanly on another.
 */
function dispatchHeightAndInput(
  heightMock: MockDevice,
  scene: Scene,
  dpr = 1,
): { encoded: ReturnType<typeof encodeScene>; bindings: SceneBindings; input: ShadowPassInput } {
  const encoded = encodeScene(scene, dpr);
  const uploader = new SceneUploader(heightMock);
  uploader.upload(encoded);
  const bindings = uploader.getBindings();
  const heightPass = new HeightPass(heightMock);
  heightPass.dispatch(encoded, bindings);
  const inputs = shadowHeightBindingsFromHeightPass(heightPass.getSnapshot());
  return {
    encoded,
    bindings,
    input: {
      scene: encoded,
      bindings,
      height: inputs.height,
      casterHeight: inputs.casterHeight,
      objectId: inputs.objectId,
    },
  };
}

function setup() {
  const mock = new MockDevice();
  return { mock };
}

/** A normal-limit mock used only to produce height-pass inputs. */
function heightSetup() {
  return new MockDevice();
}

const COUNT_STORAGE = (entries: readonly GpuBindGroupLayoutEntryLike[]) =>
  entries.filter((e) => e.buffer?.type === "storage" || e.buffer?.type === "read-only-storage")
    .length;

// ---------------------------------------------------------------------------

describe("sanitizeShadowOptions — effective f32 option sanitization", () => {
  const ctx = { sceneDiagonal: Math.hypot(100, 80), lightXYLength: 0.5 };

  it("uses the documented defaults (maxDistance = diagonal / |L.xy|, bias 0.5, 4 samples)", () => {
    const o = sanitizeShadowOptions({}, ctx);
    expect(o.bias).toBe(0.5);
    expect(o.maxDistance).toBe(Math.fround(Math.hypot(100, 80) / 0.5));
    expect(o.samples).toBe(4);
    expect(Object.keys(o).sort()).toEqual(["bias", "maxDistance", "samples"]);
    expect(sanitizeShadowOptions({}, { ...ctx, lightXYLength: 0 }).maxDistance).toBe(Math.fround(Math.hypot(100, 80)));
  });

  it("f32-rounds representable values and falls back on invalid ones", () => {
    const o = sanitizeShadowOptions({ bias: 0.1, maxDistance: 33.3, samples: 16 }, ctx);
    expect(o.bias).toBe(Math.fround(0.1));
    expect(o.maxDistance).toBe(Math.fround(33.3));
    expect(o.samples).toBe(16);
    const fallback = sanitizeShadowOptions({ bias: -1, maxDistance: Number.NaN, samples: 3 }, ctx);
    expect(fallback.bias).toBe(0.5);
    expect(fallback.maxDistance).toBe(Math.fround(Math.hypot(100, 80) / 0.5));
    expect(fallback.samples).toBe(4);
    expect(sanitizeShadowOptions({ maxDistance: 0 }, ctx).maxDistance).toBe(Math.fround(Math.hypot(100, 80) / 0.5));
    expect(sanitizeShadowOptions({ maxDistance: 1e300 }, ctx).maxDistance).toBe(Math.fround(Math.hypot(100, 80) / 0.5));
  });

  it("does not accept the removed ray-march step / half-resolution options (type level)", () => {
    // @ts-expect-error the ray-march step option was removed (phase 3-1 sweeps)
    const step: ShadowOptions = { stepSize: 0.5 };
    // @ts-expect-error the half-resolution soft raster option was removed
    const half: ShadowOptions = { resolution: "half" };
    expect(Object.keys(sanitizeShadowOptions(step, ctx)).sort()).toEqual(["bias", "maxDistance", "samples"]);
    expect(Object.keys(sanitizeShadowOptions(half, ctx)).sort()).toEqual(["bias", "maxDistance", "samples"]);
  });
});

describe("ShadowPass — sweep pipelines, bindings and dispatch", () => {
  it("creates the sweep / finalize / pack modules, layouts and pipelines once", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    pass.dispatch({ ...input, options: { bias: 0.25 } });
    expect(mock.shaderModules).toEqual([SHADOW_SWEEP_WGSL, SHADOW_FINALIZE_WGSL, SHADOW_PACK_WGSL]);
    expect(mock.pipelines.map((p) => p.pipeline.label)).toEqual([
      "ukibori-shadow-sweep", "ukibori-shadow-pack", "ukibori-shadow-finalize",
    ]);
    expect(mock.pipelines.map((p) => p.entryPoint)).toEqual(["main", "main", "main"]);
    expect(mock.bindGroupLayouts).toHaveLength(3);
    for (const p of mock.pipelines) expect(p.layout).not.toBe("auto");
    // storage bindings per stage stay within the spec minimum of 8
    for (const layout of mock.bindGroupLayouts) expect(COUNT_STORAGE(layout.entries)).toBeLessThanOrEqual(8);
    expect(mock.bindGroupLayouts[0].entries.map((e) => e.buffer?.type)).toEqual([
      "uniform", "read-only-storage", "storage",
    ]);
    // pack
    expect(mock.bindGroupLayouts[1].entries.map((e) => e.buffer?.type)).toEqual([
      "uniform", "read-only-storage", "read-only-storage", "storage",
    ]);
    // finalize
    expect(mock.bindGroupLayouts[2].entries.map((e) => e.buffer?.type)).toEqual([
      "uniform", "read-only-storage", "read-only-storage", "read-only-storage", "storage",
    ]);
    for (const layout of mock.bindGroupLayouts) {
      for (const entry of layout.entries) expect(entry.visibility).toBe(COMPUTE_STAGE_VISIBILITY);
      expect(layout.entries[0].buffer?.minBindingSize).toBe(SHADOW_PARAMS_BYTE_LENGTH);
    }
  });

  it("binds the exact height fields, object ids and uploaded surfaces (no copies of the inputs)", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const [sweep, pack, finalize] = mock.bindGroups;
    expect(pack.entries[1].resource.buffer).toBe(input.height.buffer);
    expect(pack.entries[2].resource.buffer).toBe(input.casterHeight.buffer);
    // the packed pairs (both layouts) are what the sweep reads
    expect(pack.entries[3].resource.buffer).toBe(sweep.entries[1].resource.buffer);
    expect(sweep.entries[1].resource.size).toBe(100 * 80 * 2 * 8);
    // the finalize reads the sweep's planes, the exact object ids and surfaces
    expect(finalize.entries[1].resource.buffer).toBe(sweep.entries[2].resource.buffer);
    expect(finalize.entries[2].resource.buffer).toBe(input.objectId.buffer);
    expect(finalize.entries[3].resource.buffer).toBe(input.bindings.surfaces.buffer);
    expect(finalize.entries[3].resource.size).toBe(2 * SURFACE_STRIDE);
    expect(finalize.entries[4].resource.size).toBe(100 * 80 * SHADOW_OUTPUT_BYTES_PER_TEXEL);
    expect(pass.getSnapshot().output.buffer).toBe(finalize.entries[4].resource.buffer);
  });

  it("binds a one-record surfaces range for an empty logical scene section", () => {
    const { mock } = setup();
    const empty = createScene({ width: 1, height: 1, surfaces: [] });
    const { input } = dispatchHeightAndInput(heightSetup(), empty);
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    expect(input.bindings.surfaces.byteLength).toBe(0);
    expect(mock.bindGroups[2].entries[3].resource.size).toBe(SURFACE_STRIDE);
  });

  it("records pack, sweep and finalize in one compute pass; ignores the band", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.05));
    const pass = new ShadowPass(mock);
    const stats = pass.dispatch({ ...input, options: { samples: 4 } });
    expect(stats.submissions).toBe(1);
    expect(mock.encoders).toHaveLength(1);
    expect(mock.encoders[0].passes).toHaveLength(1);
    const plan = planShadowSweeps(
      computeShadowSweepDirections(parseHeader(input.scene.bytes).lightDirection, Math.fround(0.05), 4),
      100, 80, 1, pass.getSnapshot().options.maxDistance,
    );
    const lines = plan.sweeps.reduce((n, s) => n + s.lineCount, 0);
    expect(mock.encoders[0].passes[0].calls.dispatch).toEqual([
      { x: Math.ceil(100 / SHADOW_TILE), y: Math.ceil(80 / SHADOW_TILE), z: 1 },
      { x: Math.ceil(lines / SHADOW_WORKGROUP_SIZE), y: 1, z: 1 },
      { x: Math.ceil((100 * 80) / SHADOW_FINALIZE_WORKGROUP_SIZE), y: 1, z: 1 },
    ]);
    expect(stats.packBuilds).toBe(1);
    const last = pass.getSnapshot().lastDispatch;
    expect(last.sweepCount).toBe(4);
    expect(last.lineCount).toBe(lines);
    expect(pass.getSnapshot().decimation).toBe(1);
    // a band dispatch recomputes the whole field with the retained pairs
    const band = pass.dispatch({ ...input, options: { samples: 4 }, region: { y0: 10, y1: 19 } });
    expect(band.packBuilds).toBe(0);
    expect(mock.encoders[1].passes[0].calls.dispatch).toEqual([
      { x: Math.ceil(lines / SHADOW_WORKGROUP_SIZE), y: 1, z: 1 },
      { x: Math.ceil((100 * 80) / SHADOW_FINALIZE_WORKGROUP_SIZE), y: 1, z: 1 },
    ]);
    // an invalid band is still rejected
    expect(() => pass.dispatch({ ...input, region: { y0: 5, y1: 200 } })).toThrow();
  });

  it("retains the packed height pairs per height field and rebuilds them on a new one or after discardRetained", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(pass.dispatch(input).packBuilds).toBe(1);
    expect(pass.dispatch({ ...input, options: { bias: 0.25 } }).packBuilds).toBe(0);
    const { input: next } = dispatchHeightAndInput(heightSetup(), shadowScene());
    expect(pass.dispatch(next).packBuilds).toBe(1);
    pass.discardRetained();
    expect(pass.dispatch(next).packBuilds).toBe(1);
  });

  it("skips the sweep (and the pack) when no surface casts", () => {
    const { mock } = setup();
    const scene = shadowScene();
    const none = createScene({ ...scene, surfaces: scene.surfaces.map((s) => ({ ...s, castsShadow: false })) });
    const { input } = dispatchHeightAndInput(heightSetup(), none);
    const pass = new ShadowPass(mock);
    const stats = pass.dispatch(input);
    expect(stats.workgroupCountX).toBe(0);
    expect(mock.encoders[0].passes[0].calls.dispatch).toHaveLength(1); // finalize only
    expect(pass.getSnapshot().lastDispatch.hasCasters).toBe(false);
  });

  it("combines retained height fields with a freshly uploaded light-only scene", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const lighter = createScene({
      ...shadowScene(),
      light: { direction: { x: 0.3, y: 0.4, z: 0.8 }, intensity: 1 },
    });
    const lightEncoded = encodeScene(lighter, 1);
    const lightUploader = new SceneUploader(new MockDevice());
    lightUploader.upload(lightEncoded);
    const stats = pass.dispatch({
      scene: lightEncoded,
      bindings: lightUploader.getBindings(),
      height: input.height,
      casterHeight: input.casterHeight,
      objectId: input.objectId,
    });
    expect(stats.workgroupCountX).toBeGreaterThan(0);
    expect(stats.packBuilds).toBe(0);
    expect(pass.getSnapshot().provenance).toBe(input.height.provenance);
  });
});

describe("ShadowPass — uniform packing", () => {
  it("packs the header and every sweep record at the pinned offsets", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.05));
    const pass = new ShadowPass(mock);
    pass.dispatch({ ...input, options: { samples: 8, bias: 0.25, maxDistance: 30 } });
    const uniform = mock.writes.filter((w) => w.bytes.byteLength === SHADOW_PARAMS_BYTE_LENGTH).at(-1)!;
    const view = new DataView(uniform.bytes.buffer, uniform.bytes.byteOffset, uniform.bytes.byteLength);
    const snap = pass.getSnapshot();
    const plan = planShadowSweeps(
      computeShadowSweepDirections(parseHeader(input.scene.bytes).lightDirection, Math.fround(0.05), 8),
      100, 80, 1, snap.options.maxDistance,
      { maxCasterHeight: snap.lastDispatch.maxCasterHeight, bias: snap.options.bias },
    );
    expect(view.getFloat32(0, true)).toBe(1);
    expect(view.getFloat32(4, true)).toBe(Math.fround(0.25));
    expect(view.getUint32(8, true)).toBe(100);
    expect(view.getUint32(12, true)).toBe(80);
    expect(view.getUint32(16, true)).toBe(8);
    expect(view.getUint32(20, true)).toBe(plan.sweeps.reduce((n, s) => n + s.lineCount, 0));
    expect(view.getUint32(24, true)).toBe(snap.lastDispatch.windowed ? 1 : 0);
    expect(view.getUint32(28, true)).toBe(1);
    expect(view.getUint32(32, true)).toBe(0);
    expect(view.getUint32(36, true)).toBe(8 * SHADOW_SWEEP_ELEVATIONS);
    expect(view.getUint32(40, true)).toBe(SHADOW_SWEEP_ELEVATIONS);
    expect(view.getUint32(44, true)).toBe(2);
    let lineOffset = 0;
    let planeOffset = 0;
    plan.sweeps.forEach((sweep, s) => {
      const o = 64 + s * SHADOW_SWEEP_RECORD_BYTES;
      expect(view.getInt32(o, true)).toBe(sweep.slopeFixed);
      expect(view.getUint32(o + 4, true)).toBe(sweep.xMajor ? 1 : 0);
      expect(view.getUint32(o + 8, true)).toBe(sweep.up ? 1 : 0);
      expect(view.getUint32(o + 12, true)).toBe(sweep.window);
      expect(view.getInt32(o + 16, true)).toBe(sweep.lineMin);
      expect(view.getUint32(o + 20, true)).toBe(sweep.lineCount);
      expect(view.getUint32(o + 24, true)).toBe(lineOffset);
      expect(view.getUint32(o + 28, true)).toBe(planeOffset);
      for (let e = 0; e < SHADOW_SWEEP_ELEVATIONS; e++) {
        expect(view.getFloat32(o + 32 + e * 4, true)).toBe(sweep.slopeSteps[e]);
      }
      lineOffset += sweep.lineCount;
      planeOffset += shadowPlaneWords(sweep.xMajor ? 100 : 80, sweep.lineCount);
    });
  });

  it("packs one hard sweep with one elevation", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch({ ...input, options: { samples: 16 } });
    const uniform = mock.writes.filter((w) => w.bytes.byteLength === SHADOW_PARAMS_BYTE_LENGTH).at(-1)!;
    const view = new DataView(uniform.bytes.buffer, uniform.bytes.byteOffset, uniform.bytes.byteLength);
    expect(view.getUint32(16, true)).toBe(1);
    expect(view.getUint32(36, true)).toBe(1);
    expect(view.getUint32(40, true)).toBe(1);
    // light toward -x: an x-major sweep walking from the last column
    expect(view.getUint32(64 + 4, true)).toBe(1);
    expect(view.getUint32(64 + 8, true)).toBe(0);
  });
});

describe("ShadowPass — allocations", () => {
  it("allocates uniform, output, bit planes and packed pairs once and reuses them", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const first = pass.dispatch(input);
    expect(first.newAllocations).toBe(4);
    const second = pass.dispatch({ ...input, options: { bias: 1 } });
    expect(second.newAllocations).toBe(0);
    for (const { desc } of mock.created) {
      expect(desc.usage & 0x1).toBe(0); // never MAP_READ
    }
    const output = mock.created.find((c) => c.desc.label === "ukibori-outVisibility")!;
    expect(output.desc.usage).toBe(SHADOW_PASS_OUTPUT_USAGE);
    expect(output.desc.size).toBe(100 * 80 * 4);
  });

  it("exposes a stable snapshot and throws before the first dispatch and after dispose", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(() => pass.getSnapshot()).toThrow(/no dispatch/);
    pass.dispatch(input);
    const snap = pass.getSnapshot();
    expect(snap.width).toBe(100);
    expect(snap.outputWidth).toBe(100);
    expect(snap.output.byteLength).toBe(100 * 80 * 4);
    expect(lightingVisibilityBindingFromShadowPass(snap).buffer).toBe(snap.output.buffer);
    expect(presentationVisibilityBindingFromShadowPass(snap).buffer).toBe(snap.output.buffer);
    pass.dispose();
    expect(() => pass.getSnapshot()).toThrow(/no dispatch/);
    expect(mock.created.every((c) => c.buffer.destroyed)).toBe(true);
  });

  it("rejects unsupported workgroup sizes before any device call", () => {
    const mock = new MockDevice({ maxComputeWorkgroupSizeX: 32, maxComputeInvocationsPerWorkgroup: 32 });
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(() => pass.dispatch(input)).toThrow(/exceeds device limits/);
    expect(mock.created).toHaveLength(0);
  });
});

describe("ShadowPass shader — sweep contract", () => {
  it("declares the documented bindings of every entry point", () => {
    expect(SHADOW_SWEEP_WGSL).toContain("@group(0) @binding(0) var<uniform> params: ShadowPassParams;");
    expect(SHADOW_SWEEP_WGSL).toContain("@group(0) @binding(1) var<storage, read> fields: array<vec2<f32>>;");
    expect(SHADOW_SWEEP_WGSL).toContain("@group(0) @binding(2) var<storage, read_write> planes: array<u32>;");
    expect(SHADOW_FINALIZE_WGSL).toContain("@group(0) @binding(1) var<storage, read> planes: array<u32>;");
    expect(SHADOW_FINALIZE_WGSL).toContain("@group(0) @binding(2) var<storage, read> objectId: array<u32>;");
    expect(SHADOW_FINALIZE_WGSL).toContain("@group(0) @binding(3) var<storage, read> surfaces: array<SurfaceRecord>;");
    expect(SHADOW_FINALIZE_WGSL).toContain("@group(0) @binding(4) var<storage, read_write> outVisibility: array<f32>;");
    expect(SHADOW_PACK_WGSL).toContain("@group(0) @binding(3) var<storage, read_write> fields: array<vec2<f32>>;");
    // no atomics: every plane word has one writer
    expect(SHADOW_SWEEP_WGSL).not.toContain("atomic");
    expect(SHADOW_FINALIZE_WGSL).not.toContain("atomic");
  });

  it("pins the strict comparison, the receiver rules and the integer line geometry", () => {
    expect(SHADOW_SWEEP_WGSL).toContain("quantizedCoverage(run0 - (vec4<f32>(threshold) + kd0 * jf))");
    expect(SHADOW_SWEEP_WGSL).toContain("p = select(0.0, 1.0, m.x > 0.0);");
    expect(SHADOW_SWEEP_WGSL).toContain("let num = slopeFixed * i32(a) + SLOPE_HALF;");
    expect(SHADOW_FINALIZE_WGSL).toContain("receives = (surfaces[owner].flags & FLAG_RECEIVES_SHADOW) != 0u;");
    expect(SHADOW_FINALIZE_WGSL).toContain("if (receives && params.hasCasters != 0u) {");
    expect(SHADOW_STEPS_PER_WORD).toBe(4);
    expect(SHADOW_PARAMS_BYTE_LENGTH).toBe(64 + 16 * SHADOW_SWEEP_RECORD_BYTES);
  });
});

describe("ShadowPass — direct input-buffer identity and provenance", () => {
  it("rejects a stale/foreign height binding before any device call", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const stale = { ...input, height: { ...input.height, width: input.height.width - 1 } };
    expect(() => pass.dispatch(stale)).toThrow(/height binding extent/);
    expect(mock.created).toHaveLength(0); // rejected before any shadow allocation
  });

  it("rejects casterHeight/objectId bindings that disagree with the height binding", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(() =>
      pass.dispatch({ ...input, casterHeight: { ...input.casterHeight, format: "u32" } }),
    ).toThrow(/casterHeight binding format .* != f32/);
    expect(() =>
      pass.dispatch({ ...input, objectId: { ...input.objectId, format: "f32" } }),
    ).toThrow(/objectId binding format .* != u32/);
    expect(() =>
      pass.dispatch({
        ...input,
        height: { ...input.height, byteLength: input.height.byteLength - 4 },
      }),
    ).toThrow(/height binding byteLength/);
    expect(() =>
      pass.dispatch({
        ...input,
        height: { ...input.height, usage: GPU_USAGE_STORAGE | 0x4 },
      }),
    ).not.toThrow(); // COPY_SRC alone still includes STORAGE
    expect(() =>
      pass.dispatch({ ...input, objectId: { ...input.objectId, usage: 0x8 } }),
    ).toThrow(/objectId binding usage 0x8 lacks STORAGE/);
  });

  it("rejects bindings whose provenance does not match the dispatched scene", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    // a DIFFERENT scene (different geometry bytes): the retained height
    // fields are genuinely stale and must be rejected
    const other = createScene({
      ...shadowScene(),
      surfaces: [
        { ...shadowScene().surfaces[0]! },
        { ...shadowScene().surfaces[1]!, elevation: 9 },
      ],
    });
    const otherEncoded = encodeScene(other, 1);
    const otherUploader = new SceneUploader(new MockDevice());
    otherUploader.upload(otherEncoded);
    expect(() =>
      pass.dispatch({
        scene: otherEncoded,
        bindings: otherUploader.getBindings(),
        height: input.height,
        casterHeight: input.casterHeight,
        objectId: input.objectId,
      }),
    ).toThrow(/height field provenance does not match/);
    expect(mock.created).toHaveLength(0);
  });

  it("rejects retained height fields when the geometry bytes changed", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const moved = createScene({
      ...shadowScene(),
      surfaces: [
        { ...shadowScene().surfaces[0]! },
        { ...shadowScene().surfaces[1]!, position: { x: 40, y: 40 } },
      ],
    });
    const movedEncoded = encodeScene(moved, 1);
    const movedUploader = new SceneUploader(new MockDevice());
    movedUploader.upload(movedEncoded);
    // even with the NEW bindings, the retained fields are stale: the exact
    // height-dependent sections differ, so the reuse must be rejected
    expect(() =>
      pass.dispatch({
        scene: movedEncoded,
        bindings: movedUploader.getBindings(),
        height: input.height,
        casterHeight: input.casterHeight,
        objectId: input.objectId,
      }),
    ).toThrow(/height field provenance does not match/);
    expect(mock.created).toHaveLength(0);
  });

  it("rejects a foreign #25 snapshot before any device call", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    // a snapshot of a DIFFERENT encoded scene (same logical content, a
    // different bytes object): the provenance identity differs even though
    // every structural check (extent/bytes/format/usage) would pass
    const other = encodeScene(shadowScene(), 1);
    const foreignProvenance = Object.freeze({
      sceneBytes: other.bytes,
      width: 100,
      height: 80,
      dpr: 1,
    });
    expect(() => pass.dispatch({
      ...input,
      height: { ...input.height, provenance: foreignProvenance },
      casterHeight: { ...input.casterHeight, provenance: foreignProvenance },
      objectId: { ...input.objectId, provenance: foreignProvenance },
    })).toThrow(/height field provenance does not match/);
    expect(mock.created).toHaveLength(0);
  });

  it("rejects fields mixed across two HeightPass dispatches of the exact same scene", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    // Re-dispatch the exact same EncodedScene and uploader bindings. The
    // sceneBytes reference, extent and formats all match, but the successful
    // execution has a distinct provenance token.
    const secondHeightPass = new HeightPass(heightSetup());
    secondHeightPass.dispatch(input.scene, input.bindings);
    const second = shadowHeightBindingsFromHeightPass(secondHeightPass.getSnapshot());
    expect(second.height.provenance.sceneBytes).toBe(input.scene.bytes);
    expect(second.height.provenance).not.toBe(input.height.provenance);

    expect(() => pass.dispatch({ ...input, casterHeight: second.casterHeight })).toThrow(
      /mixed HeightPass provenance/,
    );
    expect(() => pass.dispatch({ ...input, objectId: second.objectId })).toThrow(
      /mixed HeightPass provenance/,
    );
    expect(mock.created).toHaveLength(0);
  });

  it("rejects a mismatched surfaces section before any device call", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const bad = {
      ...input.bindings,
      surfaces: { ...input.bindings.surfaces, byteLength: input.bindings.surfaces.byteLength - 128 },
    } as SceneBindings;
    expect(() => pass.dispatch({ ...input, bindings: bad })).toThrow(
      /scene surfaces binding byteLength/,
    );
    const badTotal = { ...input.bindings, sceneByteLength: input.bindings.sceneByteLength + 8 };
    expect(() => pass.dispatch({ ...input, bindings: badTotal })).toThrow(/sceneByteLength/);
    expect(mock.created).toHaveLength(0);
  });
});

describe("ShadowPass — pre-device rejection", () => {
  it("rejects malformed encoded scenes before any device call", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const bad = { ...input, scene: { bytes: input.scene.bytes.slice(0, 64) } };
    expect(() => pass.dispatch(bad)).toThrow(/encoded scene too short/);
    expect(mock.created).toHaveLength(0); // rejected before ANY shadow allocation
  });

  it("rejects a render texel count above u32 before any device call", () => {
    const { mock } = setup();
    // the height pass cannot be used for this scene (its own u32 check would
    // reject first), so the input is built manually with structurally valid
    // bindings of the huge extent
    const huge = createScene({ width: 70000, height: 70000, surfaces: [] });
    const encoded = encodeScene(huge, 1);
    const uploader = new SceneUploader(new MockDevice());
    uploader.upload(encoded);
    const provenance = Object.freeze({
      sceneBytes: encoded.bytes,
      width: 70000,
      height: 70000,
      dpr: 1,
    });
    const field = (format: "f32" | "u32") => ({
      buffer: new MockBuffer(4 * 70000 * 70000, GPU_USAGE_STORAGE | 0x4 | 0x8),
      byteLength: 4 * 70000 * 70000,
      format,
      usage: GPU_USAGE_STORAGE | 0x4 | 0x8,
      width: 70000,
      height: 70000,
      provenance,
    });
    const pass = new ShadowPass(mock);
    expect(() =>
      pass.dispatch({
        scene: encoded,
        bindings: uploader.getBindings(),
        height: field("f32"),
        casterHeight: field("f32"),
        objectId: field("u32"),
      }),
    ).toThrow(/render texel count 70000x70000 exceeds u32/);
    expect(mock.created).toHaveLength(0);
  });

  it("rejects every oversized scalar-field binding range before creating buffers", () => {
    const mock = new MockDevice({ maxStorageBufferBindingSize: 4096, maxBufferSize: 4096 });
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene()); // output needs 32000 bytes
    const pass = new ShadowPass(mock);
    let message = "";
    try {
      pass.dispatch(input);
    } catch (error) {
      message = String(error);
    }
    expect(message).toContain("maxStorageBufferBindingSize 4096");
    expect(message).toContain("height input 32000 bytes");
    expect(message).toContain("casterHeight input 32000 bytes");
    expect(message).toContain("objectId input 32000 bytes");
    expect(message).toContain("shadow output 32000 bytes");
    expect(mock.created).toHaveLength(0);
  });

  it("rejects an oversized surfaces binding range before creating buffers", () => {
    const mock = new MockDevice({ maxStorageBufferBindingSize: 200 });
    const source = shadowScene();
    const tiny = createScene({
      width: 1,
      height: 1,
      surfaces: source.surfaces,
      light: source.light,
      materials: source.materials,
    });
    const { input } = dispatchHeightAndInput(heightSetup(), tiny);
    const pass = new ShadowPass(mock);
    expect(() => pass.dispatch(input)).toThrow(/surfaces input 256 bytes/);
    expect(mock.created).toHaveLength(0);
  });

  it("rejects a casterHeight with a mismatched buffer size", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const small = {
      ...input,
      casterHeight: {
        ...input.casterHeight,
        buffer: { ...input.casterHeight.buffer, size: 64 },
      } as unknown as typeof input.casterHeight,
    };
    expect(() => pass.dispatch(small)).toThrow(/casterHeight buffer size 64 < required/);
  });
});

// ---------------------------------------------------------------------------
// Shader/layout contract assertions. These PIN the WGSL against the host
// layout and the #17/#18 CPU shadow semantics. They are string-level checks
// only — numeric parity is the real-GPU browser test, never a mock claim.
// ---------------------------------------------------------------------------

describe("shadowHeightBindingsFromHeightPass — narrow binding view of the #25 snapshot", () => {
  it("binds the exact output buffers with the snapshot extent", () => {
    const { mock } = setup();
    const encoded = encodeScene(shadowScene(), 1);
    const uploader = new SceneUploader(mock);
    uploader.upload(encoded);
    const heightPass = new HeightPass(mock);
    heightPass.dispatch(encoded, uploader.getBindings());
    const snapshot = heightPass.getSnapshot();
    const bindings = shadowHeightBindingsFromHeightPass(snapshot);
    expect(bindings.height.buffer).toBe(snapshot.outputs.height.buffer);
    expect(bindings.casterHeight.buffer).toBe(snapshot.outputs.casterHeight.buffer);
    expect(bindings.objectId.buffer).toBe(snapshot.outputs.objectId.buffer);
    for (const binding of [bindings.height, bindings.casterHeight, bindings.objectId]) {
      expect(binding.width).toBe(100);
      expect(binding.height).toBe(80);
      expect(binding.byteLength).toBe(100 * 80 * 4);
      expect(binding.usage).toBe(snapshot.outputs.height.usage);
    }
    expect(bindings.height.format).toBe("f32");
    expect(bindings.casterHeight.format).toBe("f32");
    expect(bindings.objectId.format).toBe("u32");
    // the caster-height output is a fifth independent allocation
    expect(bindings.casterHeight.buffer).not.toBe(bindings.height.buffer);
  });
});

describe("HeightPass — caster-height output on the orchestration path", () => {
  it("exposes casterHeight as a fifth tightly packed f32 output", () => {
    const { mock } = setup();
    // one height pass runs the two compose passes (owners, attributes) over the scene
    const encoded = encodeScene(shadowScene(), 1);
    const uploader = new SceneUploader(mock);
    uploader.upload(encoded);
    const pass = new HeightPass(mock);
    const stats = pass.dispatch(encoded, uploader.getBindings());
    expect(stats.composePasses).toBe(2);
    const outputs = pass.getOutputs();
    expect(outputs.casterHeight.format).toBe("f32");
    expect(outputs.casterHeight.byteLength).toBe(100 * 80 * 4);
    expect(outputs.casterHeight.usage).toBe(0x80 | 0x4 | 0x8);
    expect(outputs.casterHeight.buffer).not.toBe(outputs.height.buffer);
    // the shadow pass consumes the whole snapshot directly through the
    // public helper, with the provenance tied to the same encoded scene
    const snapshot = pass.getSnapshot();
    expect(snapshot.provenance.sceneBytes).toBe(encoded.bytes);
    const shadowInputs = shadowHeightBindingsFromHeightPass(snapshot);
    const shadowPass = new ShadowPass(mock);
    shadowPass.dispatch({
      scene: encoded,
      bindings: uploader.getBindings(),
      ...shadowInputs,
    });
    expect(shadowPass.getSnapshot().lastDispatch.casterSurfaceCount).toBe(1);
  });
});

import { describe, expect, it } from "vitest";
import { createScene } from "../scene";
import type { Scene } from "../scene";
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
  MAX_SHADOW_STEP_COUNT,
  SHADOW_OUTPUT_BYTES_PER_TEXEL,
  SHADOW_PARAMS_BYTE_LENGTH,
  SHADOW_PASS_WGSL,
  SHADOW_TILE_MAX_WGSL,
  SHADOW_TILE_PAD,
  SHADOW_TILE_SIZE,
  SHADOW_TILE_WORKGROUP_SIZE,
  SHADOW_WORKGROUP_SIZE,
  shadowTileCount,
} from "./shadow-pass-wgsl";
import {
  SHADOW_PASS_OUTPUT_USAGE,
  ShadowPass,
  sanitizeShadowOptions,
  shadowHeightBindingsFromHeightPass,
} from "./shadow-pass";
import type { ShadowPassInput } from "./shadow-pass";
import { GPU_USAGE_STORAGE } from "./layout";
import { computeSoftSampleDirections } from "../shadow-sampling";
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
  const ctx = { sceneDiagonal: Math.hypot(16, 16), lightXYLength: 0.5 };

  it("uses #17-compatible defaults", () => {
    const opts = sanitizeShadowOptions({}, ctx);
    expect(opts.stepSize).toBe(0.5);
    expect(opts.bias).toBe(Math.fround(0.5));
    expect(opts.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
    // near-vertical light: no horizontal travel -> scene diagonal cap
    const vertical = sanitizeShadowOptions({}, { ...ctx, lightXYLength: 0 });
    expect(vertical.maxDistance).toBe(Math.fround(Math.hypot(16, 16)));
  });

  it("f32-packs the default/fallback maxDistance so snapshot, uniform and stepCount agree", () => {
    // the DEFAULT maxDistance (diagonal / |L.xy|) is an f64 value that must
    // be f32-packed BEFORE any consumer derives the step count: the
    // snapshot option, the packed uniform f32 and floor(maxDistance/step)
    // must all use the SAME f32 value
    const opts = sanitizeShadowOptions({}, { sceneDiagonal: 1 / 3, lightXYLength: 1 });
    expect(opts.maxDistance).toBe(Math.fround(1 / 3));
    expect(opts.maxDistance).not.toBe(1 / 3); // f64 default would leak otherwise
    expect(Math.floor(opts.maxDistance / 0.5)).toBe(Math.floor(Math.fround(1 / 3) / 0.5));
    // same for a fallback after an invalid maxDistance
    const fallback = sanitizeShadowOptions({ maxDistance: NaN }, ctx);
    expect(fallback.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
  });

  it("rounds representable values to f32 and packs them unchanged", () => {
    const opts = sanitizeShadowOptions({ stepSize: 0.25, bias: 0.1, maxDistance: 8 }, ctx);
    expect(opts.stepSize).toBe(0.25);
    expect(opts.bias).toBe(Math.fround(0.1));
    expect(opts.bias).not.toBe(0.1); // f64 differs; the f32 value matches a WGSL uniform
    expect(opts.maxDistance).toBe(8);
  });

  it("falls back on NaN and infinities", () => {
    const opts = sanitizeShadowOptions(
      { stepSize: NaN, bias: Infinity, maxDistance: -Infinity },
      ctx,
    );
    expect(opts.stepSize).toBe(0.5);
    expect(opts.bias).toBe(Math.fround(0.5));
    expect(opts.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
  });

  it("falls back on negative and zero step/maxDistance and negative bias", () => {
    const opts = sanitizeShadowOptions({ stepSize: 0, maxDistance: -1, bias: -0.25 }, ctx);
    expect(opts.stepSize).toBe(0.5);
    expect(opts.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
    expect(opts.bias).toBe(Math.fround(0.5));
  });

  it("falls back when the raw value overflows to a non-finite f32", () => {
    const opts = sanitizeShadowOptions({ stepSize: 1e300, bias: 1e300, maxDistance: 1e300 }, ctx);
    expect(opts.stepSize).toBe(0.5);
    expect(opts.bias).toBe(Math.fround(0.5));
    expect(opts.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
  });

  it("falls back when a positive step underflows to f32 zero", () => {
    // 5e-324 rounds to f32 0: a zero step would never advance t
    const opts = sanitizeShadowOptions({ stepSize: 5e-324 }, ctx);
    expect(opts.stepSize).toBe(0.5);
    // a zero bias is legal (bias only needs to be non-negative)
    const zeroBias = sanitizeShadowOptions({ bias: 5e-324 }, ctx);
    expect(zeroBias.bias).toBe(0);
  });

  it("falls a step that would require more than the termination cap back to 0.5", () => {
    // f32-positive but subnormal step: floor(8 / 9.8e-41) dwarfs the cap
    const opts = sanitizeShadowOptions({ stepSize: 1e-40, maxDistance: 8 }, ctx);
    expect(opts.stepSize).toBe(0.5);
  });

  it("falls a maxDistance that exceeds the cap back to the scene default", () => {
    // 1e30 / 0.5 is far above the cap, even with the default step
    const opts = sanitizeShadowOptions({ maxDistance: 1e30 }, ctx);
    expect(opts.maxDistance).toBe(Math.fround(Math.hypot(16, 16) / 0.5));
  });

  it("keeps a valid large-but-capped custom pair", () => {
    const opts = sanitizeShadowOptions({ stepSize: 1, maxDistance: 1 << 20 }, ctx);
    expect(opts.stepSize).toBe(1);
    expect(opts.maxDistance).toBe(1 << 20);
  });
});

describe("ShadowPass — pipeline caching and explicit layouts", () => {
  it("creates the shader module, layout and pipeline once and reuses them", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    // march + caster tile-bound build
    expect(mock.shaderModules).toHaveLength(2);
    expect(mock.shaderModules[0]).toBe(SHADOW_PASS_WGSL);
    expect(mock.shaderModules[1]).toBe(SHADOW_TILE_MAX_WGSL);
    expect(mock.bindGroupLayouts).toHaveLength(2);
    expect(mock.pipelineLayouts).toHaveLength(2);
    expect(mock.pipelines).toHaveLength(2);

    pass.dispatch(input);
    pass.dispatch({ ...input, options: { bias: 1 } });
    expect(mock.shaderModules).toHaveLength(2); // cached, no recompile
    expect(mock.bindGroupLayouts).toHaveLength(2);
    expect(mock.pipelineLayouts).toHaveLength(2);
    expect(mock.pipelines).toHaveLength(2);
  });

  it("uses an explicit pipeline layout (never layout: 'auto')", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    expect(mock.pipelines[0].layout).toBe(mock.pipelineLayouts[0].layout);
    expect(mock.pipelineLayouts[0].bindGroupLayouts[0]).toBe(mock.bindGroupLayouts[0].layout);
    expect(mock.pipelines[1].layout).toBe(mock.pipelineLayouts[1].layout);
    expect(mock.pipelineLayouts[1].bindGroupLayouts[0]).toBe(mock.bindGroupLayouts[1].layout);
  });

  it("pins the bind group layout entries with shader-derived minimum sizes", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const entries = mock.bindGroupLayouts[0].entries;
    expect(entries).toHaveLength(7);
    expect(entries[0]).toMatchObject({
      binding: 0,
      visibility: COMPUTE_STAGE_VISIBILITY,
      buffer: { type: "uniform", hasDynamicOffset: false, minBindingSize: SHADOW_PARAMS_BYTE_LENGTH },
    });
    for (let b = 1; b <= 4; b++) {
      expect(entries[b]).toMatchObject({
        binding: b,
        visibility: COMPUTE_STAGE_VISIBILITY,
        buffer: { type: "read-only-storage", hasDynamicOffset: false },
      });
    }
    expect(entries[4].buffer?.minBindingSize).toBe(SURFACE_STRIDE); // one SurfaceRecord
    expect(entries[5]).toMatchObject({
      binding: 5,
      visibility: COMPUTE_STAGE_VISIBILITY,
      buffer: { type: "storage", hasDynamicOffset: false, minBindingSize: SHADOW_OUTPUT_BYTES_PER_TEXEL },
    });
    expect(entries[6]).toMatchObject({
      binding: 6,
      visibility: COMPUTE_STAGE_VISIBILITY,
      buffer: { type: "read-only-storage", hasDynamicOffset: false, minBindingSize: 4 },
    });
    // storage budget: 5 read-only + 1 output = 6 stage bindings (the
    // uniform does not count toward the per-stage storage limit)
    expect(COUNT_STORAGE(entries)).toBe(6);
    // the caster tile-bound build: uniform + caster field + tile bounds
    const tileEntries = mock.bindGroupLayouts[1].entries;
    expect(tileEntries).toHaveLength(3);
    expect(tileEntries[0]).toMatchObject({
      binding: 0,
      buffer: { type: "uniform", minBindingSize: SHADOW_PARAMS_BYTE_LENGTH },
    });
    expect(tileEntries[1]).toMatchObject({ binding: 1, buffer: { type: "read-only-storage", minBindingSize: 4 } });
    expect(tileEntries[2]).toMatchObject({ binding: 2, buffer: { type: "storage", minBindingSize: 4 } });
    expect(COUNT_STORAGE(tileEntries)).toBe(2);
  });
});

describe("ShadowPass — direct input-buffer identity and provenance", () => {
  it("binds the exact #25 height/casterHeight/objectId buffers and the uploaded surfaces", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const group = mock.bindGroups[0];
    expect(group.entries).toHaveLength(7);
    expect(group.entries[1].resource.buffer).toBe(input.height.buffer);
    expect(group.entries[2].resource.buffer).toBe(input.casterHeight.buffer);
    expect(group.entries[3].resource.buffer).toBe(input.objectId.buffer);
    expect(group.entries[4].resource.buffer).toBe(input.bindings.surfaces.buffer);
    expect(group.entries[5].resource.buffer.size).toBeGreaterThanOrEqual(100 * 80 * 4);
    expect(group.entries.map((entry) => entry.resource.size)).toEqual([
      SHADOW_PARAMS_BYTE_LENGTH,
      100 * 80 * 4,
      100 * 80 * 4,
      100 * 80 * 4,
      2 * SURFACE_STRIDE,
      100 * 80 * 4,
      shadowTileCount(100) * shadowTileCount(80) * 4,
    ]);
    // the pass owns exactly three allocations (uniform + output + caster tile
    // bounds); no copies of the input fields exist anywhere
    expect(pass.getSnapshot().output.buffer).toBe(group.entries[5].resource.buffer);
    // the tile build binds the same uniform, the exact caster field and the
    // same tile-bound allocation the march reads
    const tileGroup = mock.bindGroups[1];
    expect(tileGroup.layout).toBe(mock.bindGroupLayouts[1].layout);
    expect(tileGroup.entries[0].resource.buffer).toBe(group.entries[0].resource.buffer);
    expect(tileGroup.entries[1].resource.buffer).toBe(input.casterHeight.buffer);
    expect(tileGroup.entries[2].resource.buffer).toBe(group.entries[6].resource.buffer);
    expect(tileGroup.entries.map((entry) => entry.resource.size)).toEqual([
      SHADOW_PARAMS_BYTE_LENGTH,
      100 * 80 * 4,
      shadowTileCount(100) * shadowTileCount(80) * 4,
    ]);
  });

  it("binds a one-record surfaces range for an empty logical scene section", () => {
    const { mock } = setup();
    const empty = createScene({ width: 1, height: 1, surfaces: [] });
    const { input } = dispatchHeightAndInput(heightSetup(), empty);
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    expect(input.bindings.surfaces.byteLength).toBe(0);
    expect(mock.bindGroups[0].entries[4].resource.size).toBe(SURFACE_STRIDE);
  });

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

  it("combines retained height fields with a freshly uploaded light-only scene", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    // A light-only change re-uploads the scene bytes but keeps the height/
    // casterHeight/objectId fields: their exact height-dependent inputs
    // (geometry header, surfaces, masks, mask pixels, material flags) are
    // unchanged, so the retained fields are reusable with the new light.
    const lighter = createScene({
      ...shadowScene(),
      light: { direction: { x: 0, y: 0, z: 1 }, intensity: 1 },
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
    // the pass's own snapshot still carries the retained provenance token
    expect(pass.getSnapshot().provenance).toBe(input.height.provenance);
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

describe("ShadowPass — uniform packing and caster info", () => {
  it("packs the uniform little-endian at the pinned offsets", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    expect(mock.writes).toHaveLength(1); // only the params uniform
    const write = mock.writes[0];
    expect(write.bytes.byteLength).toBe(SHADOW_PARAMS_BYTE_LENGTH);
    const view = new DataView(write.bytes.buffer);
    expect(view.getFloat32(0, true)).toBe(1); // dpr
    expect(view.getUint32(4, true)).toBe(0); // pad
    expect(view.getFloat32(16, true)).toBe(Math.fround(-0.70710678)); // lx
    expect(view.getFloat32(20, true)).toBe(0); // ly
    expect(view.getFloat32(24, true)).toBe(Math.fround(0.70710678)); // lz
    expect(view.getFloat32(32, true)).toBe(0.5); // stepSize
    expect(view.getFloat32(36, true)).toBe(Math.fround(0.5)); // bias
    // the host derives the default maxDistance from the F32-packed light
    // direction (encoder-rounded), exactly like the shader's uniform
    const expectedMax =
      Math.hypot(100, 80) / Math.hypot(Math.fround(-0.70710678), Math.fround(0));
    expect(view.getFloat32(40, true)).toBe(Math.fround(expectedMax)); // maxDistance
    expect(view.getFloat32(44, true)).toBe(4); // maxCasterHeight (button top)
    expect(view.getUint32(48, true)).toBe(100); // width
    expect(view.getUint32(52, true)).toBe(80); // height
    expect(view.getUint32(56, true)).toBe(SHADOW_WORKGROUP_SIZE);
    expect(view.getUint32(60, true)).toBe(2); // surfaceCount
    expect(view.getUint32(64, true)).toBe(Math.floor(expectedMax / 0.5)); // stepCount
    expect(view.getUint32(68, true)).toBe(1); // hasCasters
    expect(view.getUint32(72, true)).toBe(0); // pad
    expect(view.getUint32(76, true)).toBe(0); // pad
  });

  it("keeps the packed uniform, the snapshot options and stepCount on the same f32 value", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input); // stable defaults (maxDistance falls back to the f32-packed default)
    const write = mock.writes[0];
    const view = new DataView(write.bytes.buffer);
    const snapshot = pass.getSnapshot();
    // the uniform f32, the reported effective option and the derived step
    // count all agree on the f32-packed default
    expect(view.getFloat32(40, true)).toBe(snapshot.options.maxDistance);
    expect(view.getFloat32(40, true)).toBe(
      Math.fround(Math.hypot(100, 80) / Math.hypot(Math.fround(-0.70710678), 0)),
    );
    expect(view.getUint32(64, true)).toBe(Math.floor(snapshot.options.maxDistance / 0.5));
    expect(snapshot.lastDispatch.stepCount).toBe(view.getUint32(64, true));
  });

  it("packs the #41 area-light state: radius, sample count, shared cone directions", () => {
    const { mock } = setup();
    const radius = Math.fround(0.2);
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(radius));
    const pass = new ShadowPass(mock);
    pass.dispatch({ ...input, options: { samples: 8 } });
    const write = mock.writes.at(-1)!;
    const view = new DataView(write.bytes.buffer, write.dstByteOffset);
    // scalar state
    expect(view.getFloat32(80, true)).toBe(radius);
    expect(view.getUint32(84, true)).toBe(8);
    // the packed directions are EXACTLY the CPU oracle's array (same
    // host-side f32 computation) so both backends march identical rays
    const header = parseHeader(input.scene.bytes);
    const expectedDirs = computeSoftSampleDirections(header.lightDirection, radius, 8);
    const casterBounds = [30, 30, 50, 50];
    for (let i = 0; i < 8; i++) {
      expect(view.getFloat32(96 + i * 16, true)).toBe(expectedDirs[i * 3]);
      expect(view.getFloat32(96 + i * 16 + 4, true)).toBe(expectedDirs[i * 3 + 1]);
      expect(view.getFloat32(96 + i * 16 + 8, true)).toBe(expectedDirs[i * 3 + 2]);
      expect(view.getFloat32(96 + i * 16 + 12, true)).toBe(
        i < casterBounds.length ? casterBounds[i] : 0,
      ); // vec4 w: caster AABB metadata in entries 0..3
    }
    // unused capacity is zero-filled
    expect(view.getFloat32(96 + 8 * 16, true)).toBe(0);

    // hard scene: degenerate cone -> sampleCount 1 and zero-filled directions
    const hardMock = setup().mock;
    const hardPass = new ShadowPass(hardMock);
    hardPass.dispatch({ ...dispatchHeightAndInput(heightSetup(), shadowScene()).input });
    const hardView = new DataView(hardMock.writes[0].bytes.buffer);
    expect(hardView.getFloat32(80, true)).toBe(0);
    expect(hardView.getUint32(84, true)).toBe(1);
    expect(hardView.getFloat32(96, true)).toBe(0);
    expect(hardView.getFloat32(108, true)).toBe(30); // caster AABB minX
    expect(hardView.getFloat32(124, true)).toBe(30); // caster AABB minY
    expect(hardView.getFloat32(140, true)).toBe(50); // caster AABB maxX
    expect(hardView.getFloat32(156, true)).toBe(50); // caster AABB maxY
  });

  it("reports effective options and caster counters in the snapshot", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch({ ...input, options: { stepSize: 0.25, bias: 0.1, maxDistance: 12 } });
    const snapshot = pass.getSnapshot();
      expect(snapshot.options).toEqual({ stepSize: 0.25, bias: Math.fround(0.1), maxDistance: 12, samples: 4, resolution: "half" });
    expect(snapshot.lastDispatch).toMatchObject({
      renderWidth: 100,
      renderHeight: 80,
      workgroupCountX: Math.ceil(8000 / SHADOW_WORKGROUP_SIZE),
      stepCount: 48, // floor(12 / 0.25)
      surfaceCount: 2,
      casterSurfaceCount: 1,
      maxCasterHeight: 4,
      hasCasters: true,
    });
    expect(snapshot.width).toBe(100);
    expect(snapshot.height).toBe(80);
    expect(snapshot.dpr).toBe(1);
    expect(snapshot.workgroupSize).toBe(SHADOW_WORKGROUP_SIZE);
  });

  it("reports no casters when every surface has castsShadow = false", () => {
    const { mock } = setup();
    const scene = createScene({
      width: 20,
      height: 20,
      surfaces: [
        {
          id: "ghost",
          position: { x: 3, y: 3 },
          size: { x: 10, y: 10 },
          elevation: 4,
          thickness: 1,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: true,
        },
      ],
    });
    const { input } = dispatchHeightAndInput(heightSetup(), scene);
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const snapshot = pass.getSnapshot();
    expect(snapshot.lastDispatch.hasCasters).toBe(false);
    expect(snapshot.lastDispatch.casterSurfaceCount).toBe(0);
    expect(snapshot.lastDispatch.maxCasterHeight).toBe(0);
    const view = new DataView(mock.writes[0].bytes.buffer);
    expect(view.getFloat32(108, true)).toBe(0);
    expect(view.getFloat32(124, true)).toBe(0);
    expect(view.getFloat32(140, true)).toBe(0);
    expect(view.getFloat32(156, true)).toBe(0);
  });
});

describe("ShadowPass — command order and dispatch dims", () => {
  it("records pipeline, bind group, ceil-division dispatch and end in order, then submits", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(), 1.5); // 150x120 = 18000 texels
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const encoder = mock.encoders[0];
    expect(encoder.passes).toHaveLength(1);
    const compute = encoder.passes[0];
    expect(compute.calls.pipeline).toBe(mock.pipelines[0].pipeline);
    // the caster tile-bound build runs first in the SAME pass, then the march
    const tileWorkgroups = Math.ceil((shadowTileCount(150) * shadowTileCount(120)) / SHADOW_TILE_WORKGROUP_SIZE);
    expect(compute.calls.bindGroups.map((entry) => entry.bindGroup)).toEqual([
      mock.bindGroups[1].bindGroup,
      mock.bindGroups[0].bindGroup,
    ]);
    expect(compute.log).toEqual([
      "setPipeline",
      "setBindGroup(0)",
      `dispatch(${tileWorkgroups})`,
      "setPipeline",
      "setBindGroup(0)",
      `dispatch(${Math.ceil(18000 / SHADOW_WORKGROUP_SIZE)})`,
      "end",
    ]);
    // one invocation per render texel: ceil division of the texel count
    expect(compute.calls.dispatch[1]).toEqual({
      x: Math.ceil(18000 / SHADOW_WORKGROUP_SIZE),
      y: 1,
      z: 1,
    });
    expect(pass.getSnapshot().lastDispatch.workgroupCountX).toBe(Math.ceil(18000 / SHADOW_WORKGROUP_SIZE));
    expect(encoder.finished).toBe(true);
    expect(mock.submits).toHaveLength(1);
    expect(mock.submits[0]).toHaveLength(1);
  });

  it("updating options rewrites the uniform and redispatches without new allocations", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const first = pass.dispatch(input);
    expect(first.newAllocations).toBe(3); // uniform + output + caster tile bounds
    const second = pass.dispatch({ ...input, options: { stepSize: 1, bias: 0, maxDistance: 20 } });
    expect(second.newAllocations).toBe(0);
    expect(mock.writes).toHaveLength(2);
    expect(mock.encoders).toHaveLength(2);
    const view = new DataView(mock.writes[1].bytes.buffer);
    expect(view.getFloat32(32, true)).toBe(1); // new stepSize
    expect(view.getFloat32(36, true)).toBe(0); // new bias
    expect(view.getFloat32(40, true)).toBe(20); // new maxDistance
    expect(view.getUint32(64, true)).toBe(20); // new stepCount
      expect(pass.getSnapshot().options).toEqual({ stepSize: 1, bias: 0, maxDistance: 20, samples: 4, resolution: "half" });
  });

  it("never maps or reads back during normal dispatch (no readback surface)", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const queue = mock.queue as unknown as Record<string, unknown>;
    expect(queue.mapAsync).toBeUndefined();
    expect(queue.copyBufferToBuffer).toBeUndefined();
    for (const { buffer } of mock.created) {
      const b = buffer as unknown as Record<string, unknown>;
      expect(b.mapAsync).toBeUndefined();
      expect(b.getMappedRange).toBeUndefined();
    }
  });
});

describe("ShadowPass — allocation reuse, snapshot and disposal", () => {
  it("allocates uniform + output + caster tile bounds on the first dispatch and reuses them", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    const first = pass.dispatch(input);
    expect(first.newAllocations).toBe(3);
    expect(first.allocationCount).toBe(3);
    expect(mock.created).toHaveLength(3); // uniform + output + tile bounds only
    const shadowBuffers = mock.created.map((c) => c.buffer);
    const second = pass.dispatch(input);
    expect(second.newAllocations).toBe(0);
    expect(mock.created.map((c) => c.buffer)).toEqual(shadowBuffers);
  });

  it("grows the output when the render extent grows and disposes the old one", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene()); // 100x80
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const wide = createScene({ width: 300, height: 200, surfaces: [] });
    const wideInput = dispatchHeightAndInput(heightSetup(), wide).input;
    const grown = pass.dispatch(wideInput);
    expect(grown.newAllocations).toBe(2); // the output and the tile bounds grow
    expect(mock.created.some((c) => c.buffer.destroyed)).toBe(true);
    // back to a smaller extent: nothing shrinks
    const again = pass.dispatch(input);
    expect(again.newAllocations).toBe(0);
  });

  it("uses the documented usage flags and never MAP_READ", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const byLabel = new Map(mock.created.map((c) => [c.desc.label ?? "", c.desc.usage]));
    expect(byLabel.get("ukibori-uniform")).toBe(0x40 | 0x8); // UNIFORM | COPY_DST
    expect(byLabel.get("ukibori-outVisibility")).toBe(SHADOW_PASS_OUTPUT_USAGE);
    expect(byLabel.get("ukibori-casterTileMax")).toBe(GPU_USAGE_STORAGE | 0x4); // STORAGE | COPY_SRC
    expect(SHADOW_PASS_OUTPUT_USAGE).toBe(0x80 | 0x4 | 0x8); // STORAGE | COPY_SRC | COPY_DST
    for (const { buffer } of mock.created) {
      expect(buffer.usage & 0x1).toBe(0);
    }
  });

  it("exposes a stable snapshot and throws before the first dispatch and after dispose", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(() => pass.getSnapshot()).toThrow(/no dispatch/);
    pass.dispatch(input);
    const snapshot = pass.getSnapshot();
    expect(snapshot.output.byteLength).toBe(100 * 80 * 4);
    expect(snapshot.output.format).toBe("f32");
    expect(snapshot.output.channels).toBe(1);
    expect(snapshot.output.usage).toBe(SHADOW_PASS_OUTPUT_USAGE);
    expect(pass.getSnapshot().output.buffer).toBe(snapshot.output.buffer); // stable
    pass.dispose();
    expect(() => pass.getSnapshot()).toThrow(/no dispatch/);
    pass.dispose(); // idempotent
  });

  it("destroys only its own allocations, never the foreign #25/uploader buffers", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const owned = mock.created.map((c) => c.buffer);
    const foreign = [
      input.height.buffer as MockBuffer,
      input.casterHeight.buffer as MockBuffer,
      input.objectId.buffer as MockBuffer,
      input.bindings.surfaces.buffer as MockBuffer,
    ];
    pass.dispose();
    for (const buffer of owned) {
      expect(buffer.destroyed).toBe(true);
    }
    for (const buffer of foreign) {
      expect(buffer.destroyed).toBe(false);
    }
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

  it("rejects unsupported workgroup sizes before any device call", () => {
    const mock = new MockDevice({ maxComputeWorkgroupSizeX: 32, maxComputeInvocationsPerWorkgroup: 32 });
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene());
    const pass = new ShadowPass(mock);
    expect(() => pass.dispatch(input)).toThrow(/workgroup size 64 exceeds device limits/);
    expect(mock.created).toHaveLength(0);
  });

  it("splits oversized dispatches into band chunks within maxComputeWorkgroupsPerDimension", () => {
    const mock = new MockDevice({ maxComputeWorkgroupsPerDimension: 32 });
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene()); // 8000 texels -> 125 workgroups
    const pass = new ShadowPass(mock);
    // rowsPerChunk = floor(32 * 64 / 100) = 20 -> ceil(2000 / 64) = 32 <= 32
    const stats = pass.dispatch(input);
    expect(stats.submissions).toBe(4);
    expect(mock.encoders).toHaveLength(4);
    mock.encoders.forEach((encoder, index) => {
      expect(encoder.passes).toHaveLength(1);
      // the caster tile bounds are rebuilt once, in the FIRST chunk's pass,
      // before any march chunk reads them
      const dispatches = encoder.passes[0].calls.dispatch;
      expect(dispatches).toHaveLength(index === 0 ? 2 : 1);
      if (index === 0) {
        expect(dispatches[0]).toEqual({
          x: Math.ceil((shadowTileCount(100) * shadowTileCount(80)) / SHADOW_TILE_WORKGROUP_SIZE),
          y: 1,
          z: 1,
        });
      }
      expect(dispatches.at(-1)).toEqual({ x: 32, y: 1, z: 1 });
    });
    expect(pass.getSnapshot().lastDispatch.workgroupCountX).toBe(125); // unchanged total
  });

  it("caps the grid-stride tile-bound build at maxComputeWorkgroupsPerDimension", () => {
    const mock = new MockDevice({ maxComputeWorkgroupsPerDimension: 8 });
    // rows of 400 texels fit one 8-workgroup march chunk; 13 x 63 tiles do not
    const tall = createScene({ ...shadowScene(), width: 400, height: 2000 });
    const { input } = dispatchHeightAndInput(heightSetup(), tall);
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const tiles = shadowTileCount(400) * shadowTileCount(2000);
    expect(Math.ceil(tiles / SHADOW_TILE_WORKGROUP_SIZE)).toBeGreaterThan(8);
    // the first chunk's pass carries the single (capped) build dispatch; the
    // shader strides over every tile with num_workgroups
    expect(mock.encoders[0].passes[0].calls.dispatch[0]).toEqual({ x: 8, y: 1, z: 1 });
    expect(mock.encoders.length).toBeGreaterThan(1); // the march itself is chunked
    const withBuild = mock.encoders.filter((encoder) => encoder.passes[0].calls.dispatch.length === 2);
    expect(withBuild).toEqual([mock.encoders[0]]);
    expect(SHADOW_TILE_MAX_WGSL).toContain("let stride = workgroups.x * SHADOW_TILE_WORKGROUP_SIZE;");
    expect(SHADOW_TILE_MAX_WGSL).toContain("for (var tile = gid.x; tile < tileCount; tile += stride) {");
  });

  it("rebuilds every tile bound on a band (region) dispatch", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene()); // 100x80
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    // a band dispatch follows a fresh (partial) height dispatch: new provenance
    const { input: next } = dispatchHeightAndInput(heightSetup(), shadowScene());
    pass.dispatch({ ...next, region: { y0: 20, y1: 29 } });
    const compute = mock.encoders[1].passes[0];
    // full-frame tile build (never region-limited), then the band march
    expect(compute.calls.dispatch).toEqual([
      { x: Math.ceil((shadowTileCount(100) * shadowTileCount(80)) / SHADOW_TILE_WORKGROUP_SIZE), y: 1, z: 1 },
      { x: Math.ceil((100 * 10) / SHADOW_WORKGROUP_SIZE), y: 1, z: 1 },
    ]);
    // the tile group of THIS dispatch binds the full tile range
    const tileGroups = mock.bindGroups.filter((group) => group.layout === mock.bindGroupLayouts[1].layout);
    expect(tileGroups.at(-1)!.entries[2].resource.size).toBe(shadowTileCount(100) * shadowTileCount(80) * 4);
  });

  it("retains the caster tile bounds while the height field (provenance) is unchanged", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene()); // 100x80
    const pass = new ShadowPass(mock);
    const first = pass.dispatch(input);
    expect(first.tileBoundBuilds).toBe(1);
    // light / option / band changes against the SAME height field reuse them
    const second = pass.dispatch({ ...input, options: { bias: 0.25 } });
    expect(second.tileBoundBuilds).toBe(0);
    const retainedPass = mock.encoders[1].passes[0];
    expect(retainedPass.calls.dispatch).toEqual([
      { x: Math.ceil((100 * 80) / SHADOW_WORKGROUP_SIZE), y: 1, z: 1 },
    ]);
    // a new height dispatch (new provenance) rebuilds them
    const { input: next } = dispatchHeightAndInput(heightSetup(), shadowScene());
    expect(pass.dispatch(next).tileBoundBuilds).toBe(1);
    expect(mock.encoders[2].passes[0].calls.dispatch).toHaveLength(2);
    // discardRetained forces a rebuild against the same height field
    pass.discardRetained();
    expect(pass.dispatch(next).tileBoundBuilds).toBe(1);
  });

  it("rejects a scene so large even the stable defaults exceed the step cap", () => {
    const { mock } = setup();
    // 4.29e9 x 1 texels is a legal u32 texel count with a diagonal of
    // ~4.29e9 scene units: floor(diagonal / 0.5) > MAX_SHADOW_STEP_COUNT.
    // The input is built manually because the height pass would reject the
    // workgroup count first.
    const huge = createScene({ width: 4294967000, height: 1, surfaces: [] });
    const encoded = encodeScene(huge, 1);
    const uploader = new SceneUploader(new MockDevice());
    uploader.upload(encoded);
    const provenance = Object.freeze({
      sceneBytes: encoded.bytes,
      width: 4294967000,
      height: 1,
      dpr: 1,
    });
    const field = (format: "f32" | "u32") => ({
      buffer: new MockBuffer(4 * 4294967000, GPU_USAGE_STORAGE | 0x4 | 0x8),
      byteLength: 4 * 4294967000,
      format,
      usage: GPU_USAGE_STORAGE | 0x4 | 0x8,
      width: 4294967000,
      height: 1,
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
    ).toThrow(/exceeds the termination cap/);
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

describe("ShadowPass — half-resolution soft raster", () => {
  // 100x80 render extent at DPR 1 (shadowScene); 125x100 at DPR 1.25 gives
  // an odd width.
  const marchEntry = (mock: MockDevice) =>
    mock.bindGroups.find((g) => g.bindGroup.label === "ukibori-shadow-pass")!;

  it("defaults the soft path to a ceil(W/2) x ceil(H/2) output raster", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.2));
    const pass = new ShadowPass(mock);
    const stats = pass.dispatch(input);
    const snapshot = pass.getSnapshot();
    expect(snapshot.options.resolution).toBe("half");
    expect(snapshot.width).toBe(100);
    expect(snapshot.height).toBe(80);
    expect(snapshot.decimation).toBe(2);
    expect(snapshot.outputWidth).toBe(50);
    expect(snapshot.outputHeight).toBe(40);
    expect(snapshot.output.byteLength).toBe(50 * 40 * 4);
    expect(snapshot.lastDispatch).toMatchObject({ decimation: 2, outputWidth: 50, outputHeight: 40 });
    expect(stats.workgroupCountX).toBe(Math.ceil((50 * 40) / SHADOW_WORKGROUP_SIZE));
    // the output binding range is the low raster; the inputs stay full size
    const entries = marchEntry(mock).entries;
    expect((entries.find((e) => e.binding === 5)!.resource as { size: number }).size).toBe(50 * 40 * 4);
    expect((entries.find((e) => e.binding === 1)!.resource as { size: number }).size).toBe(100 * 80 * 4);
    const view = new DataView(mock.writes.at(-1)!.bytes.buffer);
    expect(view.getUint32(48, true)).toBe(100); // render width (input indexing)
    expect(view.getUint32(52, true)).toBe(80);
    expect(view.getUint32(88, true)).toBe(2); // decimation
    expect(view.getUint32(92, true)).toBe(50); // output width
  });

  it("keeps the render extent for resolution: full and for every hard path", () => {
    for (const [angularRadius, options] of [
      [0.2, { resolution: "full" as const }],
      [undefined, {}],
      [0.2, { samples: 1 }],
    ] as const) {
      const { mock } = setup();
      const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(angularRadius));
      const pass = new ShadowPass(mock);
      pass.dispatch({ ...input, options });
      const snapshot = pass.getSnapshot();
      expect(snapshot.decimation).toBe(1);
      expect(snapshot.outputWidth).toBe(100);
      expect(snapshot.outputHeight).toBe(80);
      expect(snapshot.output.byteLength).toBe(100 * 80 * 4);
      const view = new DataView(mock.writes.at(-1)!.bytes.buffer);
      expect(view.getUint32(88, true)).toBe(1);
      expect(view.getUint32(92, true)).toBe(100);
    }
  });

  it("sanitizes the resolution option (anything but 'full' is 'half')", () => {
    const ctx = { sceneDiagonal: 100, lightXYLength: 1 };
    expect(sanitizeShadowOptions({}, ctx).resolution).toBe("half");
    expect(sanitizeShadowOptions({ resolution: "full" }, ctx).resolution).toBe("full");
    expect(
      sanitizeShadowOptions({ resolution: "quarter" as unknown as "half" }, ctx).resolution,
    ).toBe("half");
  });

  it("rounds odd render extents up", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.2), 1.25);
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    const snapshot = pass.getSnapshot();
    expect(snapshot.width).toBe(125);
    expect(snapshot.height).toBe(100);
    expect(snapshot.outputWidth).toBe(63);
    expect(snapshot.outputHeight).toBe(50);
  });

  it("maps a render band to the output rows floor(y0/2)..floor(y1/2)", () => {
    for (const [region, low] of [
      [{ y0: 10, y1: 20 }, { y0: 5, y1: 10 }],
      [{ y0: 11, y1: 21 }, { y0: 5, y1: 10 }],
      [{ y0: 7, y1: 7 }, { y0: 3, y1: 3 }],
      [{ y0: 0, y1: 79 }, { y0: 0, y1: 39 }],
    ] as const) {
      const { mock } = setup();
      const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.2));
      const pass = new ShadowPass(mock);
      const stats = pass.dispatch({ ...input, region });
      const rows = low.y1 - low.y0 + 1;
      expect(stats.workgroupCountX).toBe(Math.ceil((50 * rows) / SHADOW_WORKGROUP_SIZE));
      const view = new DataView(mock.writes.at(-1)!.bytes.buffer);
      expect(view.getUint32(72, true)).toBe(low.y0 * 50); // yOffset (output texels)
      expect(view.getUint32(76, true)).toBe((low.y1 + 1) * 50); // regionEnd
    }
  });

  it("refuses to hand a decimated raster to lighting/presentation directly", () => {
    const { mock } = setup();
    const { input } = dispatchHeightAndInput(heightSetup(), shadowScene(0.2));
    const pass = new ShadowPass(mock);
    pass.dispatch(input);
    expect(() => lightingVisibilityBindingFromShadowPass(pass.getSnapshot())).toThrow(/decimated/);
    expect(() => presentationVisibilityBindingFromShadowPass(pass.getSnapshot())).toThrow(/decimated/);
    pass.dispatch({ ...input, options: { resolution: "full" } });
    expect(lightingVisibilityBindingFromShadowPass(pass.getSnapshot()).byteLength).toBe(100 * 80 * 4);
  });

  it("pins the decimation fields in the params struct", () => {
    expect(SHADOW_PASS_WGSL).toContain("decimation: u32,      // 88");
    expect(SHADOW_PASS_WGSL).toContain("outWidth: u32,        // 92");
  });
});

describe("ShadowPass shader — binding contract", () => {
  it("declares the exact group-0 bindings with the documented meanings", () => {
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(0) var<uniform> params: ShadowPassParams;");
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(1) var<storage, read> inHeight: array<f32>;");
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(2) var<storage, read> inCasterHeight: array<f32>;");
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(3) var<storage, read> objectId: array<u32>;");
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(4) var<storage, read> surfaces: array<SurfaceRecord>;");
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(5) var<storage, read_write> outVisibility: array<f32>;");
    // the scene module is NOT re-declared here: only the surface records are
    // bound, never the full five-buffer scene group
    expect(SHADOW_PASS_WGSL).not.toContain("var<storage, read> sceneHeader: SceneHeader;");
  });

  it("pins the uniform struct offsets and the documented constants", () => {
    expect(SHADOW_PASS_WGSL).toContain("dpr: f32,             //  0");
    expect(SHADOW_PASS_WGSL).toContain("lightDirection: vec4<f32>, // 16");
    expect(SHADOW_PASS_WGSL).toContain("stepSize: f32,        // 32");
    expect(SHADOW_PASS_WGSL).toContain("bias: f32,            // 36");
    expect(SHADOW_PASS_WGSL).toContain("maxDistance: f32,     // 40");
    expect(SHADOW_PASS_WGSL).toContain("maxCasterHeight: f32, // 44");
    expect(SHADOW_PASS_WGSL).toContain("width: u32,           // 48");
    expect(SHADOW_PASS_WGSL).toContain("stepCount: u32,       // 64");
    expect(SHADOW_PASS_WGSL).toContain("hasCasters: u32,      // 68");
    // #41 area-light sampling fields + packed cone directions.
    expect(SHADOW_PASS_WGSL).toContain("angularRadius: f32,   // 80");
    expect(SHADOW_PASS_WGSL).toContain("sampleCount: u32,     // 84");
    // #43: the direction table packs ALL kernel variants' vec4s.
    expect(SHADOW_PASS_WGSL).toContain(
      "sampleDirs: array<vec4<f32>, ${VARIANTS_X_SAMPLES}>, // 96..".replace(
        "${VARIANTS_X_SAMPLES}",
        String(8 * 16),
      ),
    );
    // #43: the per-texel variant hash mirrors shadow-sampling.ts exactly.
    expect(SHADOW_PASS_WGSL).toContain("fn kernelVariant(tx: u32, ty: u32) -> u32 {");
    expect(SHADOW_PASS_WGSL).toContain("0x9e3779b1u");
    expect(SHADOW_PASS_WGSL).toContain("0x85ebca77u");
    expect(SHADOW_PASS_WGSL).toContain("0x2545f491u");
    expect(SHADOW_PASS_WGSL).toContain("let variantBase = kernelVariant(tx, ty) * SHADOW_MAX_SAMPLES;");
    expect(SHADOW_PASS_WGSL).toContain("const FLAG_RECEIVES_SHADOW: u32 = 0x2u;");
    expect(SHADOW_PASS_WGSL).toContain("const NO_OWNER: u32 = 0xffffffffu;");
    // 96 scalar/pad bytes + 8 variants x 16 vec4 cone directions.
    expect(SHADOW_PARAMS_BYTE_LENGTH).toBe(96 + 8 * 16 * 16);
    expect(SHADOW_WORKGROUP_SIZE).toBe(64);
    expect(SHADOW_OUTPUT_BYTES_PER_TEXEL).toBe(4);
    expect(MAX_SHADOW_STEP_COUNT).toBe(1 << 24);
  });

  it("keeps the documented workgroup size and in-shader bounds guards", () => {
    expect(SHADOW_PASS_WGSL).toContain("@workgroup_size(SHADOW_WORKGROUP_SIZE)");
    // g indexes the OUTPUT raster (the render extent, or the half-resolution
    // soft raster whose height the shader derives from the decimation)
    expect(SHADOW_PASS_WGSL).toContain("let outHeight = (params.height - 1u) / params.decimation + 1u;");
    expect(SHADOW_PASS_WGSL).toContain("let texelCount = params.outWidth * outHeight;");
    expect(SHADOW_PASS_WGSL).toContain("if (g >= texelCount) {");
    expect(SHADOW_PASS_WGSL).toContain("if (params.regionEnd != 0u && g >= params.regionEnd) {");
  });

  it("pins the #48 conservative ray bounds and caster AABB culling contract", () => {
    expect(SHADOW_PASS_WGSL).toContain("while (lo < hi) {");
    expect(SHADOW_PASS_WGSL).toContain("let mid = (lo + hi + 1u) >> 1u;");
    expect(SHADOW_PASS_WGSL).toContain("let casterMinX = params.sampleDirs[0].w - casterPad;");
    expect(SHADOW_PASS_WGSL).toContain("let casterMinY = params.sampleDirs[1].w - casterPad;");
    expect(SHADOW_PASS_WGSL).toContain("let casterMaxX = params.sampleDirs[2].w + casterPad;");
    expect(SHADOW_PASS_WGSL).toContain("let casterMaxY = params.sampleDirs[3].w + casterPad;");
    // A zero caster field is skipped only when it cannot satisfy the strict
    // comparison; descending rays still read it because zero may occlude.
    expect(SHADOW_PASS_WGSL).toContain("threshold >= 0.0");
    expect(SHADOW_PASS_WGSL).toContain("continue;");
  });

  it("pins the caster tile-bound build and the rising-ray tile skip", () => {
    expect(SHADOW_TILE_SIZE).toBe(32);
    expect(SHADOW_TILE_PAD).toBe(2);
    expect(shadowTileCount(1)).toBe(1);
    expect(shadowTileCount(SHADOW_TILE_SIZE)).toBe(1);
    expect(shadowTileCount(SHADOW_TILE_SIZE + 1)).toBe(2);
    expect(SHADOW_PASS_WGSL).toContain("@group(0) @binding(6) var<storage, read> casterTileMax: array<f32>;");
    expect(SHADOW_TILE_MAX_WGSL).toContain("@group(0) @binding(0) var<uniform> params: ShadowPassParams;");
    expect(SHADOW_TILE_MAX_WGSL).toContain("@group(0) @binding(1) var<storage, read> inCasterHeight: array<f32>;");
    expect(SHADOW_TILE_MAX_WGSL).toContain("@group(0) @binding(2) var<storage, read_write> casterTileMax: array<f32>;");
    // the same params struct layout as the march
    expect(SHADOW_TILE_MAX_WGSL).toContain("width: u32,           // 48");
    expect(SHADOW_TILE_MAX_WGSL).toContain("height: u32,          // 52");
    // NaN-ignoring reductions and the documented upper-bound slack
    expect(SHADOW_TILE_MAX_WGSL).toContain("if (value > highest) {");
    expect(SHADOW_TILE_MAX_WGSL).toContain("let slack = magnitude * 0x1p-16f + 0x1p-100f;");
    expect(SHADOW_TILE_MAX_WGSL).not.toMatch(/\bmax\(/);
    // the skip is limited to rising rays, compares the historical threshold
    // and re-verifies the accepted step with the historical expressions
    expect(SHADOW_PASS_WGSL).toContain("if (dz >= 0.0) {\n      let tile = casterBaseTexel(sx, sy) / SHADOW_TILE_SIZE;");
    expect(SHADOW_PASS_WGSL).toContain("if (threshold >= casterTileMax[tile.y * tilesX + tile.x]) {");
    expect(SHADOW_PASS_WGSL).toContain("let probe = casterBaseTexel(px + dx * candidateT, py + dy * candidateT);");
    // sampleCasterHeight keeps the historical bilinear expressions
    expect(SHADOW_PASS_WGSL).toContain("let top = v00 + (v10 - v00) * tx;");
    expect(SHADOW_PASS_WGSL).toContain("return top + (bottom - top) * ty;");
  });

  it("pins the #57 exact caster-interval and rising-ray early-out contract", () => {
    expect(SHADOW_PASS_WGSL).toContain("fn casterAxisStepInterval(");
    expect(SHADOW_PASS_WGSL).toContain("stepIndex = max(xInterval.x, yInterval.x);");
    expect(SHADOW_PASS_WGSL).toContain("stepLimit = min(xInterval.y, yInterval.y);");
    expect(SHADOW_PASS_WGSL).toContain("firstCoordinate < axisMin || firstCoordinate > axisMax");
    expect(SHADOW_PASS_WGSL).toContain("lastCoordinate < axisMin || lastCoordinate > axisMax");
    expect(SHADOW_PASS_WGSL).toContain(
      "dz >= 0.0 && rayZAtStep(rz0, dz, 1u) + params.bias >= params.maxCasterHeight",
    );
  });
});

describe("ShadowPass shader — CPU shadow semantics pinned in WGSL", () => {
  it("maps render texels through the DPR center convention", () => {
    expect(SHADOW_PASS_WGSL).toContain("let px = (f32(tx) + 0.5) / params.dpr;");
    expect(SHADOW_PASS_WGSL).toContain("let py = (f32(ty) + 0.5) / params.dpr;");
    // output texel (ox, oy) marches render texel (ox * d, oy * d)
    expect(SHADOW_PASS_WGSL).toContain("let tx = (g % params.outWidth) * params.decimation;");
    expect(SHADOW_PASS_WGSL).toContain("let ty = (g / params.outWidth) * params.decimation;");
    expect(SHADOW_PASS_WGSL).toContain("let src = ty * params.width + tx;");
    expect(SHADOW_PASS_WGSL).toContain("let rz0 = inHeight[src];");
  });

  it("marches toward the light with the fixed signs and the inclusive pixel-center bounds", () => {
    expect(SHADOW_PASS_WGSL).toContain("let t = f32(stepIndex) * params.stepSize;");
    // #41: the march lives in traceOccluded and is direction-parameterized;
    // the hard path passes params.lightDirection through it unchanged.
    expect(SHADOW_PASS_WGSL).toContain(
      "fn traceOccluded(px: f32, py: f32, rz0: f32, dx: f32, dy: f32, dz: f32) -> bool {",
    );
    expect(SHADOW_PASS_WGSL).toContain("let sx = px + dx * t;");
    expect(SHADOW_PASS_WGSL).toContain("let sy = py + dy * t;");
    // the march bounds are the inclusive pixel-center rectangle in LOGICAL
    // scene units (render texel (tx, ty) spans [(tx + 0.5) / dpr, ...])
    expect(SHADOW_PASS_WGSL).toContain(
      "return !(sx < 0.5 / params.dpr || sx > (f32(params.width) - 0.5) / params.dpr ||",
    );
    expect(SHADOW_PASS_WGSL).toContain(
      "fn rayBoundsStepLimit(px: f32, py: f32, dx: f32, dy: f32, searchLimit: u32) -> u32 {",
    );
    expect(SHADOW_PASS_WGSL).toContain("fn rayZAtStep(rz0: f32, dz: f32, stepIndex: u32) -> f32 {");
    expect(SHADOW_PASS_WGSL).toContain("let rayZ = rayZAtStep(rz0, dz, stepIndex);");
    expect(SHADOW_PASS_WGSL).toContain(
      "traceOccluded(\n      px,\n      py,\n      rz0,\n      params.lightDirection.x,\n      params.lightDirection.y,\n      params.lightDirection.z,\n    );",
    );
  });

  it("uses the strict f32 threshold, the bias, and the conservative early exit", () => {
    expect(SHADOW_PASS_WGSL).toContain("let threshold = rayZ + params.bias;");
    expect(SHADOW_PASS_WGSL).toContain("if (sample > threshold) {");
    expect(SHADOW_PASS_WGSL).toContain("if (rayZ > params.maxCasterHeight + params.bias) {");
    // the blocker comparison is strictly greater: equality is lit
    expect(SHADOW_PASS_WGSL).not.toContain("sample >= rayZ");
    expect(SHADOW_PASS_WGSL).toContain("let sample = sampleCasterHeight(sx, sy);");
    expect(SHADOW_PASS_WGSL).toContain("outVisibility[g] = select(1.0, 0.0, occluded);");
  });

  it("terminates via the integer step index bounded by the host cap", () => {
    expect(SHADOW_PASS_WGSL).toContain("var stepIndex = 1u;");
    expect(SHADOW_PASS_WGSL).toContain("while (stepIndex <= stepLimit) {");
    expect(SHADOW_PASS_WGSL).toContain("stepIndex += 1u;");
  });

  it("bilinearly samples the caster field with edge replication (sampleHeightAt)", () => {
    // logical -> interpolation coordinates use the same center convention:
    // fx = sx * dpr - 0.5 (at dpr 1 this is exactly sx - 0.5)
    expect(SHADOW_PASS_WGSL).toContain("let fx = clamp(sx * params.dpr - 0.5, 0.0, f32(params.width - 1u));");
    expect(SHADOW_PASS_WGSL).toContain("let fy = clamp(sy * params.dpr - 0.5, 0.0, f32(params.height - 1u));");
    expect(SHADOW_PASS_WGSL).toContain("let x1 = min(x0 + 1u, params.width - 1u);");
    expect(SHADOW_PASS_WGSL).toContain("let y1 = min(y0 + 1u, params.height - 1u);");
    expect(SHADOW_PASS_WGSL).toContain("let top = v00 + (v10 - v00) * tx;");
    expect(SHADOW_PASS_WGSL).toContain("let bottom = v01 + (v11 - v01) * tx;");
    expect(SHADOW_PASS_WGSL).toContain("return top + (bottom - top) * ty;");
    expect(SHADOW_PASS_WGSL).toContain("let v00 = inCasterHeight[row0 + x0];");
  });

  it("implements the receiver/background rules and the no-caster early exit", () => {
    // NO_OWNER (base plane) receives shadows; the flag gate is
    // receivesShadow (bit 1), never castsShadow
    expect(SHADOW_PASS_WGSL).toContain("let owner = objectId[src];");
    expect(SHADOW_PASS_WGSL).toContain("if (owner != NO_OWNER && owner < params.surfaceCount) {");
    expect(SHADOW_PASS_WGSL).toContain(
      "receives = (surfaces[owner].flags & FLAG_RECEIVES_SHADOW) != 0u;",
    );
    expect(SHADOW_PASS_WGSL).toContain("if (!receives) {");
    expect(SHADOW_PASS_WGSL).toContain("if (params.hasCasters == 0u) {");
  });
});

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
    // one height pass runs five compose passes over the scene
    const encoded = encodeScene(shadowScene(), 1);
    const uploader = new SceneUploader(mock);
    uploader.upload(encoded);
    const pass = new HeightPass(mock);
    const stats = pass.dispatch(encoded, uploader.getBindings());
    expect(stats.composePasses).toBe(5);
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

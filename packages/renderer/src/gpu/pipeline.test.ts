import { describe, expect, it } from "vitest";
import { createScene } from "../scene";
import type { Scene } from "../scene";
import type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuComputePipelineLike,
  GpuLimitsLike,
  GpuPipelineLayoutLike,
  GpuShaderModuleLike,
} from "./height-pass";
import { GpuScenePipeline } from "./pipeline";
import type { GpuPipelineDeviceLike } from "./pipeline";
import type {
  GpuCanvasConfigurationLike,
  GpuCanvasContextLike,
  GpuPresentationEncoderLike,
  GpuPresentationLimitsLike,
  GpuRenderPassEncoderLike,
  GpuRenderPipelineLike,
  GpuTextureLike,
} from "./presentation-pass";
import type { GpuBufferLike } from "./uploader";

// ---------------------------------------------------------------------------
// Full structural mock: implements the exact GpuComputeDeviceLike +
// GpuPresentationDeviceLike surface the real GPUDevice is cast into.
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

class MockTexture implements GpuTextureLike {
  constructor(
    readonly width: number,
    readonly height: number,
  ) {}
  createView(): { label: string } {
    return { label: "ukibori-mock-view" };
  }
}

class MockRenderPass implements GpuRenderPassEncoderLike {
  readonly log: string[] = [];
  setPipeline(): void {
    this.log.push("setPipeline");
  }
  setBindGroup(index: number): void {
    this.log.push(`setBindGroup(${index})`);
  }
  draw(vertexCount: number): void {
    this.log.push(`draw(${vertexCount})`);
  }
  end(): void {
    this.log.push("end");
  }
}

class MockFullEncoder implements GpuPresentationEncoderLike {
  readonly log: string[] = [];
  beginComputePass(): { setPipeline(): void; setBindGroup(): void; dispatchWorkgroups(): void; end(): void } {
    // The same proven compute-pass mock behavior as the existing pass
    // tests: the full #25/#26/#27/#28 chain runs through this encoder.
    this.log.push("beginComputePass");
    const log = this.log;
    return {
      setPipeline(): void {
        log.push("setPipeline");
      },
      setBindGroup(): void {
        log.push("setBindGroup");
      },
      dispatchWorkgroups(): void {
        log.push("dispatch");
      },
      end(): void {
        log.push("end");
      },
    };
  }
  beginRenderPass(desc: unknown): GpuRenderPassEncoderLike {
    const pass = new MockRenderPass();
    this.log.push(`beginRenderPass(${String((desc as { colorAttachments?: unknown[] }).colorAttachments?.length ?? 0)} attachment)`);
    return pass;
  }
  finish(): { label?: string } {
    return { label: "mock" };
  }
}

class MockCanvasContext implements GpuCanvasContextLike {
  readonly canvas: { width: number; height: number };
  readonly configured: GpuCanvasConfigurationLike[] = [];
  unconfigured = false;
  constructor(width: number, height: number) {
    this.canvas = { width, height };
  }
  configure(desc: GpuCanvasConfigurationLike): void {
    this.configured.push(desc);
  }
  unconfigure(): void {
    this.unconfigured = true;
  }
  getCurrentTexture(): GpuTextureLike {
    return new MockTexture(this.canvas.width, this.canvas.height);
  }
}

class MockFullDevice {
  readonly limits: GpuLimitsLike & GpuPresentationLimitsLike;
  readonly encoders: MockFullEncoder[] = [];
  readonly submits: unknown[][] = [];
  readonly writes: Array<{ buffer: MockBuffer; bytes: Uint8Array }> = [];
  readonly created: MockBuffer[] = [];
  readonly renderPipelineFormats: string[] = [];
  readonly bindGroups: Array<{ entries: readonly GpuBindGroupEntryLike[] }> = [];
  /** one-shot: the next createCommandEncoder call throws (mid-frame failure injection) */
  failNextEncoder = false;
  private resolveLost: ((value: unknown) => void) | null = null;
  readonly lost: Promise<unknown>;

  constructor(limits: Partial<GpuLimitsLike & GpuPresentationLimitsLike> = {}) {
    this.limits = {
      maxStorageBufferBindingSize: 1 << 28,
      maxBufferSize: 1 << 28,
      maxUniformBufferBindingSize: 16 * 1024,
      maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBuffersPerShaderStage: 8,
      ...limits,
    };
    this.lost = new Promise((resolveLost) => {
      this.resolveLost = resolveLost;
    });
  }

  triggerLoss(): void {
    this.resolveLost?.(undefined);
  }

  readonly queue = {
    writeBuffer: (buffer: GpuBufferLike, _offset: number, source: Uint8Array): void => {
      this.writes.push({ buffer: buffer as MockBuffer, bytes: source.slice() });
    },
    submit: (commandBuffers: readonly unknown[]): void => {
      this.submits.push([...commandBuffers]);
    },
  };

  createBuffer(desc: { size: number; usage: number; label?: string }): GpuBufferLike {
    const buffer = new MockBuffer(desc.size, desc.usage, desc.label);
    this.created.push(buffer);
    return buffer;
  }

  createShaderModule(desc: { code: string; label?: string }): GpuShaderModuleLike {
    return { label: desc.label };
  }

  createComputePipeline(desc: { label?: string }): GpuComputePipelineLike {
    return { label: desc.label };
  }

  createRenderPipeline(desc: {
    label?: string;
    fragment: { targets: readonly { format: string; label?: string }[] };
  }): GpuRenderPipelineLike {
    this.renderPipelineFormats.push(desc.fragment.targets[0].format);
    return { label: desc.label };
  }

  createBindGroupLayout(desc: { label?: string }): GpuBindGroupLayoutLike {
    return { label: desc.label };
  }

  createPipelineLayout(desc: { label?: string }): GpuPipelineLayoutLike {
    return { label: desc.label };
  }

  createBindGroup(desc: { label?: string; entries: readonly GpuBindGroupEntryLike[] }): GpuBindGroupLike {
    this.bindGroups.push({ entries: [...desc.entries] });
    return { label: desc.label };
  }

  createCommandEncoder(): MockFullEncoder {
    if (this.failNextEncoder) {
      // one-shot failure injection: the next createCommandEncoder call
      // throws (used to simulate a mid-frame stage failure)
      this.failNextEncoder = false;
      throw new Error("injected encoder failure");
    }
    const encoder = new MockFullEncoder();
    this.encoders.push(encoder);
    return encoder;
  }
}

// ---------------------------------------------------------------------------

function sceneA(): Scene {
  return createScene({
    width: 100,
    height: 80,
    surfaces: [
      {
        id: "a",
        position: { x: 10, y: 10 },
        size: { x: 40, y: 30 },
        elevation: 2,
        thickness: 2,
        shape: { kind: "roundedRect", radius: 0 },
        profile: { kind: "flat" },
        material: "silicone",
        castsShadow: true,
        receivesShadow: true,
      },
    ],
    light: { direction: { x: -0.70710678, y: 0, z: 0.70710678 }, intensity: 1 },
  });
}

/** A soft-shadow variant of sceneA (positive angular radius). */
function softShadowScene(): Scene {
  return createScene({
    width: 100,
    height: 80,
    surfaces: [
      {
        id: "a",
        position: { x: 10, y: 10 },
        size: { x: 40, y: 30 },
        elevation: 2,
        thickness: 2,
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
      angularRadius: Math.fround(0.2),
    },
  });
}

function sceneB(): Scene {
  return createScene({
    width: 64,
    height: 48,
    surfaces: [
      {
        id: "b",
        position: { x: 4, y: 4 },
        size: { x: 20, y: 20 },
        elevation: 5,
        thickness: 1,
        shape: { kind: "roundedRect", radius: 0 },
        profile: { kind: "flat" },
        material: "metal",
        castsShadow: true,
        receivesShadow: true,
      },
    ],
    light: { direction: { x: 0, y: 0, z: 1 }, intensity: 1 },
  });
}

function setup() {
  const device = new MockFullDevice();
  const context = new MockCanvasContext(0, 0);
  const pipeline = new GpuScenePipeline(
    device as unknown as GpuPipelineDeviceLike,
    context,
    "rgba8unorm",
  );
  return { device, context, pipeline };
}

// ---------------------------------------------------------------------------

describe("GpuScenePipeline —full-chain orchestrator", () => {
  it("runs encode -> upload -> height -> normal -> shadow -> reconstruction -> lighting -> presentation in order", () => {
    const { device, context, pipeline } = setup();
    const stats = pipeline.render({ scene: sceneA(), dpr: 1 });
    // ONE frame encoder records every stage in order: height, normal,
    // shadow, reconstruction (#53 hard-mode edge refinement), lighting
    // compute passes, then the presentation render pass — and ONE submission
    expect(device.encoders).toHaveLength(1);
    const allPasses: string[] = device.encoders[0].log;
    expect(allPasses[0]).toBe("beginComputePass");
    const begins = allPasses.filter((entry) => entry.startsWith("begin"));
    const renderPasses = begins.filter((entry) => entry.startsWith("beginRenderPass")).length;
    expect(renderPasses).toBe(1); // only the presentation stage uses a render pass
    // compute passes run before the render pass of the final stage
    expect(begins.at(-1)).toBe("beginRenderPass(1 attachment)");
    expect(device.submits).toHaveLength(1); // one queue submission per frame
    // the canvas backing store exposed by the presentation context was
    // resized to the encoded render extent (same object, no divergence)
    expect(context.canvas.width).toBe(100);
    expect(context.canvas.height).toBe(80);
    expect(context.configured).toHaveLength(1);
    expect(context.configured[0].format).toBe("rgba8unorm");
    // structured per-stage stats, no host pixel copies
    expect(stats.renderWidth).toBe(100);
    expect(stats.renderHeight).toBe(80);
    expect(stats.dpr).toBe(1);
    expect(stats.upload.allocationCount).toBe(5);
    expect(stats.height.composePasses).toBe(5);
    expect(stats.normal.allocationCount).toBe(2);
    expect(stats.shadow.allocationCount).toBe(3); // uniform, output, caster tile bounds
    // phase 2-2: no lighting compute pass (and no lighting color buffer) by
    // default — the composite render pass shades every pixel
    expect(stats.lighting.allocationCount).toBe(0);
    expect(stats.lighting.workgroupCountX).toBe(0);
    expect(stats.presentation.allocationCount).toBe(2); // params + header uniforms
  });

  it("derives every downstream binding with current per-frame provenance", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const first = pipeline.getSnapshot();
    pipeline.render({ scene: sceneB(), dpr: 1 });
    const second = pipeline.getSnapshot();
    expect(first.heightPass.provenance).not.toBe(second.heightPass.provenance);
    // phase 2-2: no lighting color buffer exists on the default path
    expect(second.lightingPass).toBeNull();
    expect(second.normalPass.provenance).toBe(second.heightPass.provenance);
    expect(second.shadowPass.provenance).toBe(second.heightPass.provenance);
    expect(second.width).toBe(64);
    expect(second.height).toBe(48);
    expect(second.dpr).toBe(1);
    // the composite bind group references THIS frame's fields with THIS
    // frame's extent (pass-level allocations may be reused across frames
    // —the caching contract —so the per-frame identity is the provenance
    // object and the bound byte sizes, not buffer object identity).
    // Composite bindings: params, header, materials, materialId, objectId,
    // normal, visibility.
    const presentationGroup = device.bindGroups.at(-1)!;
    expect(presentationGroup.entries.map((entry) => entry.binding)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    const materialIdEntry = presentationGroup.entries[3];
    expect(materialIdEntry.resource.buffer).toBe(second.heightPass.outputs.materialId.buffer);
    expect(materialIdEntry.resource.size).toBe(64 * 48 * 4);
    const objectIdEntry = presentationGroup.entries[4];
    expect(objectIdEntry.resource.buffer).toBe(second.heightPass.outputs.objectId.buffer);
    expect(objectIdEntry.resource.size).toBe(second.heightPass.outputs.objectId.byteLength);
    const normalEntry = presentationGroup.entries[5];
    expect(normalEntry.resource.buffer).toBe(second.normalPass.output.buffer);
    expect(normalEntry.resource.size).toBe(64 * 48 * 12);
    const visibilityEntry = presentationGroup.entries[6];
    // #53: the display field is the reconstruction stage's output (the hard
    // frame ran the ring-rule refinement; the raw field stays the shadow
    // snapshot's oracle/debug source)
    expect(visibilityEntry.resource.buffer).toBe(second.reconstructionPass?.output.buffer);
    expect(visibilityEntry.resource.size).toBe(second.reconstructionPass?.output.byteLength);
    expect(device.renderPipelineFormats).toEqual(["rgba8unorm"]);
  });

  it("resizes the canvas backing store on every frame and reuses the presentation", () => {
    const { device, context, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 }); // 100x80
    expect(context.canvas.width).toBe(100);
    expect(context.canvas.height).toBe(80);
    pipeline.render({ scene: sceneB(), dpr: 2 }); // 128x96 at dpr 2
    expect(context.canvas.width).toBe(128);
    expect(context.canvas.height).toBe(96);
    expect(context.configured).toHaveLength(1); // config reused across sizes
    expect(device.submits).toHaveLength(2); // one submission per frame
  });

  it("forwards composite options and the test-only debug flag to the presentation pass", () => {
    const { pipeline } = setup();
    pipeline.render({
      scene: sceneA(),
      dpr: 1,
      compositeOptions: { shadowColor: [255, 0, 0], shadowAlpha: 0.5 },
      debugReadback: true,
    });
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.presentationPass.composite).toEqual({
      shadowColor: [255, 0, 0],
      shadowAlpha: 0.5,
    });
    expect(snapshot.presentationPass.debug).toBe(true);
  });

  it("presents the last rendered frame without re-running the compute passes", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submissionsAfterRender = device.submits.length;
    const stats = pipeline.present();
    expect(device.submits.length).toBe(submissionsAfterRender + 1);
    expect(stats.workSubmitted).toBe(2);
    expect(stats.configured).toBe(false); // config reused
  });

  it("throws on present() before any render() and on getSnapshot() before/after", () => {
    const { pipeline } = setup();
    expect(() => pipeline.present()).toThrow(/no frame rendered/);
    expect(() => pipeline.getSnapshot()).toThrow(/no frame rendered/);
    pipeline.render({ scene: sceneA(), dpr: 1 });
    pipeline.dispose();
    expect(() => pipeline.render({ scene: sceneA(), dpr: 1 })).toThrow(/disposed/);
    expect(() => pipeline.getSnapshot()).toThrow(/disposed/);
    pipeline.dispose(); // idempotent
  });

  it("disposes in reverse ownership order and never destroys the foreign canvas", () => {
    const { context, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    pipeline.dispose();
    expect(context.unconfigured).toBe(true);
    expect(() => pipeline.getSnapshot()).toThrow(/disposed/);
  });

  it("fails closed after device loss without submitting more work", async () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    device.triggerLoss();
    await new Promise((resolveSleep) => setTimeout(resolveSleep, 0));
    const submissions = device.submits.length;
    expect(() => pipeline.render({ scene: sceneA(), dpr: 1 })).toThrow(/device is lost/);
    expect(() => pipeline.present()).toThrow(/device is lost/);
    expect(() => pipeline.getSnapshot()).toThrow(/device is lost/);
    expect(device.submits.length).toBe(submissions);
  });
});

describe("GpuScenePipeline —#31 dirty-pass scheduling and retained resources", () => {
  const writePayloads = (device: MockFullDevice): number[][] =>
    device.writes.map((write) => Array.from(write.bytes));

  it("runs the full chain on the first frame and reports first-frame invalidation", () => {
    const { device, pipeline } = setup();
    const stats = pipeline.render({ scene: sceneA(), dpr: 1 });
    expect(stats.invalidation.reasons).toEqual(["first-frame"]);
    expect(stats.invalidation.executed).toEqual([
      "upload",
      "height",
      "normal",
      "shadow",
      "reconstruction",
      "lighting",
      "presentation",
    ]);
    expect(stats.invalidation.skipped).toEqual([]);
    expect(stats.invalidation.retained).toBe(false);
    expect(device.submits).toHaveLength(1);
    // per-frame profile: one dispatch per compute pass (height = sdf(0) +
    // compose(5); normal/shadow/reconstruction = 1 each; phase 2-2: the
    // lighting is computed inside the composite render pass) and ONE
    // queue.submit for the whole frame (upload only writeBuffer -> 0)
    expect(stats.frame.dispatchCount).toBe(8);
    expect(stats.frame.submissions).toBe(1);
    expect(stats.frame.bytesUploaded).toBeGreaterThan(0);
    expect(stats.frame.newAllocations).toBeGreaterThan(0);
    expect(stats.totals.frames).toBe(1);
    expect(stats.totals.dispatches).toBe(8);
    expect(stats.totals.submissions).toBe(1);
    // all durations are labeled host (wall-clock) values
    for (const stage of ["upload", "height", "normal", "shadow", "lighting", "presentation"] as const) {
      expect(stats.frame.passDurations[stage]).toBeGreaterThanOrEqual(0);
    }
  });

  it("retains every resource on a byte-identical repeated frame (no upload, compute or presentation)", () => {
    const { device, context, pipeline } = setup();
    const first = pipeline.render({ scene: sceneA(), dpr: 1 });
    const firstSnapshot = pipeline.getSnapshot();
    const submits = device.submits.length;
    const writes = device.writes.length;
    const created = device.created.length;

    const second = pipeline.render({ scene: sceneA(), dpr: 1 });
    expect(second.invalidation.reasons).toEqual([]);
    expect(second.invalidation.retained).toBe(true);
    expect(second.invalidation.executed).toEqual([]);
    expect(second.invalidation.skipped).toEqual([
      "upload",
      "height",
      "normal",
      "shadow",
      "reconstruction",
      "lighting",
      "presentation",
    ]);
    // zero GPU work: no submissions, no writes, no allocations
    expect(device.submits.length).toBe(submits);
    expect(device.writes.length).toBe(writes);
    expect(device.created.length).toBe(created);
    // zeroed per-stage activity with retained allocation counts
    expect(second.upload.writeCalls).toBe(0);
    expect(second.upload.bytesUploaded).toBe(0);
    expect(second.upload.allocationCount).toBe(first.upload.allocationCount);
    expect(second.height.composePasses).toBe(0);
    expect(second.height.allocationCount).toBe(first.height.allocationCount);
    expect(second.frame.dispatchCount).toBe(0);
    expect(second.frame.bytesUploaded).toBe(0);
    // the canvas keeps the previously presented frame untouched
    expect(context.canvas.width).toBe(100);
    expect(context.canvas.height).toBe(80);
    // the retained snapshot is IDENTICAL (same buffers, same provenance token)
    const secondSnapshot = pipeline.getSnapshot();
    expect(secondSnapshot.heightPass.provenance).toBe(firstSnapshot.heightPass.provenance);
    expect(secondSnapshot.normalPass.output.buffer).toBe(firstSnapshot.normalPass.output.buffer);
    expect(secondSnapshot.shadowPass.output.buffer).toBe(firstSnapshot.shadowPass.output.buffer);
    // cumulative profiling: one retained (skipped) frame counted, no dispatches
    expect(second.totals.frames).toBe(2);
    expect(second.totals.dispatches).toBe(first.totals.dispatches);
    expect(second.totals.skippedFrames).toBe(1);
  });

  it("re-presents a retained frame from retained outputs when repaint is requested", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({ scene: sceneA(), dpr: 1, repaint: true });
    expect(stats.invalidation.reasons).toEqual([]);
    expect(stats.invalidation.executed).toEqual(["presentation"]);
    expect(stats.invalidation.retained).toBe(false);
    // exactly one presentation submission, no compute encoders
    expect(device.submits.length).toBe(submits + 1);
    expect(stats.frame.dispatchCount).toBe(0);
    expect(stats.frame.submissions).toBe(1);
    expect(stats.presentation.workSubmitted).toBe(2);
    expect(stats.presentation.configured).toBe(false);
  });

  it("re-runs the full chain on a geometry-only scene change", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const taller = sceneA();
    taller.surfaces[0].elevation += 2;
    const stats = pipeline.render({ scene: taller, dpr: 1 });
    expect(stats.invalidation.reasons).toEqual(["scene"]);
    expect(stats.invalidation.executed).toHaveLength(7);
    expect(stats.invalidation.retained).toBe(false);
    expect(stats.upload.bytesUploaded).toBeGreaterThan(0);
    expect(stats.height.composePasses).toBe(5);
    expect(device.submits.length).toBe(2);
  });

  it("propagates a normal-options change only to normal, lighting and presentation", () => {
    const { device, pipeline } = setup();
    const first = pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({
      scene: sceneA(),
      dpr: 1,
      normalOptions: { scaleX: 0.9, scaleY: 0.4, normalScale: 1.25 },
    });
    expect(stats.invalidation.reasons).toEqual(["normal-options"]);
    expect(stats.invalidation.executed).toEqual(["normal", "lighting", "presentation"]);
    expect(stats.invalidation.skipped).toEqual(["upload", "height", "shadow", "reconstruction"]);
    expect(device.submits.length).toBe(submits + 1);
    // normal compute + the composite render pass (phase 2-2: no lighting
    // compute pass)
    expect(device.encoders.at(-1)!.log.filter((entry) => entry.startsWith("begin"))).toHaveLength(2);
    // upstream allocations are untouched (retained counts reported)
    expect(stats.upload.allocationCount).toBe(first.upload.allocationCount);
    expect(stats.height.allocationCount).toBe(first.height.allocationCount);
    expect(stats.shadow.allocationCount).toBe(first.shadow.allocationCount);
    // provenance is unchanged (height retained), so downstream mixes are legal
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.normalPass.provenance).toBe(snapshot.heightPass.provenance);
    expect(snapshot.lightingPass).toBeNull();
  });

  it("propagates a shadow-options change only to shadow, lighting and presentation", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({
      scene: sceneA(),
      dpr: 1,
      shadowOptions: { bias: 0.25, stepSize: 0.5 },
    });
    expect(stats.invalidation.reasons).toEqual(["shadow-options"]);
    expect(stats.invalidation.executed).toEqual(["shadow", "reconstruction", "lighting", "presentation"]);
    expect(stats.invalidation.skipped).toEqual(["upload", "height", "normal"]);
    // hard-shadow scene: the #53 ring-rule edge refinement now runs as the
    // reconstruction stage (shadow + reconstruction compute, then the
    // composite render pass; one frame submission)
    expect(device.submits.length).toBe(submits + 1);
    expect(device.encoders.at(-1)!.log.filter((entry) => entry.startsWith("begin"))).toHaveLength(3);
  });

  it("propagates a lighting-options (ambient) change only to lighting and presentation", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({ scene: sceneA(), dpr: 1, lightingOptions: { ambient: 0.3 } });
    expect(stats.invalidation.reasons).toEqual(["lighting-options"]);
    expect(stats.invalidation.executed).toEqual(["lighting", "presentation"]);
    expect(stats.invalidation.skipped).toEqual(["upload", "height", "normal", "shadow", "reconstruction"]);
    expect(device.submits.length).toBe(submits + 1);
    // the effective ambient is the f32-packed value the composite used
    expect(pipeline.getSnapshot().presentationPass.ambient).toBeCloseTo(0.3, 6);
    // the debug lighting compute pass reports the same effective ambient
    pipeline.render({ scene: sceneA(), dpr: 1, lightingOptions: { ambient: 0.3 }, debugLightingOutputs: true });
    expect(pipeline.getSnapshot().lightingPass!.ambient).toBe(pipeline.getSnapshot().presentationPass.ambient);
  });

  it("propagates a composite-options change to presentation only", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({
      scene: sceneA(),
      dpr: 1,
      compositeOptions: { shadowAlpha: 0.6 },
    });
    expect(stats.invalidation.reasons).toEqual(["composite-options"]);
    expect(stats.invalidation.executed).toEqual(["presentation"]);
    expect(stats.invalidation.skipped).toEqual(["upload", "height", "normal", "shadow", "reconstruction", "lighting"]);
    expect(device.submits.length).toBe(submits + 1);
  });

  it("re-runs the full chain on a DPR (viewport) change and resizes the canvas", () => {
    const { context, device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const stats = pipeline.render({ scene: sceneA(), dpr: 2 });
    expect(stats.invalidation.reasons).toContain("viewport");
    expect(stats.invalidation.executed).toHaveLength(7);
    expect(stats.renderWidth).toBe(200);
    expect(stats.renderHeight).toBe(160);
    expect(context.canvas.width).toBe(200);
    expect(context.canvas.height).toBe(160);
    // the presentation configuration is reused across sizes (retained)
    expect(context.configured).toHaveLength(1);
  });

  it("a forced full recompute re-uploads byte-identical payloads and reuses allocations", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const frame1Writes = writePayloads(device);
    const frame1Provenance = pipeline.getSnapshot().heightPass.provenance;
    pipeline.render({ scene: sceneA(), dpr: 1 }); // fully retained
    pipeline.render({ scene: sceneB(), dpr: 1 }); // different scene
    const writesBeforeReplay = device.writes.length;
    const replayed = pipeline.render({ scene: sceneA(), dpr: 1 }); // forced full recompute
    // sceneB differs in extent and shadow-context-dependent effective
    // options, so the replay legitimately reports all three reasons
    expect(replayed.invalidation.reasons).toContain("scene");
    expect(replayed.invalidation.reasons).toContain("viewport");
    expect(replayed.invalidation.executed).toHaveLength(7);
    // the replayed upload bytes are byte-identical to frame 1 (deterministic
    // encode) —the forced recompute produces the same effective payloads
    const replayWrites = device.writes.slice(writesBeforeReplay).map((w) => Array.from(w.bytes));
    expect(replayWrites).toEqual(frame1Writes);
    // a fresh height dispatch produced a fresh per-dispatch provenance token
    // (equivalent to a forced full recompute) while the pass allocations are
    // reused (no new GPU buffers)
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.heightPass.provenance).not.toBe(frame1Provenance);
    expect(snapshot.heightPass.provenance.sceneBytes.byteLength).toBeGreaterThan(0);
    expect(replayed.frame.newAllocations).toBe(0);
    expect(replayed.totals.frames).toBe(4);
  });

  it("invalidates scheduler retention when a stage fails mid-frame and the next render fully recomputes", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    // Inject a failure in the NEXT frame AFTER the changed-scene upload has
    // already mutated the uploader bindings: the height pass is the first
    // stage that creates a command encoder.
    device.failNextEncoder = true;
    expect(() => pipeline.render({ scene: sceneB(), dpr: 1 })).toThrow(/injected encoder failure/);
    // conservative invalidation: no usable stale snapshot or re-presentation
    expect(() => pipeline.getSnapshot()).toThrow(/no frame rendered/);
    expect(() => pipeline.present()).toThrow(/no frame rendered/);
    // the same changed scene now fully recomputes and succeeds (first-frame
    // path: no retained key/encoding to skip or mix)
    const recovered = pipeline.render({ scene: sceneB(), dpr: 1 });
    expect(recovered.invalidation.reasons).toEqual(["first-frame"]);
    expect(recovered.invalidation.executed).toHaveLength(7);
    expect(recovered.upload.bytesUploaded).toBeGreaterThan(0);
    expect(recovered.height.composePasses).toBe(5);
    const snapshot = pipeline.getSnapshot();
    // every downstream stage shares the fresh per-dispatch provenance
    expect(snapshot.normalPass.provenance).toBe(snapshot.heightPass.provenance);
    expect(snapshot.shadowPass.provenance).toBe(snapshot.heightPass.provenance);
    expect(snapshot.lightingPass).toBeNull(); // phase 2-2: no lighting compute pass by default
    // the pre-failure scene ALSO recovers: re-uploading sceneA must not
    // skip the upload (no mixed provenance from the failed frame)
    const replayA = pipeline.render({ scene: sceneA(), dpr: 1 });
    expect(replayA.invalidation.executed).toHaveLength(7);
    expect(replayA.upload.bytesUploaded).toBeGreaterThan(0);
    expect(replayA.height.composePasses).toBe(5);
    expect(pipeline.getSnapshot().heightPass.provenance).not.toBe(snapshot.heightPass.provenance);
  });

  it("recovers through a fresh pipeline after disposal (context recovery seam)", () => {
    const first = setup();
    first.pipeline.render({ scene: sceneA(), dpr: 1 });
    first.pipeline.dispose();
    expect(first.context.unconfigured).toBe(true);
    // the recovery seam: a fresh device/context/pipeline starts clean and
    // never touches the disposed pipeline's resources
    const second = setup();
    const stats = second.pipeline.render({ scene: sceneA(), dpr: 1 });
    expect(stats.invalidation.reasons).toEqual(["first-frame"]);
    expect(second.context.configured).toHaveLength(1);
    expect(second.context.unconfigured).toBe(false);
    // the first pipeline's device allocations were all destroyed
    expect(first.device.created.every((buffer) => buffer.destroyed)).toBe(true);
  });

  it("recovers with a fresh pipeline after device loss", async () => {
    const first = setup();
    first.pipeline.render({ scene: sceneA(), dpr: 1 });
    first.device.triggerLoss();
    await new Promise((resolveSleep) => setTimeout(resolveSleep, 0));
    expect(() => first.pipeline.render({ scene: sceneA(), dpr: 1 })).toThrow(/device is lost/);
    first.pipeline.dispose(); // idempotent even after loss
    first.pipeline.dispose();
    const second = setup();
    const stats = second.pipeline.render({ scene: sceneA(), dpr: 1 });
    expect(stats.invalidation.retained).toBe(false);
    expect(second.device.submits).toHaveLength(1);
  });
});

describe("GpuScenePipeline —semantic scene invalidation (light/env/material)", () => {
  /** sceneA with a different light direction (geometry identical). */
  const withLight = (direction: { x: number; y: number; z: number }, intensity = 1): Scene => {
    const base = sceneA();
    return createScene({
      width: base.width,
      height: base.height,
      surfaces: base.surfaces.map((surface) => ({ ...surface })),
      light: { direction, intensity },
    });
  };
  const withEnvironment = (): Scene => {
    const base = sceneA();
    return createScene({
      width: base.width,
      height: base.height,
      surfaces: base.surfaces.map((surface) => ({ ...surface })),
      light: { direction: base.light.direction, intensity: base.light.intensity },
      environment: { intensity: 0.9, diffuseIntensity: 0.8, specularIntensity: 0.7 },
      exposure: 1.25,
    });
  };
  const withMaterials = (): Scene => {
    const base = sceneA();
    return createScene({
      width: base.width,
      height: base.height,
      surfaces: base.surfaces.map((surface) => ({ ...surface })),
      light: { direction: base.light.direction, intensity: base.light.intensity },
      materials: {
        silicone: { baseColor: { r: 0.9, g: 0.85, b: 0.8 }, roughness: 0.4, metallic: 0, ior: 1.45 },
      },
    });
  };
  const taller = (): Scene => {
    const base = sceneA();
    base.surfaces[0].elevation += 2;
    return base;
  };

  it("skips height and normal on a light-direction change", () => {
    const { device, pipeline } = setup();
    const first = pipeline.render({ scene: sceneA(), dpr: 1 });
    const firstProvenance = pipeline.getSnapshot().heightPass.provenance;
    const submits = device.submits.length; // 6
    const stats = pipeline.render({
      scene: withLight({ x: 0, y: 0, z: 1 }),
      dpr: 1,
    });
    // #43 review: the direction change also moved |light.xy|, which shifts
    // the context-derived default maxDistance —the effective shadow options
    // changed, so shadow-options fires alongside light-direction (never
    // swallowed). The planning stays full with the semantic reason.
    expect(stats.invalidation.reasons).toEqual(["light-direction", "shadow-options"]);
    expect(stats.invalidation.executed).toEqual(["upload", "shadow", "reconstruction", "lighting", "presentation"]);
    expect(stats.invalidation.skipped).toEqual(["height", "normal"]);
    // shadow + #53 hard-mode refinement compute passes and the composite
    // render pass, recorded into one submission: no height/normal work
    expect(device.submits.length).toBe(submits + 1);
    expect(device.encoders.at(-1)!.log.filter((entry) => entry.startsWith("begin"))).toHaveLength(3);
    // only the changed header frame-value bytes are re-uploaded
    expect(stats.upload.bytesUploaded).toBeGreaterThan(0);
    expect(stats.upload.bytesUploaded).toBeLessThanOrEqual(64);
    expect(stats.sceneSource).toBe("retained");
    // the retained height/normal fields keep their provenance and buffers
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.heightPass.provenance).toBe(firstProvenance);
    expect(snapshot.normalPass.provenance).toBe(firstProvenance);
    expect(snapshot.shadowPass.provenance).toBe(firstProvenance);
    expect(snapshot.lightingPass).toBeNull(); // phase 2-2: no lighting compute pass by default
    // the planning report never plans a partial for a retained height frame
    expect(stats.planning.mode).toBe("full");
    expect(stats.planning.reason).toBe("light-direction-change");
    expect(first.upload.allocationCount).toBe(stats.upload.allocationCount);
    expect(first.height.allocationCount).toBe(stats.height.allocationCount);
  });

  it("skips height, normal and shadow on light-intensity/environment/material changes", () => {
    for (const [label, scene] of [
      ["light-intensity", withLight({ x: -0.70710678, y: 0, z: 0.70710678 }, 2)],
      ["environment", withEnvironment()],
      ["material-values", withMaterials()],
    ] as const) {
      const { device, pipeline } = setup();
      pipeline.render({ scene: sceneA(), dpr: 1 });
      const submits = device.submits.length;
      const stats = pipeline.render({ scene, dpr: 1 });
      expect(stats.invalidation.reasons).toEqual([label]);
      expect(stats.invalidation.executed).toEqual(["upload", "lighting", "presentation"]);
      expect(stats.invalidation.skipped).toEqual(["height", "normal", "shadow", "reconstruction"]);
      expect(device.submits.length).toBe(submits + 1);
      expect(stats.planning.mode).toBe("full");
      expect(stats.planning.reason).toBe(`${label}-change`);
    }
  });

  it("keeps retained fields consistent across repeated light changes", () => {
    const { pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const provenance = pipeline.getSnapshot().heightPass.provenance;
    for (const direction of [
      { x: 0, y: 0, z: 1 },
      { x: -0.70710678, y: 0, z: 0.70710678 },
      { x: 1, y: 0, z: 0 },
    ]) {
      pipeline.render({ scene: withLight(direction), dpr: 1 });
      const snapshot = pipeline.getSnapshot();
      expect(snapshot.heightPass.provenance).toBe(provenance);
      expect(snapshot.normalPass.provenance).toBe(provenance);
      expect(snapshot.shadowPass.provenance).toBe(provenance);
      expect(snapshot.lightingPass).toBeNull(); // phase 2-2: no lighting compute pass by default
    }
  });

  it("a geometry change after retained light-only frames re-runs the full chain with a fresh provenance", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const firstProvenance = pipeline.getSnapshot().heightPass.provenance;
    expect(firstProvenance.heightInputs).toBeDefined();
    pipeline.render({ scene: withLight({ x: 0, y: 0, z: 1 }), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({ scene: taller(), dpr: 1 });
    // #43 review: the geometry edit also re-introduced the sceneA light
    // direction (|light.xy| moved back), so the global semantic reasons are
    // composed with "scene" instead of being swallowed.
    expect(stats.invalidation.reasons).toEqual([
      "scene",
      "light-direction",
      "shadow-options",
    ]);
    expect(stats.invalidation.executed).toHaveLength(7);
    expect(device.submits.length).toBe(submits + 1);
    expect(stats.sceneSource).toBe("encoded");
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.heightPass.provenance).not.toBe(firstProvenance);
    expect(snapshot.normalPass.provenance).toBe(snapshot.heightPass.provenance);
    expect(snapshot.shadowPass.provenance).toBe(snapshot.heightPass.provenance);
    expect(snapshot.lightingPass).toBeNull(); // phase 2-2: no lighting compute pass by default
  });

  it("unions light-direction and light-intensity changes into one closure", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const submits = device.submits.length;
    const stats = pipeline.render({ scene: withLight({ x: 0, y: 0, z: 1 }, 2), dpr: 1 });
    // #43 review: shadow-options composes with the semantic reasons (the
    // direction change moved |light.xy| -> the effective shadow default).
    expect(stats.invalidation.reasons).toEqual([
      "light-direction",
      "light-intensity",
      "shadow-options",
    ]);
    expect(stats.invalidation.executed).toEqual(["upload", "shadow", "reconstruction", "lighting", "presentation"]);
    expect(device.submits.length).toBe(submits + 1);
  });
});

describe("WebGpuBackend —capabilities.compute stays false until #30", () => {
  it("still reports compute: false (no public GPU selection before parity)", async () => {
    const { WebGpuBackend } = await import("../backend/webgpu");
    const backend = new WebGpuBackend({ destroy() {} } as never);
    expect(backend.capabilities.backend).toBe("webgpu");
    expect(backend.capabilities.compute).toBe(false);
    backend.dispose();
  });
});

describe("GpuScenePipeline —#43 reconstruction bypass and binding transitions", () => {
  function softScene(angularRadius: number): Scene {
    return createScene({
      // same extent as sceneA so hard<->soft switches are light-direction/
      // angular-radius-only (no viewport churn)
      width: 100,
      height: 80,
      surfaces: [
        {
          id: "a",
          position: { x: 10, y: 10 },
          size: { x: 40, y: 30 },
          elevation: 2,
          thickness: 2,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: true,
          receivesShadow: true,
        },
      ],
      light: { direction: { x: -0.70710678, y: 0, z: 0.70710678 }, intensity: 1, angularRadius },
    });
  }

  it("runs reconstruction on hard and soft paths only when enabled with a positive radius", () => {
    // #53: the stage runs BOTH modes —soft frames run the value-bilateral
    // penumbra reconstruction; hard frames (angularRadius 0 / samples 1) run
    // the ring-rule binomial edge refinement. `enabled: false` (or a soft
    // radius 0) bypasses the stage and the raw field flows through.
    const softSceneA = softScene(Math.fround(0.2));
    const cases: Array<{
      name: string;
      scene: Scene;
      shadowOptions: Record<string, unknown>;
      active: boolean;
      mode: number;
    }> = [
      { name: "angularRadius 0 (hard refine)", scene: sceneA(), shadowOptions: { samples: 8, resolution: "full" }, active: true, mode: 1 },
      { name: "samples 1 (hard refine)", scene: softSceneA, shadowOptions: { samples: 1, resolution: "full" }, active: true, mode: 1 },
      { name: "enabled false", scene: softSceneA, shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: false } }, active: false, mode: 0 },
      { name: "radius 0 (soft bypass)", scene: softSceneA, shadowOptions: { samples: 8, resolution: "full", reconstruction: { radius: 0 } }, active: false, mode: 0 },
      { name: "radius 0 (hard bypass)", scene: sceneA(), shadowOptions: { samples: 8, resolution: "full", reconstruction: { radius: 0 } }, active: false, mode: 0 },
      { name: "radius 0 (samples 1 hard bypass)", scene: softSceneA, shadowOptions: { samples: 1, resolution: "full", reconstruction: { radius: 0 } }, active: false, mode: 0 },
    ];
    for (const c of cases) {
      const { device, pipeline } = setup();
      const stats = pipeline.render({ scene: c.scene, dpr: 1, shadowOptions: c.shadowOptions });
      expect(stats.reconstructionActive, c.name).toBe(c.active);
      if (c.active) {
        expect(stats.reconstruction.workgroupCountX, c.name).toBeGreaterThan(0);
        // recorded into the frame encoder: the frame submits once
        expect(stats.reconstruction.submissions, c.name).toBe(0);
        expect(stats.frame.submissions, c.name).toBe(1);
        const snapshot = pipeline.getSnapshot().reconstructionPass;
        expect(snapshot, c.name).not.toBeNull();
        expect(snapshot!.lastDispatch.mode, c.name).toBe(c.mode);
      } else {
        // zeroed activity: no dispatch, no submission
        expect(stats.reconstruction.workgroupCountX, c.name).toBe(0);
        expect(stats.reconstruction.submissions, c.name).toBe(0);
        // no stale ReconstructionPass snapshot is ever consumed
        expect(pipeline.getSnapshot().reconstructionPass, c.name).toBeNull();
      }
      // the shadow pass still ran the soft/hard path as configured
      expect(stats.shadow.workgroupCountX).toBeGreaterThan(0);
    }
  });

  it("consumes the refined field on hard frames and the reconstructed field on soft frames", () => {
    const { pipeline } = setup();
    // #53: the hard frame runs the ring-rule refinement; the display field
    // is the refined output (the RAW {0,1} bytes stay the oracle source and
    // are exposed by the shadow snapshot for debugging/parity).
    const hard = pipeline.render({ scene: sceneA(), dpr: 1, shadowOptions: { samples: 8, resolution: "full" } });
    expect(hard.reconstructionActive).toBe(true);
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(1);
    const soft = pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 2 } },
    });
    expect(soft.invalidation.reasons).toEqual(["light-angular-radius"]);
    expect(soft.invalidation.executed).toEqual([
      "upload",
      "shadow",
      "reconstruction",
      "lighting",
      "presentation",
    ]);
    expect(soft.reconstructionActive).toBe(true);
    // the reconstruction stage ran and its snapshot is retained
    const softSnapshot = pipeline.getSnapshot();
    expect(softSnapshot.reconstructionPass).not.toBeNull();
    expect(softSnapshot.reconstructionPass!.options.radiusTexels).toBe(2);
    expect(softSnapshot.reconstructionPass!.lastDispatch.mode).toBe(0);
    // a reconstruction-only option change (radius) re-runs reconstruction +
    // lighting + presentation on the SAME retained raw field
    const reconOnly = pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 4 } },
    });
    expect(reconOnly.invalidation.reasons).toEqual(["reconstruction-options"]);
    expect(reconOnly.invalidation.executed).toEqual([
      "reconstruction",
      "lighting",
      "presentation",
    ]);
    // the raw shadow snapshot is UNCHANGED by the recon-only change
    expect(
      pipeline.getSnapshot().shadowPass.lastDispatch.workgroupCountX,
    ).toBe(softSnapshot.shadowPass.lastDispatch.workgroupCountX);
  });

  it("switching hard <-> soft never consumes a stale reconstruction snapshot", () => {
    const { pipeline } = setup();
    // soft frame first: reconstruction active (soft mode)
    const soft = pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 2 } },
    });
    expect(soft.reconstructionActive).toBe(true);
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(0);
    // back to hard: the angularRadius change re-runs shadow/reconstruction/
    // lighting/presentation and MUST re-run the refinement in HARD mode
    // against the CURRENT raw field (never a stale soft-mode field)
    const hard = pipeline.render({ scene: sceneA(), dpr: 1, shadowOptions: { samples: 8, resolution: "full" } });
    expect(hard.invalidation.reasons).toEqual(["light-angular-radius"]);
    expect(hard.reconstructionActive).toBe(true);
    expect(pipeline.getSnapshot().reconstructionPass).not.toBeNull();
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(1);
    // soft again: a fresh reconstruction runs against the CURRENT raw field
    const softAgain = pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 2 } },
    });
    expect(softAgain.reconstructionActive).toBe(true);
    expect(pipeline.getSnapshot().reconstructionPass).not.toBeNull();
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(0);
  });

  it("disabling reconstruction on a soft frame binds the raw field (no stale recon)", () => {
    const { pipeline } = setup();
    pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 2 } },
    });
    const disabled = pipeline.render({
      scene: softScene(Math.fround(0.2)),
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: false } },
    });
    expect(disabled.invalidation.reasons).toEqual(["reconstruction-options"]);
    expect(disabled.reconstructionActive).toBe(false);
    expect(pipeline.getSnapshot().reconstructionPass).toBeNull();
  });

  it("half-resolution soft frames (the default) always upsample through mode 2", () => {
    const softSceneA = softScene(Math.fround(0.2));
    for (const reconstruction of [undefined, { enabled: false }, { radius: 0 }, { radius: 4 }]) {
      const { pipeline } = setup();
      const stats = pipeline.render({ scene: softSceneA, dpr: 1, shadowOptions: { reconstruction } });
      const name = JSON.stringify(reconstruction);
      expect(stats.reconstructionActive, name).toBe(true);
      const snapshot = pipeline.getSnapshot();
      expect(snapshot.shadowPass.decimation, name).toBe(2);
      expect(snapshot.shadowPass.options.samples, name).toBe(4);
      expect(snapshot.shadowPass.outputWidth, name).toBe(50);
      expect(snapshot.shadowPass.outputHeight, name).toBe(40);
      expect(snapshot.reconstructionPass!.lastDispatch.mode, name).toBe(2);
      expect(snapshot.reconstructionPass!.width, name).toBe(100);
      expect(snapshot.reconstructionPass!.lastDispatch.upsampleRadius, name).toBe(
        reconstruction?.radius === 4 ? 2 : 1,
      );
      // the composite lighting consumes the render-extent upsampled field
      expect(snapshot.presentationPass.width, name).toBe(100);
    }
  });

  it("switching resolution half <-> full re-runs the shadow stage and swaps the kernel", () => {
    const { pipeline } = setup();
    const scene = softScene(Math.fround(0.2));
    pipeline.render({ scene, dpr: 1, shadowOptions: { samples: 8 } });
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(2);
    const full = pipeline.render({ scene, dpr: 1, shadowOptions: { samples: 8, resolution: "full" } });
    expect(full.invalidation.reasons).toEqual(["shadow-options"]);
    expect(full.invalidation.executed).toEqual(["shadow", "reconstruction", "lighting", "presentation"]);
    expect(pipeline.getSnapshot().shadowPass.decimation).toBe(1);
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(0);
    // full + disabled bypasses; switching back to half must re-enable mode 2
    pipeline.render({
      scene,
      dpr: 1,
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: false } },
    });
    expect(pipeline.getSnapshot().reconstructionPass).toBeNull();
    const half = pipeline.render({
      scene,
      dpr: 1,
      shadowOptions: { samples: 8, reconstruction: { enabled: false } },
    });
    expect(half.invalidation.reasons).toEqual(["shadow-options"]);
    expect(half.reconstructionActive).toBe(true);
    expect(pipeline.getSnapshot().shadowPass.decimation).toBe(2);
    expect(pipeline.getSnapshot().reconstructionPass!.lastDispatch.mode).toBe(2);
  });

  it("a resolution change on a hard frame keeps the full-resolution hard path", () => {
    const { pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    pipeline.render({ scene: sceneA(), dpr: 1, shadowOptions: { resolution: "full" } });
    const snapshot = pipeline.getSnapshot();
    expect(snapshot.shadowPass.decimation).toBe(1);
    expect(snapshot.reconstructionPass!.lastDispatch.mode).toBe(1);
  });
});

describe("debugForceFull benchmark seam (#46)", () => {
  it("is inert by default: a normal retained transition stays retained", () => {
    const { pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const stats = pipeline.render({ scene: sceneA(), dpr: 1, tileSize: 32 });
    expect(stats.planning.mode).toBe("full");
    // a byte-identical frame is fully retained without the flag
    expect(stats.invalidation.retained).toBe(true);
    expect(stats.invalidation.executed).toEqual([]);
    expect(stats.invalidation.reasons).toEqual([]);
    expect(stats.executionForcedFull).toBe(false);
    // the timestamp profiler recorded NO stages for the retained frame
    expect(stats.frame.dispatchCount).toBe(0);
  });

  it("retained byte-identical frame + debugForceFull actually executes the full chain (frame deltas)", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const encodersBefore = device.encoders.length;
    const submitsBefore = device.submits.length;
    const writesBefore = device.writes.length;
    const stats = pipeline.render({ scene: sceneA(), dpr: 1, debugForceFull: true });
    // returned executed stages follow the "first-frame" report convention
    expect(stats.invalidation.retained).toBe(false);
    expect(stats.invalidation.executed).toEqual([
      "upload",
      "height",
      "normal",
      "shadow",
      "reconstruction",
      "lighting",
      "presentation",
    ]);
    expect(stats.executionForcedFull).toBe(true);
    // the invalidation REASONS are the REAL semantic reasons (never a fake
    // benchmark reason cast into the union); the elevation is expressed by
    // planning.reason and executionForcedFull
    expect(stats.invalidation.reasons).toEqual([]);
    expect(stats.planning.mode).toBe("full");
    expect(stats.planning.reason).toBe("debugForceFull");
    // ACTUAL execution: every stage really ran this frame (deltas)
    expect(device.encoders.length).toBeGreaterThan(encodersBefore);
    expect(device.submits.length).toBeGreaterThan(submitsBefore);
    expect(device.writes.length).toBeGreaterThan(writesBefore);
    expect(stats.upload.bytesUploaded).toBeGreaterThan(0);
    expect(stats.height.composePasses).toBe(5);
    expect(stats.normal.workgroupCountX).toBeGreaterThan(0);
    expect(stats.shadow.workgroupCountX).toBeGreaterThan(0);
    // phase 2-2: the lighting runs inside the composite render pass
    expect(stats.lighting.workgroupCountX).toBe(0);
    expect(stats.presentation.workSubmitted).toBeGreaterThan(0);
    expect(stats.frame.dispatchCount).toBeGreaterThan(0);
  });

  it("same base->target scene: forced-full executes the same stages as a normal full frame", () => {
    const { pipeline } = setup();
    const base = sceneA();
    const target = sceneB();
    const fresh = setup();
    const normalFull = fresh.pipeline.render({ scene: target, dpr: 1 });
    expect(normalFull.planning.mode).toBe("full");
    expect(normalFull.planning.reason).toBe("first-frame");
    pipeline.render({ scene: base, dpr: 1 });
    const forcedFull = pipeline.render({ scene: target, dpr: 1, debugForceFull: true });
    expect(forcedFull.invalidation.executed).toEqual(normalFull.invalidation.executed);
    expect(forcedFull.planning.mode).toBe("full");
    expect(forcedFull.executionForcedFull).toBe(true);
  });

  it("soft-shadow scene: debugForceFull also ACTUALLY dispatches the reconstruction pass", () => {
    const { device, pipeline } = setup();
    pipeline.render({
      scene: softShadowScene(),
      dpr: 1,
      shadowOptions: { samples: 8, reconstruction: { enabled: true, radius: 2 } },
    });
    const encodersBefore = device.encoders.length;
    const stats = pipeline.render({
      scene: softShadowScene(),
      dpr: 1,
      shadowOptions: { samples: 8, reconstruction: { enabled: true, radius: 2 } },
      debugForceFull: true,
    });
    expect(stats.reconstructionActive).toBe(true);
    expect(stats.reconstruction.workgroupCountX).toBeGreaterThan(0);
    expect(device.encoders.length).toBeGreaterThan(encodersBefore);
    expect(stats.invalidation.executed).toEqual([
      "upload",
      "height",
      "normal",
      "shadow",
      "reconstruction",
      "lighting",
      "presentation",
    ]);
  });

  it("timestamp profiler receives the forced (full) stage set", () => {
    const { pipeline } = setup();
    pipeline.render({ scene: sceneA(), dpr: 1 });
    const forced = pipeline.render({ scene: sceneA(), dpr: 1, debugForceFull: true });
    // the gpuTiming promise covers the forced stage set: the profiler was
    // begun AFTER the force-full elevation, so the retained frame records
    // real per-stage timing entries instead of an empty no-work result
    expect(forced.gpuTiming).not.toBeNull();
    void forced.gpuTiming.then((result) => {
      expect(["ok", "unsupported", "failed"]).toContain(result.status);
      if (result.status === "ok") {
        expect(Object.keys(result.passGpuMs).length).toBeGreaterThan(0);
      }
    });
  });
});


it("updates emissive values without recomputing retained geometry or shadows", () => {
  const { pipeline } = setup();
  const scene = sceneA();
  pipeline.render({ scene, dpr: 1 });
  const prior = pipeline.getSnapshot().heightPass.provenance;
  scene.materials = { silicone: { baseColor: { r: 0.78, g: 0.8, b: 0.83 }, roughness: 0.4, metallic: 0, ior: 1.45,
    emissive: { r: 2, g: 0.25, b: 0 } } };
  const stats = pipeline.render({ scene, dpr: 1 });
  expect(stats.invalidation.executed).toEqual(["upload", "lighting", "presentation"]);
  expect(pipeline.getSnapshot().heightPass.provenance).toBe(prior);
  expect(pipeline.getSnapshot().lightingPass).toBeNull(); // phase 2-2: no lighting compute pass by default
  pipeline.dispose();
});

it("retains emissive effects across repaint, updates only presentation on controls, and frees buffers", () => {
  const { pipeline, device } = setup();
  const scene = sceneA();
  pipeline.render({ scene, dpr: 1 });
  const before = pipeline.getSnapshot().heightPass.provenance;
  const compositeOptions = { emissive: { bloom: { radius: 12 }, illumination: { radius: 24 } } };
  const enabled = pipeline.render({ scene, dpr: 1, compositeOptions });
  expect(enabled.invalidation.executed).toEqual(["presentation"]);
  expect(pipeline.getSnapshot().heightPass.provenance).toBe(before);
  pipeline.present();
  expect(pipeline.render({ scene, dpr: 1, compositeOptions }).invalidation.executed).toEqual([]);
  const changed = pipeline.render({ scene, dpr: 1, compositeOptions: { emissive: { bloom: { radius: 18 } } } });
  expect(changed.invalidation.executed).toEqual(["presentation"]);
  expect(pipeline.render({ scene, dpr: 1 }).invalidation.executed).toEqual(["presentation"]);
  pipeline.dispose();
  expect(device.created.every(buffer => buffer.destroyed)).toBe(true);
});

it("R3 grain enable/edit/disable executes only lighting and keeps height/shadow resident", () => {
  const { pipeline } = setup();
  const base = sceneA();
  pipeline.render({ scene: base, dpr: 1 });
  const first = pipeline.getSnapshot();
  for (const grain of [{ scale: 3, strength: 0.5, seed: 42 }, { scale: 4, strength: 0.6, seed: 43 }, undefined]) {
    const scene = createScene({ ...base, materials: { silicone: {
      baseColor: { r: 0.78, g: 0.8, b: 0.83 }, roughness: 0.4, metallic: 0, ior: 1.45, grain,
    } } });
    const frame = pipeline.render({ scene, dpr: 1 });
    expect(frame.invalidation.executed).toEqual(["upload", "lighting", "presentation"]);
    expect(frame.height.maskSdfPasses).toBe(0); expect(frame.height.composePasses).toBe(0);
    // phase 2-2: the (grain) lighting runs in the composite render pass
    expect(frame.frame.dispatchCount).toBe(0);
    expect(frame.presentation.workSubmitted).toBeGreaterThan(0);
    // the grain shading table is uploaded with the composite params only
    // while a material has grain
    expect(frame.frame.bytesUploaded).toBeGreaterThan(0);
    expect(pipeline.getSnapshot().heightPass.outputs.height.buffer).toBe(first.heightPass.outputs.height.buffer);
    expect(pipeline.getSnapshot().shadowPass.output.buffer).toBe(first.shadowPass.output.buffer);
    expect(pipeline.render({ scene, dpr: 1 }).frame.dispatchCount).toBe(0);
  }
  pipeline.dispose();
});

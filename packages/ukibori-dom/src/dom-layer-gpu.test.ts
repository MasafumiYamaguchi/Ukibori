import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuBufferLike,
  GpuCanvasConfigurationLike,
  GpuCanvasContextLike,
  GpuComputePipelineLike,
  GpuLimitsLike,
  GpuPipelineDeviceLike,
  GpuPipelineLayoutLike,
  GpuPresentationLimitsLike,
  GpuRenderPassEncoderLike,
  GpuShaderModuleLike,
  GpuTextureLike,
} from "ukibori-renderer";
import { UkiboriDom } from "./dom-layer";
import type { DomGpuSource, UkiboriDomOptions } from "./dom-layer";
import { OverlayCanvas } from "./overlay";
import { buildScene } from "./scene-builder";

// Phase 1: observe every buildScene call (the real implementation still runs)
// so the frame-value tests can assert that a light-only frame never rebuilds
// or re-validates the scene.
vi.mock("./scene-builder", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./scene-builder")>();
  return { ...actual, buildScene: vi.fn(actual.buildScene) };
});

// ---------------------------------------------------------------------------
// Full structural WebGPU mock (the GpuScenePipeline harness pattern): the
// exact GpuPipelineDeviceLike + GpuCanvasContextLike surfaces, with a real
// HTMLCanvasElement as the context's backing store so the dom-layer's
// overlay ownership contract is exercised end to end.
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
  setBindGroup(): void {
    this.log.push("setBindGroup");
  }
  draw(): void {
    this.log.push("draw");
  }
  end(): void {
    this.log.push("end");
  }
}

class MockFullEncoder {
  readonly log: string[] = [];
  beginComputePass(): {
    setPipeline(): void;
    setBindGroup(): void;
    dispatchWorkgroups(): void;
    end(): void;
  } {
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
  beginRenderPass(): GpuRenderPassEncoderLike {
    const pass = new MockRenderPass();
    this.log.push("beginRenderPass");
    return pass;
  }
  finish(): { label?: string } {
    return { label: "mock" };
  }
}

class MockGpuContext implements GpuCanvasContextLike {
  readonly canvas: HTMLCanvasElement;
  readonly configured: GpuCanvasConfigurationLike[] = [];
  unconfigured = false;
  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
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
  /** one-shot: the next createCommandEncoder call throws (mid-frame failure injection) */
  failNextEncoder = false;
  destroyed = false;
  private resolveLost!: (value: unknown) => void;
  readonly lost: Promise<unknown>;

  constructor() {
    this.limits = {
      maxStorageBufferBindingSize: 1 << 28,
      maxBufferSize: 1 << 28,
      maxUniformBufferBindingSize: 16 * 1024,
      maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBuffersPerShaderStage: 8,
    };
    this.lost = new Promise((resolveLost) => {
      this.resolveLost = resolveLost;
    });
  }

  triggerLoss(): void {
    this.resolveLost(undefined);
  }

  destroy(): void {
    this.destroyed = true;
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

  createRenderPipeline(desc: { label?: string }): GpuRenderPassEncoderLike {
    return { label: desc.label } as unknown as GpuRenderPassEncoderLike;
  }

  createBindGroupLayout(desc: {
    label?: string;
    entries: readonly GpuBindGroupLayoutEntryLike[];
  }): GpuBindGroupLayoutLike {
    return { label: desc.label };
  }

  createPipelineLayout(desc: { label?: string; bindGroupLayouts: readonly GpuBindGroupLayoutLike[] }): GpuPipelineLayoutLike {
    return { label: desc.label };
  }

  createBindGroup(desc: { label?: string; entries: readonly GpuBindGroupEntryLike[] }): GpuBindGroupLike {
    return { label: desc.label };
  }

  createCommandEncoder(): MockFullEncoder {
    if (this.failNextEncoder) {
      this.failNextEncoder = false;
      throw new Error("injected encoder failure");
    }
    const encoder = new MockFullEncoder();
    this.encoders.push(encoder);
    return encoder;
  }
}

// ---------------------------------------------------------------------------
// DOM + context stubs
// ---------------------------------------------------------------------------

interface Recording2dContext {
  putImageDataCalls: number;
  clearRectCalls: number;
}

/** Stub HTMLCanvasElement.getContext: "webgpu" -> one MockGpuContext per
 * canvas; "2d" -> a recording context (CPU paint bookkeeping). */
function stubGetContext() {
  if (typeof (globalThis as { ImageData?: unknown }).ImageData === "undefined") {
    (globalThis as { ImageData: unknown }).ImageData = class {
      data: Uint8ClampedArray;
      width: number;
      height: number;
      constructor(data: Uint8ClampedArray, width: number, height: number) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    };
  }
  const contexts = new Map<HTMLCanvasElement, MockGpuContext>();
  const contextRequests: Array<{ canvas: HTMLCanvasElement; type: string }> = [];
  const recording = { putImageDataCalls: 0, clearRectCalls: 0 };
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(
    (function (
      this: HTMLCanvasElement,
      ...args: unknown[]
    ): unknown {
      const type = String(args[0]);
      const canvas = this;
      contextRequests.push({ canvas, type });
      if (type === "webgpu") {
        let context = contexts.get(canvas);
        if (context === undefined) {
          context = new MockGpuContext(canvas);
          contexts.set(canvas, context);
        }
        return context;
      }
      if (type === "2d") {
        return {
          putImageData: () => {
            recording.putImageDataCalls++;
          },
          clearRect: () => {
            recording.clearRectCalls++;
          },
        };
      }
      return null;
    }) as unknown as typeof HTMLCanvasElement.prototype.getContext,
  );
  return { contexts, contextRequests, recording };
}

function stubRectFor(el: Element, rect: { left: number; top: number; width: number; height: number }) {
  const domRect = {
    ...rect,
    x: rect.left,
    y: rect.top,
    right: rect.left + rect.width,
    bottom: rect.top + rect.height,
  } as DOMRect;
  vi.spyOn(el, "getBoundingClientRect").mockReturnValue(domRect);
}

const BUTTON_OPTIONS = {
  id: "primary",
  shape: { kind: "roundedRect", radius: 10 } as const,
  elevation: 4,
  thickness: 2,
  bevelWidth: 3,
  material: "silicone",
};

let host: HTMLDivElement;
let button: HTMLButtonElement;

beforeEach(() => {
  host = document.createElement("div");
  document.body.appendChild(host);
  button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-label", "Primary action");
  button.textContent = "Press me";
  host.appendChild(button);
  stubRectFor(button, { left: 100, top: 200, width: 160, height: 44 });
});

afterEach(() => {
  document.body.innerHTML = "";
  vi.restoreAllMocks();
});

function makeSeam(device: MockFullDevice): DomGpuSource {
  return {
    async requestAdapter() {
      return {
        async requestDevice() {
          return device as unknown as GpuPipelineDeviceLike;
        },
      };
    },
    getPreferredCanvasFormat() {
      return "rgba8unorm";
    },
  };
}

describe("UkiboriDom — async WebGPU backend (auto/cpu/webgpu)", () => {
  it("does not request timestamp-query in the production DOM path", async () => {
    stubGetContext();
    const device = new MockFullDevice();
    const requestDevice = vi.fn(async (_descriptor?: { requiredFeatures?: readonly string[] }) =>
      device as unknown as GpuPipelineDeviceLike,
    );
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: {
        requestAdapter: async () => ({
          features: { has: (feature) => feature === "timestamp-query" },
          requestDevice,
        }),
        getPreferredCanvasFormat: () => "rgba8unorm",
      },
      schedule: (cb) => cb(),
      observe: false,
    });

    expect(requestDevice).toHaveBeenCalledWith();
    expect(layer.debugState().backend).toBe("webgpu");
    layer.dispose();
  });

  it("requests timestamp-query only when GPU profiling is explicitly enabled", async () => {
    stubGetContext();
    const device = new MockFullDevice();
    const requestDevice = vi.fn(async (_descriptor?: { requiredFeatures?: readonly string[] }) =>
      device as unknown as GpuPipelineDeviceLike,
    );
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpuProfiling: true,
      gpu: {
        requestAdapter: async () => ({
          features: { has: (feature) => feature === "timestamp-query" },
          requestDevice,
        }),
        getPreferredCanvasFormat: () => "rgba8unorm",
      },
      schedule: (cb) => cb(),
      observe: false,
    });

    expect(requestDevice).toHaveBeenCalledWith({ requiredFeatures: ["timestamp-query"] });
    expect(layer.debugState().backend).toBe("webgpu");
    layer.dispose();
  });

  it("keeps WebGPU rendering when profiling feature negotiation fails", async () => {
    stubGetContext();
    const device = new MockFullDevice();
    const requestDevice = vi.fn(async (descriptor?: { requiredFeatures?: readonly string[] }) => {
      if (descriptor?.requiredFeatures?.includes("timestamp-query")) {
        throw new Error("timestamp-query negotiation rejected");
      }
      return device as unknown as GpuPipelineDeviceLike;
    });
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpuProfiling: true,
      gpu: {
        requestAdapter: async () => ({
          features: { has: (feature) => feature === "timestamp-query" },
          requestDevice,
        }),
        getPreferredCanvasFormat: () => "rgba8unorm",
      },
      schedule: (cb) => cb(),
      observe: false,
    });

    expect(requestDevice).toHaveBeenNthCalledWith(1, { requiredFeatures: ["timestamp-query"] });
    expect(requestDevice).toHaveBeenNthCalledWith(2);
    expect(layer.debugState().backend).toBe("webgpu");
    layer.dispose();
  });

  it("auto acquires a real adapter surface and presents directly to the WebGPU canvas", async () => {
    const stub = stubGetContext();
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();

    const state = layer.debugState();
    expect(state.backend).toBe("webgpu");
    expect(state.gpuFallbackReason).toBeNull();
    // Honest last-frame host stats: structured pipeline stats + host render ms.
    expect(state.gpuFrame).not.toBeNull();
    expect(state.gpuFrame!.frame.renderWidth).toBe(288);
    expect(state.gpuFrame!.frame.renderHeight).toBe(172);
    expect(state.gpuFrame!.frame.upload.bytesUploaded).toBeGreaterThan(0);
    expect(state.gpuFrame!.frame.frame.submissions).toBe(1);
    expect(state.gpuFrame!.hostRenderMs).toBeGreaterThanOrEqual(0);
    expect(state.renderSize).toEqual({ width: 288, height: 172 });

    // The full #31/#53 chain ran (height/normal/shadow/reconstruction/
    // lighting/presentation —the #53 hard frame runs the ring-rule
    // refinement stage) recorded into ONE command encoder and ONE queue
    // submission (phase 1), the canvas was configured for direct
    // presentation, and the backing store matches the render extent.
    expect(device.encoders).toHaveLength(1);
    expect(device.submits).toHaveLength(1);
    const context = [...stub.contexts.values()][0];
    expect(context.configured).toHaveLength(1);
    expect(context.configured[0].format).toBe("rgba8unorm");
    expect(context.configured[0].alphaMode).toBe("premultiplied");
    expect(context.canvas.width).toBe(288);
    expect(context.canvas.height).toBe(172);

    // NO readback and NO 2D copy on the GPU path.
    expect(stub.recording.putImageDataCalls).toBe(0);
    expect(layer.debugBuffers()).toBeNull();
    expect(layer.debugObjectId()).toBeNull();

    // Overlay ownership: the WebGPU canvas is the ACTIVE canvas; the
    // retained CPU canvas exists but is hidden.
    const overlay = (layer as unknown as { overlay: OverlayCanvas }).overlay;
    expect(overlay.activeBackend).toBe("webgpu");
    expect(overlay.node).toBe(overlay.gpuCanvas());
    expect(overlay.canvas.style.display).toBe("none");
    expect(overlay.gpuCanvas().style.display).toBe("");

    // Debug-only host breakdown of render(): the explicit render() above was
    // an unchanged retained skip; a light change runs the full GPU frame.
    expect(layer.debugState().lastRenderPhases.skipped).toBe(true);
    expect(layer.debugState().lastRenderPhases.sceneBuildMs).toBe(0);
    layer.setIntensity(2);
    const next = layer.debugState();
    const phases = next.lastRenderPhases;
    expect(phases.skipped).toBe(false);
    expect(phases.totalMs).toBe(next.lastRenderMs);
    expect(phases.sceneBuildMs).toBe(next.lastSceneBuildMs);
    expect(phases.backendMs).toBeGreaterThanOrEqual(0);
    expect(phases.floorMs + phases.measureMs + phases.regionMs + phases.sceneBuildMs + phases.backendMs + phases.overlayMs)
      .toBeLessThanOrEqual(phases.totalMs + 1e-6);
    const host = next.gpuFrame!.frame.hostPhases;
    expect(host.totalMs).toBeGreaterThanOrEqual(host.encodeMs + host.fingerprintMs + host.classifyMs + host.planningMs + host.stagesMs - 1e-6);
    expect(host.planningMs).toBe(next.gpuFrame!.frame.planning.planningHostMs);
    layer.dispose();
  });

  it("explicit cpu never touches the GPU source and keeps the CPU debug buffers", async () => {
    const stub = stubGetContext();
    const adapterSpy = vi.fn(async () => null);
    const layer = await UkiboriDom.create({
      backend: "cpu",
      gpu: { requestAdapter: adapterSpy, getPreferredCanvasFormat: () => "rgba8unorm" },
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();

    expect(adapterSpy).not.toHaveBeenCalled();
    expect(layer.debugState().backend).toBe("cpu");
    expect(layer.debugState().gpuFallbackReason).toBeNull();
    expect(layer.debugState().gpuFrame).toBeNull();
    // CPU path: one putImageData, host debug buffers available.
    expect(stub.recording.putImageDataCalls).toBe(1);
    expect(layer.debugBuffers()).not.toBeNull();
    layer.dispose();
  });

  it("auto falls back to CPU when no WebGPU adapter is available", async () => {
    const stub = stubGetContext();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: { requestAdapter: async () => null, getPreferredCanvasFormat: () => "rgba8unorm" },
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();

    expect(layer.debugState().backend).toBe("cpu");
    expect(layer.debugState().gpuFallbackReason).toContain("adapter");
    expect(layer.debugState().gpuFrame).toBeNull();
    expect(stub.recording.putImageDataCalls).toBe(1);
    // No GPU canvas was ever created: only the CPU canvas exists.
    expect(document.querySelectorAll("canvas")).toHaveLength(1);
    layer.dispose();
  });

  it("auto falls back to CPU when adapter/device initialization throws", async () => {
    const stub = stubGetContext();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: {
        requestAdapter: async () => {
          throw new Error("adapter creation denied");
        },
        getPreferredCanvasFormat: () => "rgba8unorm",
      },
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();

    expect(layer.debugState().backend).toBe("cpu");
    expect(layer.debugState().gpuFallbackReason).toContain("adapter creation denied");
    expect(stub.recording.putImageDataCalls).toBe(1);
    layer.dispose();
  });

  it("a mid-frame GPU failure switches ONCE to CPU and re-renders the same frame", async () => {
    const stub = stubGetContext();
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();
    expect(layer.debugState().backend).toBe("webgpu");
    const gpuSubmitsBefore = device.submits.length;

    // Inject a failure into the NEXT frame's first encoder (the height pass):
    // the dom-layer must catch it, dispose the GPU pipeline, switch once to
    // the retained CPU canvas and re-render the frame there. setShadow forces
    // a scene-dirty render (an unchanged-geometry invalidate would be
    // skipped by the retained skip).
    device.failNextEncoder = true;
    layer.setShadow({ bias: 0.3 });
    layer.render();

    expect(layer.debugState().backend).toBe("cpu");
    expect(layer.debugState().gpuFallbackReason).toContain("injected encoder failure");
    expect(layer.debugState().gpuFrame).toBeNull();
    // The same frame was re-rendered on the CPU path (a real 2D paint).
    expect(stub.recording.putImageDataCalls).toBe(1);
    expect(layer.debugBuffers()).not.toBeNull();

    // Switch-once: subsequent renders never touch the (disposed) GPU.
    layer.setShadow({ bias: 0.2 });
    layer.render();
    expect(device.submits.length).toBe(gpuSubmitsBefore);
    expect(stub.recording.putImageDataCalls).toBe(2);
    layer.dispose();
  });

  it("device loss switches once to CPU and re-renders through the CPU canvas", async () => {
    const stub = stubGetContext();
    const device = new MockFullDevice();
    let scheduled = 0;
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => {
        scheduled++;
        cb();
      },
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();
    expect(layer.debugState().backend).toBe("webgpu");
    const paintedBefore = stub.recording.putImageDataCalls;

    device.triggerLoss();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(layer.debugState().backend).toBe("cpu");
    expect(layer.debugState().gpuFallbackReason).toBe("WebGPU device lost");
    // The loss handler scheduled a re-render that painted the CPU canvas.
    expect(scheduled).toBeGreaterThan(0);
    expect(stub.recording.putImageDataCalls).toBeGreaterThan(paintedBefore);
    layer.dispose();
  });

  it("dual-canvas ownership: contexts never mix and dispose removes both canvases", async () => {
    const stub = stubGetContext();
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();

    const canvases = [...document.querySelectorAll("canvas[data-ukibori-overlay]")];
    expect(canvases).toHaveLength(2);
    const gpuRequests = stub.contextRequests.filter((r) => r.type === "webgpu");
    expect(gpuRequests.length).toBeGreaterThan(0);
    // The GPU canvas was only ever asked for "webgpu"; the CPU canvas has
    // never been touched on the GPU path (no 2D copy exists).
    expect(new Set(gpuRequests.map((r) => r.canvas)).size).toBe(1);
    expect(stub.contextRequests.filter((r) => r.type === "2d")).toHaveLength(0);

    // Fall back: the CPU canvas is now painted via "2d" — one distinct
    // canvas per context type, never the same node.
    device.failNextEncoder = true;
    layer.setShadow({ bias: 0.3 });
    layer.render();
    const webgpuRequestsAfterFallback = stub.contextRequests.filter((r) => r.type === "webgpu").length;
    expect(document.querySelectorAll("canvas[data-ukibori-overlay]")).toHaveLength(2);
    const cpuRequests = stub.contextRequests.filter((r) => r.type === "2d");
    expect(new Set(cpuRequests.map((r) => r.canvas)).size).toBe(1);
    expect(cpuRequests[0].canvas).not.toBe(gpuRequests[0].canvas);
    layer.setShadow({ bias: 0.2 });
    layer.render();
    // No NEW WebGPU acquisition after the fallback; every 2d request stays on
    // the one retained CPU canvas (getContext is re-issued per paint).
    expect(stub.contextRequests.filter((r) => r.type === "webgpu")).toHaveLength(webgpuRequestsAfterFallback);
    expect(new Set(stub.contextRequests.filter((r) => r.type === "2d").map((r) => r.canvas)).size).toBe(1);
    expect(layer.debugState().backend).toBe("cpu");

    // Dispose removes BOTH canvases and destroys every owned GPU allocation.
    layer.dispose();
    expect(document.querySelectorAll("canvas[data-ukibori-overlay]")).toHaveLength(0);
    expect(device.created.every((b) => b.destroyed)).toBe(true);
    expect(device.destroyed).toBe(true);
    expect(document.body.hasAttribute("data-ukibori-stage")).toBe(false);
  });

  it("the synchronous constructor rejects webgpu and the async webgpu path throws when unavailable", async () => {
    expect(() => new UkiboriDom({ backend: "webgpu" })).toThrow(/create\(\)/);

    await expect(
      UkiboriDom.create({
        backend: "webgpu",
        gpu: { requestAdapter: async () => null, getPreferredCanvasFormat: () => "rgba8unorm" },
        schedule: (cb) => cb(),
        observe: false,
      }),
    ).rejects.toThrow(/WebGPU requested but unavailable/);
    // The failed layer was disposed: no overlay canvas survives.
    expect(document.querySelectorAll("canvas[data-ukibori-overlay]")).toHaveLength(0);
  });
});

  it("advances gpuRenderSerial ONLY on pipeline invocations, never on the async gpuTiming readback", async () => {
    stubGetContext();
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
    });
    layer.register(button, BUTTON_OPTIONS);
    layer.render();
    const state1 = layer.debugState();
    expect(state1.backend).toBe("webgpu");
    expect(state1.gpuRenderSerial).toBe(1);
    expect(state1.gpuFrame).not.toBeNull();
    // the async gpuTiming readback swaps the gpuFrame OBJECT without any
    // render: the serial must NOT advance (a consumer must not count an
    // async timing resolution as a render)
    const frameBefore = state1.gpuFrame;
    await Promise.resolve();
    await Promise.resolve();
    const state2 = layer.debugState();
    expect(state2.gpuFrame).not.toBe(frameBefore);
    expect(state2.gpuRenderSerial).toBe(1);
    layer.dispose();
  });

it("advances gpuRenderSerial exactly once per real pipeline render (retained frames included)", async () => {
    stubGetContext();
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
    });
    const rect = { x: 36, y: 136, width: 160, height: 44, left: 36, top: 136, right: 196, bottom: 180, toJSON: () => ({}) };
    const a = document.createElement("button");
    a.getBoundingClientRect = () => ({ ...rect, x: rect.x, y: rect.y });
    document.body.appendChild(a);
    layer.register(a, { ...BUTTON_OPTIONS, id: "a" });
    layer.render();
    expect(layer.debugState().gpuRenderSerial).toBe(1);
    // geometry change -> real pipeline render -> exactly one more advance
    const b = document.createElement("button");
    b.getBoundingClientRect = () => ({ ...rect, x: rect.x + 10, y: rect.y, width: rect.width, height: rect.height });
    document.body.appendChild(b);
    layer.register(b, { ...BUTTON_OPTIONS, id: "b" });
    layer.render();
    expect(layer.debugState().gpuRenderSerial).toBe(2);
    // an invalidate with UNCHANGED geometry skips the layer render (the
    // layer itself short-circuits before the pipeline): no advance
    layer.invalidate();
    layer.render();
    expect(layer.debugState().gpuRenderSerial).toBe(2);
    // a REAL geometry change -> one more pipeline invocation
    rect.width = 200;
    layer.invalidate();
    layer.render();
    expect(layer.debugState().gpuRenderSerial).toBe(3);
    // a skipped render (geometry unchanged, no dirty) does NOT invoke the
    // pipeline -> no advance
    layer.render();
    expect(layer.debugState().gpuRenderSerial).toBe(3);
    layer.dispose();
  });

// ---------------------------------------------------------------------------
// Phase 1: frame-value frames reuse the retained scene geometry
// ---------------------------------------------------------------------------

describe("UkiboriDom — geometry generation / frame-value frames (phase 1)", () => {
  type PipelineInternals = { lastEncoded: { bytes: Uint8Array } | null };
  const encodedBytes = (layer: UkiboriDom): Uint8Array =>
    (layer as unknown as { gpuPipeline: PipelineInternals }).gpuPipeline.lastEncoded!.bytes.slice();
  const buildSceneMock = vi.mocked(buildScene);

  async function gpuLayer(options: UkiboriDomOptions = {}): Promise<{ layer: UkiboriDom; device: MockFullDevice }> {
    const device = new MockFullDevice();
    const layer = await UkiboriDom.create({
      backend: "auto",
      gpu: makeSeam(device),
      schedule: (cb) => cb(),
      observe: false,
      ...options,
    });
    expect(layer.debugState().backend).toBe("webgpu");
    return { layer, device };
  }

  /**
   * Reference: a FRESH layer that renders the given end state through the
   * ordinary path (full buildScene + encode). The GPU consumes only the
   * encoded scene bytes plus the option objects, so equal bytes mean the
   * reused-geometry frame drives exactly the same GPU work (same pixels).
   */
  async function referenceBytes(options: UkiboriDomOptions, register: (layer: UkiboriDom) => void): Promise<Uint8Array> {
    const { layer } = await gpuLayer(options);
    register(layer);
    layer.render();
    expect(layer.debugState().gpuFrame!.frame.sceneSource).toBe("encoded");
    const bytes = encodedBytes(layer);
    layer.dispose();
    return bytes;
  }

  it("a light-only frame skips buildScene and takes the pipeline's frame-value path", async () => {
    stubGetContext();
    const { layer } = await gpuLayer();
    layer.register(button, BUTTON_OPTIONS);
    const first = layer.debugState();
    expect(first.gpuFrame!.frame.sceneSource).toBe("encoded");
    expect(first.lastRenderPhases.sceneReused).toBe(false);
    const generation = first.geometryGeneration;
    expect(generation).toBeGreaterThan(0);

    buildSceneMock.mockClear();
    const builds = first.sceneBuildSerial;
    layer.setLight({ x: 0.3, y: -0.5, z: 0.8 }, 1.4, 0.02, { r: 1, g: 0.9, b: 0.8 });
    let state = layer.debugState();
    expect(buildSceneMock).not.toHaveBeenCalled();
    expect(state.sceneBuildSerial).toBe(builds);
    expect(state.geometryGeneration).toBe(generation);
    expect(state.lastRenderPhases.sceneReused).toBe(true);
    expect(state.gpuFrame!.frame.sceneSource).toBe("frame-values");
    expect(state.gpuFrame!.frame.invalidation.reasons).toEqual(
      expect.arrayContaining(["light-direction", "light-intensity", "light-angular-radius", "light-color"]),
    );
    // Only header frame values are uploaded, never the surfaces again.
    expect(state.gpuFrame!.frame.upload.bytesUploaded).toBeLessThan(256);

    // Every other frame value (and the non-scene options) stays on the path.
    layer.setIntensity(0.7);
    layer.setEnvironment({ intensity: 0.3, specularIntensity: 0.4 });
    layer.setExposure(1.3);
    layer.setShadow({ bias: 0.4 });
    layer.setCompositing({ shadowAlpha: 0.5 });
    layer.setLightPosition({ x: 40, y: 30, z: 200 });
    state = layer.debugState();
    expect(buildSceneMock).not.toHaveBeenCalled();
    expect(state.geometryGeneration).toBe(generation);
    expect(state.gpuFrame!.frame.sceneSource).toBe("frame-values");

    // Same GPU input as a fresh layer that builds the same end state.
    const reference = await referenceBytes(
      {
        light: { direction: { x: 0.3, y: -0.5, z: 0.8 }, intensity: 0.7, angularRadius: 0.02, color: { r: 1, g: 0.9, b: 0.8 } },
        environment: { intensity: 0.3, specularIntensity: 0.4 },
        exposure: 1.3,
      },
      (fresh) => fresh.register(button, BUTTON_OPTIONS),
    );
    expect(encodedBytes(layer)).toEqual(reference);
    layer.dispose();
  });

  it("geometry, mask (in-place edit), material, dpr, margin and base-plane changes rebuild and advance the generation", async () => {
    stubGetContext();
    const mask = { width: 40, height: 11, alpha: new Float32Array(40 * 11).fill(1) };
    const maskEl = document.createElement("span");
    host.appendChild(maskEl);
    stubRectFor(maskEl, { left: 120, top: 260, width: 80, height: 22 });
    const maskOptions = { id: "glyph", shape: { kind: "mask" as const, mask }, elevation: 2, thickness: 3, material: "silicone" };
    // A measurable stage for the base-plane (floor region) cases.
    stubRectFor(host, { left: 0, top: 0, width: 600, height: 400 });
    let stageWidth = 600;
    Object.defineProperty(host, "clientWidth", { configurable: true, get: () => stageWidth });
    Object.defineProperty(host, "clientHeight", { configurable: true, get: () => 400 });
    const { layer } = await gpuLayer({ overlay: { stage: host } });
    layer.register(button, BUTTON_OPTIONS);

    let generation = layer.debugState().geometryGeneration;
    const expectRebuilt = (label: string) => {
      const state = layer.debugState();
      expect(buildSceneMock, label).toHaveBeenCalledTimes(1);
      expect(state.geometryGeneration, label).toBe(generation + 1);
      expect(state.lastRenderPhases.sceneReused, label).toBe(false);
      expect(state.gpuFrame!.frame.sceneSource, label).not.toBe("frame-values");
      generation = state.geometryGeneration;
      buildSceneMock.mockClear();
    };
    buildSceneMock.mockClear();

    layer.register(maskEl, maskOptions);
    expectRebuilt("register");

    // In-place MaskSource edit announced through updateSurface (same object).
    for (let i = 0; i < 40 * 4; i++) mask.alpha[i] = 0.25;
    layer.updateSurface("glyph", { shape: { kind: "mask", mask } });
    expectRebuilt("in-place mask edit");
    const reference = await referenceBytes({}, (fresh) => {
      fresh.register(button, BUTTON_OPTIONS);
      fresh.register(maskEl, maskOptions);
    });
    expect(encodedBytes(layer)).toEqual(reference);
    buildSceneMock.mockClear();

    // A light-only frame right after still reuses the (new) geometry.
    layer.setLight({ x: 0, y: 0.6, z: 0.8 });
    expect(buildSceneMock).not.toHaveBeenCalled();
    expect(layer.debugState().gpuFrame!.frame.sceneSource).toBe("frame-values");

    // Measured geometry (layout) change.
    stubRectFor(button, { left: 104, top: 200, width: 160, height: 44 });
    layer.invalidate("primary");
    layer.render();
    expectRebuilt("rect change");

    layer.updateSurface("primary", { elevation: 6 });
    expectRebuilt("surface option");

    layer.setMaterials({ silicone: { baseColor: { r: 0.5, g: 0.2, b: 0.2 }, roughness: 0.4, metallic: 0 } });
    expectRebuilt("materials");

    layer.setDpr(2);
    expectRebuilt("dpr");

    layer.setMargin(20);
    expectRebuilt("margin");

    // An emissive margin change moves the region without any geometry flag.
    layer.setCompositing({ emissive: { bloom: { intensity: 0.5, radius: 40 } } });
    expectRebuilt("region (emissive margin)");

    layer.setBasePlaneColor("#c0c4c8");
    expectRebuilt("base plane");
    expect(layer.debugState().region).toEqual({ x: 0, y: 0, w: 600, h: 400 });

    // The floor (stage padding box) resized: the region changes even though
    // only the light was set.
    stageWidth = 640;
    layer.setLight({ x: 0.1, y: 0.6, z: 0.8 });
    expectRebuilt("floor region");

    layer.unregister("glyph");
    expectRebuilt("unregister");
    layer.dispose();
  });

  it("the CPU reference path keeps rebuilding the scene on light-only frames", async () => {
    stubGetContext();
    const layer = await UkiboriDom.create({ backend: "cpu", schedule: (cb) => cb(), observe: false });
    layer.register(button, BUTTON_OPTIONS);
    buildSceneMock.mockClear();
    layer.setLight({ x: 0.3, y: -0.5, z: 0.8 });
    expect(buildSceneMock).toHaveBeenCalledTimes(1);
    expect(layer.debugState().lastRenderPhases.sceneReused).toBe(false);
    layer.dispose();
  });

  it("a delegated-ink color change rebuilds (material derived from computed CSS)", async () => {
    stubGetContext();
    const span = document.createElement("span");
    span.textContent = "PLAY";
    span.style.color = "rgb(255, 0, 0)";
    host.appendChild(span);
    stubRectFor(span, { left: 120, top: 260, width: 80, height: 22 });
    const mask = { width: 40, height: 11, alpha: new Float32Array(40 * 11).fill(1) };
    const { layer } = await gpuLayer();
    layer.register(span, { id: "ink", shape: { kind: "mask", mask }, elevation: 2, thickness: 1, material: "silicone", delegateTextInk: true });
    const generation = layer.debugState().geometryGeneration;
    buildSceneMock.mockClear();
    span.style.color = "rgb(0, 0, 255)";
    layer.setLight({ x: 0.2, y: 0.1, z: 1 });
    expect(buildSceneMock).toHaveBeenCalledTimes(1);
    expect(layer.debugState().geometryGeneration).toBe(generation + 1);
    layer.dispose();
  });
});

// ---------------------------------------------------------------------------
// Startup: while create() awaits the WebGPU adapter/device nothing is drawn.
// Observer / font / resize invalidations are deferred (no scheduler callback
// is queued) and replayed ONCE through the decided backend afterwards.
// ---------------------------------------------------------------------------
describe("UkiboriDom — rendering is deferred while create() resolves WebGPU", () => {
  type RenderSpyTarget = {
    renderCpuScene: (...args: unknown[]) => unknown;
    renderGpuScene: (...args: unknown[]) => unknown;
  };

  /** A GPU seam whose adapter request stays pending until `release()`. */
  function gatedSeam(outcome: "device" | "no-adapter", device = new MockFullDevice()) {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    let adapterRequested!: () => void;
    const requested = new Promise<void>((resolve) => {
      adapterRequested = resolve;
    });
    const gpu: DomGpuSource = {
      async requestAdapter() {
        adapterRequested();
        await gate;
        if (outcome === "no-adapter") return null;
        return {
          async requestDevice() {
            return device as unknown as GpuPipelineDeviceLike;
          },
        };
      },
      getPreferredCanvasFormat: () => "rgba8unorm",
    };
    return { gpu, release, requested, device };
  }

  function setup() {
    stubGetContext();
    // A base plane gives the still-empty layer something to draw (the
    // startup case: a floor-only CPU frame of the whole stage).
    Object.defineProperty(host, "clientWidth", { configurable: true, value: 48 });
    Object.defineProperty(host, "clientHeight", { configurable: true, value: 32 });
    stubRectFor(host, { left: 0, top: 0, width: 48, height: 32 });
    const proto = UkiboriDom.prototype as unknown as RenderSpyTarget;
    const cpu = vi.spyOn(proto, "renderCpuScene");
    const gpuDraw = vi.spyOn(proto, "renderGpuScene");
    const queue: Array<() => void> = [];
    // The layer is not handed out before create() resolves; capture it at the
    // start of its GPU initialization to drive requests / dispose meanwhile.
    const layers: UkiboriDom[] = [];
    type InitTarget = { tryEnableWebGpu: () => Promise<boolean> };
    const proto2 = UkiboriDom.prototype as unknown as InitTarget;
    const originalInit = proto2.tryEnableWebGpu;
    vi.spyOn(proto2, "tryEnableWebGpu").mockImplementation(function (this: InitTarget) {
      layers.push(this as unknown as UkiboriDom);
      return originalInit.call(this);
    });
    const options = (
      gpu: DomGpuSource,
      backend: "auto" | "webgpu" = "auto",
      observe = false,
    ): UkiboriDomOptions => ({
      backend,
      gpu,
      basePlaneColor: "#808080",
      overlay: { stage: host },
      dpr: 1,
      observe,
      schedule: (cb) => {
        queue.push(cb);
      },
    });
    const flush = () => {
      while (queue.length > 0) queue.shift()!();
    };
    // Mixed invalidation sources: public setters and explicit scheduling.
    const invalidate = (times: number) => {
      const layer = layers[layers.length - 1]!;
      for (let i = 0; i < times; i += 1) {
        layer.setIntensity(1 + i * 0.1);
        layer.scheduleRender();
      }
    };
    return { cpu, gpuDraw, queue, layers, options, flush, invalidate };
  }

  it("draws nothing during initialization and exactly one GPU frame after success", async () => {
    const t = setup();
    const seam = gatedSeam("device");
    const pending = UkiboriDom.create(t.options(seam.gpu, "auto", true));
    await seam.requested;

    // The startup case: viewport/observer invalidations while the adapter is
    // still resolving, plus setter-driven requests.
    for (let i = 0; i < 3; i += 1) window.dispatchEvent(new Event("resize"));
    t.invalidate(5);
    expect(t.layers).toHaveLength(1);
    // Deferred, not merely coalesced: no timer / rAF is queued at all.
    expect(t.queue).toHaveLength(0);
    // A direct render() during initialization is deferred as well.
    t.layers[0]!.render();
    expect(t.cpu).not.toHaveBeenCalled();
    expect(t.gpuDraw).not.toHaveBeenCalled();
    expect(t.layers[0]!.debugState().renderSerial).toBe(0);

    seam.release();
    const layer = await pending;
    expect(layer).toBe(t.layers[0]);
    expect(layer.debugState().backend).toBe("webgpu");
    // Every deferred request (+ the direct render()) collapses into ONE replay.
    expect(t.queue).toHaveLength(1);
    t.flush();
    expect(t.gpuDraw).toHaveBeenCalledTimes(1);
    expect(t.cpu).not.toHaveBeenCalled();
    expect(layer.debugState().renderSerial).toBe(1);
    expect(seam.device.submits.length).toBeGreaterThan(0);
    layer.dispose();
  });

  it("falls back to exactly one CPU frame when no adapter is available (auto)", async () => {
    const t = setup();
    const seam = gatedSeam("no-adapter");
    const pending = UkiboriDom.create(t.options(seam.gpu));
    await seam.requested;
    t.invalidate(3);
    expect(t.queue).toHaveLength(0);
    expect(t.cpu).not.toHaveBeenCalled();

    seam.release();
    const layer = await pending;
    expect(layer.debugState().backend).toBe("cpu");
    expect(t.queue).toHaveLength(1);
    t.flush();
    expect(t.cpu).toHaveBeenCalledTimes(1);
    expect(t.gpuDraw).not.toHaveBeenCalled();
    layer.dispose();
  });

  it("does not render when nothing was requested during initialization", async () => {
    const t = setup();
    const seam = gatedSeam("device");
    const pending = UkiboriDom.create(t.options(seam.gpu));
    await seam.requested;
    seam.release();
    const layer = await pending;
    expect(t.queue).toHaveLength(0);
    expect(t.cpu).not.toHaveBeenCalled();
    expect(t.gpuDraw).not.toHaveBeenCalled();
    // Ordinary scheduling resumes after initialization.
    layer.setIntensity(2);
    expect(t.queue).toHaveLength(1);
    t.flush();
    expect(t.gpuDraw).toHaveBeenCalledTimes(1);
    layer.dispose();
  });

  it("explicit webgpu failure throws and disposes without drawing the deferred frame", async () => {
    const t = setup();
    const seam = gatedSeam("no-adapter");
    const pending = UkiboriDom.create(t.options(seam.gpu, "webgpu"));
    await seam.requested;
    t.invalidate(2);
    seam.release();
    await expect(pending).rejects.toThrow(/WebGPU requested but unavailable/);
    t.flush();
    expect(t.queue).toHaveLength(0);
    expect(t.cpu).not.toHaveBeenCalled();
    expect(t.gpuDraw).not.toHaveBeenCalled();
    expect(host.querySelectorAll("canvas")).toHaveLength(0);
  });

  it("dispose during initialization draws nothing and leaves no scheduled frame or GPU canvas", async () => {
    const t = setup();
    const seam = gatedSeam("device");
    const pending = UkiboriDom.create(t.options(seam.gpu));
    await seam.requested;
    t.invalidate(2);
    const layer = t.layers[0]!;
    layer.dispose();

    seam.release();
    const created = await pending;
    expect(created).toBe(layer);
    expect(t.queue).toHaveLength(0);
    expect(t.cpu).not.toHaveBeenCalled();
    expect(t.gpuDraw).not.toHaveBeenCalled();
    // No device is requested and no GPU canvas is re-created after dispose.
    expect(seam.device.submits).toHaveLength(0);
    expect(created.debugState().backend).toBe("cpu");
    expect(created.debugState().gpuFallbackReason).toContain("disposed");
    expect(host.querySelectorAll("canvas")).toHaveLength(0);
  });

  it("dispose while the device is being requested destroys the late device", async () => {
    const t = setup();
    const device = new MockFullDevice();
    const destroy = vi.fn();
    (device as unknown as { destroy: () => void }).destroy = destroy;
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    let deviceRequested!: () => void;
    const requested = new Promise<void>((resolve) => {
      deviceRequested = resolve;
    });
    const gpu: DomGpuSource = {
      async requestAdapter() {
        return {
          async requestDevice() {
            deviceRequested();
            await gate;
            return device as unknown as GpuPipelineDeviceLike;
          },
        };
      },
      getPreferredCanvasFormat: () => "rgba8unorm",
    };
    const pending = UkiboriDom.create(t.options(gpu));
    await requested;
    t.invalidate(1);
    t.layers[0]!.dispose();
    release();
    const layer = await pending;
    expect(destroy).toHaveBeenCalledTimes(1);
    expect(layer.debugState().backend).toBe("cpu");
    expect(t.queue).toHaveLength(0);
    expect(t.cpu).not.toHaveBeenCalled();
    expect(t.gpuDraw).not.toHaveBeenCalled();
    expect(host.querySelectorAll("canvas")).toHaveLength(0);
  });

  it("backend cpu keeps rendering through the scheduler immediately (no deferral)", async () => {
    const t = setup();
    const layer = await UkiboriDom.create({ ...t.options(gatedSeam("device").gpu), backend: "cpu" });
    expect(t.layers).toHaveLength(0);
    layer.scheduleRender();
    expect(t.queue).toHaveLength(1);
    t.flush();
    expect(t.cpu).toHaveBeenCalledTimes(1);
    layer.dispose();
  });
});

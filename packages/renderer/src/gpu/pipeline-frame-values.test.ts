import { describe, expect, it } from "vitest";
import { createScene } from "../scene";
import type { Scene, SceneInput } from "../scene";
import type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuComputePipelineLike,
  GpuLimitsLike,
  GpuPipelineLayoutLike,
  GpuShaderModuleLike,
} from "./height-pass";
import { GpuScenePipeline } from "./pipeline";
import type { GpuPipelineDeviceLike, GpuScenePipelineInput } from "./pipeline";
import type {
  GpuCanvasConfigurationLike,
  GpuCanvasContextLike,
  GpuPresentationLimitsLike,
  GpuRenderPassEncoderLike,
  GpuRenderPipelineLike,
  GpuTextureLike,
} from "./presentation-pass";
import type { GpuBufferLike } from "./uploader";
import { encodeScene, FRAME_VALUES_OFFSET, writeFrameValues } from "./encode";
import { classifyFrameValueChange, classifySceneChange, computeFrameKey, fingerprintScene } from "./dirty";
import { RENDER_QUALITY_TIERS } from "./quality";
import { revalidatePatchedScene, validatedHeaderFor, validateSceneOnce } from "./validate";
import { HEADER_SIZE } from "./layout";

// ---------------------------------------------------------------------------
// Memory-backed structural mock: every buffer keeps its bytes (writeBuffer
// honors the destination offset), every encoder logs its passes with the
// bound group identities, so two pipelines can be compared for IDENTICAL GPU
// inputs and IDENTICAL recorded work. Identical inputs + identical commands
// on the deterministic kernels => bit-identical output buffers (the real
// adapter check is the browser parity suite).
// ---------------------------------------------------------------------------

class MemBuffer implements GpuBufferLike {
  destroyed = false;
  readonly data: Uint8Array;
  constructor(
    readonly size: number,
    readonly usage: number,
    readonly label: string | undefined,
    readonly index: number,
  ) {
    this.data = new Uint8Array(size);
  }
  destroy(): void {
    this.destroyed = true;
  }
}

class LogEncoder {
  readonly log: string[] = [];
  beginComputePass(desc?: { timestampWrites?: unknown }) {
    this.log.push(`compute${desc?.timestampWrites ? "+ts" : ""}`);
    const log = this.log;
    return {
      setPipeline: (pipeline: { label?: string }) => log.push(`pipeline:${pipeline.label ?? "?"}`),
      setBindGroup: (_index: number, group: { id?: number }) => log.push(`group:${group.id ?? "?"}`),
      dispatchWorkgroups: (x: number, y = 1, z = 1) => log.push(`dispatch(${x},${y},${z})`),
      end: () => log.push("end"),
    };
  }
  beginRenderPass(): GpuRenderPassEncoderLike {
    this.log.push("render");
    const log = this.log;
    return {
      setPipeline: () => log.push("render:pipeline"),
      setBindGroup: () => log.push("render:group"),
      draw: (n: number) => log.push(`draw(${n})`),
      end: () => log.push("render:end"),
    };
  }
  finish(): { label?: string } {
    return { label: "frame" };
  }
}

class MemDevice {
  readonly limits: GpuLimitsLike & GpuPresentationLimitsLike = {
    maxStorageBufferBindingSize: 1 << 28,
    maxBufferSize: 1 << 28,
    maxUniformBufferBindingSize: 16 * 1024,
    maxComputeWorkgroupSizeX: 256,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupsPerDimension: 65535,
    maxStorageBuffersPerShaderStage: 8,
  };
  readonly lost = new Promise<unknown>(() => {});
  readonly created: MemBuffer[] = [];
  readonly encoders: LogEncoder[] = [];
  readonly submits: number[] = [];
  readonly writes: Array<{ buffer: MemBuffer; offset: number; byteLength: number }> = [];
  bindGroupCount = 0;
  private shaderLabels = 0;

  readonly queue = {
    writeBuffer: (buffer: GpuBufferLike, offset: number, source: Uint8Array): void => {
      const target = buffer as MemBuffer;
      target.data.set(source, offset);
      this.writes.push({ buffer: target, offset, byteLength: source.byteLength });
    },
    submit: (commandBuffers: readonly unknown[]): void => {
      this.submits.push(commandBuffers.length);
    },
  };

  createBuffer(desc: { size: number; usage: number; label?: string }): GpuBufferLike {
    const buffer = new MemBuffer(desc.size, desc.usage, desc.label, this.created.length);
    this.created.push(buffer);
    return buffer;
  }
  createShaderModule(desc: { code: string; label?: string }): GpuShaderModuleLike {
    return { label: desc.label ?? `module-${this.shaderLabels++}` };
  }
  createComputePipeline(desc: { label?: string; compute: { module: { label?: string } } }): GpuComputePipelineLike {
    return { label: desc.label ?? desc.compute.module.label };
  }
  createRenderPipeline(desc: { label?: string }): GpuRenderPipelineLike {
    return { label: desc.label };
  }
  createBindGroupLayout(desc: { label?: string }): GpuBindGroupLayoutLike {
    return { label: desc.label };
  }
  createPipelineLayout(desc: { label?: string }): GpuPipelineLayoutLike {
    return { label: desc.label };
  }
  createBindGroup(desc: { label?: string; entries: readonly GpuBindGroupEntryLike[] }): GpuBindGroupLike {
    this.bindGroupCount += 1;
    // the group's identity, expressed in creation-order buffer indices
    const id = desc.entries
      .map((entry) => {
        const buffer = (entry.resource as { buffer?: MemBuffer }).buffer;
        // a texture view (the composite's r32uint AA intermediate)
        return `${entry.binding}=${buffer !== undefined ? buffer.index : `tex${(entry.resource as unknown as { id: number }).id}`}`;
      })
      .join(",");
    return { label: desc.label, id } as GpuBindGroupLike;
  }
  readonly textures: Array<{ width: number; height: number; format: string; destroyed: boolean }> = [];
  /** the composite pass's r32uint AA intermediate */
  createTexture(desc: { size: readonly [number, number]; format: string }) {
    const id = this.textures.length;
    const texture = {
      width: desc.size[0],
      height: desc.size[1],
      format: desc.format,
      destroyed: false,
      createView: () => ({ label: `texture-${id}`, id }),
      destroy() {
        texture.destroyed = true;
      },
    };
    this.textures.push(texture);
    return texture;
  }
  createCommandEncoder(): LogEncoder {
    const encoder = new LogEncoder();
    this.encoders.push(encoder);
    return encoder;
  }
}

class MockContext implements GpuCanvasContextLike {
  readonly canvas = { width: 0, height: 0 };
  configure(_desc: GpuCanvasConfigurationLike): void {}
  unconfigure(): void {}
  getCurrentTexture(): GpuTextureLike {
    return { width: this.canvas.width, height: this.canvas.height, createView: () => ({ label: "view" }) } as GpuTextureLike;
  }
}

function setup() {
  const device = new MemDevice();
  const pipeline = new GpuScenePipeline(device as unknown as GpuPipelineDeviceLike, new MockContext(), "rgba8unorm");
  return { device, pipeline };
}

// ---------------------------------------------------------------------------

const BASE = {
  width: 96,
  height: 64,
  surfaces: [
    {
      id: "plate",
      position: { x: 8, y: 8 },
      size: { x: 48, y: 32 },
      elevation: 2,
      thickness: 2,
      shape: { kind: "roundedRect", radius: 4 },
      profile: { kind: "bevel" },
      material: "silicone",
      castsShadow: true,
      receivesShadow: true,
    },
    {
      id: "led",
      position: { x: 62, y: 20 },
      size: { x: 12, y: 12 },
      elevation: 4,
      thickness: 0,
      shape: { kind: "roundedRect", radius: 0 },
      profile: { kind: "flat" },
      material: "led",
      castsShadow: true,
      receivesShadow: true,
    },
  ],
  materials: {
    led: { baseColor: { r: 0.1, g: 0.1, b: 0.1 }, roughness: 0.8, metallic: 0, emissive: { r: 3, g: 1, b: 0.2 } },
  },
  light: { direction: { x: -0.6, y: -0.3, z: 0.74 }, intensity: 1, angularRadius: 0.1 },
} satisfies SceneInput;

/** BASE with different frame values (geometry/materials untouched). */
function frame(overrides: Partial<Pick<SceneInput, "light" | "exposure" | "environment">>): Scene {
  return createScene({ ...BASE, ...overrides });
}

const FRAME_VALUE_SEQUENCE: Array<Partial<Pick<SceneInput, "light" | "exposure" | "environment">>> = [
  {},
  { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1, angularRadius: 0.1 } },
  { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.1 } },
  { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.1, color: { r: 1, g: 0.8, b: 0.6 } } },
  { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.25 } },
  { light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.25 }, exposure: 1.4 },
  {
    light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.25 },
    exposure: 1.4,
    environment: { intensity: 0.6, diffuseIntensity: 0.5, specularIntensity: 0.3 },
  },
  // identical to the previous frame: fully retained on both paths
  {
    light: { direction: { x: 0.5, y: -0.2, z: 0.84 }, intensity: 1.7, angularRadius: 0.25 },
    exposure: 1.4,
    environment: { intensity: 0.6, diffuseIntensity: 0.5, specularIntensity: 0.3 },
  },
  { light: { direction: { x: -0.6, y: -0.3, z: 0.74 }, intensity: 1, angularRadius: 0.1 } },
];

const OPTIONS: Omit<GpuScenePipelineInput, "scene" | "dpr"> = {
  shadowOptions: { samples: 4 },
  compositeOptions: {
    emissive: { illumination: { radius: 16, intensity: 2 }, bloom: { radius: 8, threshold: 0.5 } },
    finish: { ambientOcclusion: { radius: 6, intensity: 1 }, antialias: true },
  },
};

/** Per-buffer label, size and a content hash (FNV-1a over every byte). */
function bufferContents(device: MemDevice): string[] {
  return device.created.map((buffer) => {
    let hash = 0x811c9dc5;
    const data = buffer.data;
    for (let i = 0; i < data.length; i++) {
      hash = Math.imul(hash ^ data[i], 0x01000193);
    }
    return `${buffer.label ?? "?"}#${buffer.size}:${(hash >>> 0).toString(16)}`;
  });
}

describe("GpuScenePipeline — frame-value fast path (geometryGeneration)", () => {
  it("produces the same reports, GPU inputs and recorded work as the normal path, frame by frame", { timeout: 60_000 }, () => {
    const fast = setup();
    const normal = setup();
    for (const dpr of [1, 2]) {
      for (const [index, values] of FRAME_VALUE_SEQUENCE.entries()) {
        const scene = frame(values);
        const a = fast.pipeline.render({ ...OPTIONS, scene, dpr, geometryGeneration: 7 });
        const b = normal.pipeline.render({ ...OPTIONS, scene, dpr });
        const label = `dpr ${dpr} frame ${index}`;
        expect(a.invalidation, label).toEqual(b.invalidation);
        expect(a.planning.mode, label).toBe(b.planning.mode);
        expect(a.planning.reason, label).toBe(b.planning.reason);
        expect(a.frame.dispatchCount, label).toBe(b.frame.dispatchCount);
        expect(a.frame.submissions, label).toBe(b.frame.submissions);
        if (index === 0) {
          // first frame at this DPR: the fast path cannot apply
          expect(a.sceneSource, label).toBe("encoded");
        } else {
          expect(a.sceneSource, label).toBe("frame-values");
          expect(b.sceneSource, label).toBe("retained");
          // only the changed header frame-value bytes are sent
          expect(a.upload.bytesUploaded, label).toBeLessThanOrEqual(64);
          expect(a.upload.bytesUploaded, label).toBe(b.upload.bytesUploaded);
          expect(a.upload.writeCalls, label).toBeLessThanOrEqual(1);
        }
        // every GPU buffer (scene sections, uniforms, retained intermediates)
        // holds byte-identical contents and the recorded commands match
        expect(bufferContents(fast.device), label).toEqual(bufferContents(normal.device));
        expect(fast.device.encoders.at(-1)?.log, label).toEqual(normal.device.encoders.at(-1)?.log);
      }
    }
    // the two pipelines did the same amount of GPU work overall
    expect(fast.device.submits).toEqual(normal.device.submits);
  });

  it("matches a fresh full encoding byte for byte after patching the header", () => {
    const { pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    const scene = frame(FRAME_VALUE_SEQUENCE[6]);
    const stats = pipeline.render({ ...OPTIONS, scene, dpr: 1, geometryGeneration: 1 });
    expect(stats.sceneSource).toBe("frame-values");
    // the retained bytes the stages consumed equal a fresh encoding exactly
    const consumed = pipeline.getSnapshot().heightPass.provenance.sceneBytes;
    expect(Array.from(consumed)).toEqual(Array.from(encodeScene(scene, 1).bytes));
  });

  it("falls back to the normal path on a generation, DPR or extent mismatch", () => {
    const { pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    // new generation: the caller signals a geometry change -> full encode
    const moved = createScene({ ...BASE, surfaces: [{ ...BASE.surfaces[0], position: { x: 10, y: 8 } }, BASE.surfaces[1]] });
    const geometry = pipeline.render({ ...OPTIONS, scene: moved, dpr: 1, geometryGeneration: 2 });
    expect(geometry.sceneSource).toBe("encoded");
    expect(geometry.invalidation.reasons).toContain("scene");
    // same generation but a different DPR -> normal path (viewport)
    const dpr = pipeline.render({ ...OPTIONS, scene: moved, dpr: 2, geometryGeneration: 2 });
    expect(dpr.sceneSource).toBe("encoded");
    expect(dpr.invalidation.reasons).toContain("viewport");
    // same generation, same DPR -> fast path again
    const light = pipeline.render({ ...OPTIONS, scene: createScene({ ...BASE, surfaces: moved.surfaces as SceneInput["surfaces"], light: { direction: { x: 0, y: 0, z: 1 }, intensity: 1 } }), dpr: 2, geometryGeneration: 2 });
    expect(light.sceneSource).toBe("frame-values");
    expect(light.invalidation.reasons).toContain("light-direction");
    // a different logical extent under the SAME generation is never trusted
    const resized = createScene({ ...BASE, width: 120, surfaces: moved.surfaces as SceneInput["surfaces"] });
    const extent = pipeline.render({ ...OPTIONS, scene: resized, dpr: 2, geometryGeneration: 2 });
    expect(extent.sceneSource).toBe("encoded");
    expect(extent.invalidation.reasons).toContain("viewport");
    // omitting the generation always takes the normal path
    const omitted = pipeline.render({ ...OPTIONS, scene: resized, dpr: 2 });
    expect(omitted.sceneSource).not.toBe("frame-values");
  });

  it("drops the fast path after a failed frame", () => {
    const { device, pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 3 });
    const original = device.createCommandEncoder.bind(device);
    let fail = true;
    device.createCommandEncoder = () => {
      if (fail) {
        fail = false;
        throw new Error("injected");
      }
      return original();
    };
    expect(() =>
      pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 3 }),
    ).toThrow(/injected/);
    const recovered = pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 3 });
    expect(recovered.sceneSource).toBe("encoded");
    expect(recovered.invalidation.reasons).toEqual(["first-frame"]);
  });

  it("rejects invalid frame values without corrupting the retained scene", () => {
    const { pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 4 });
    const bad = frame({});
    // a non-unit light direction slips past createScene only by mutation
    (bad.light.direction as { x: number }).x = 5;
    expect(() => pipeline.render({ ...OPTIONS, scene: bad, dpr: 1, geometryGeneration: 4 })).toThrow(/light direction/);
    const next = pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 4 });
    expect(next.invalidation.reasons).toEqual(["first-frame"]);
  });
});

describe("GpuScenePipeline — retained geometry-only GPU results", () => {
  /** compute dispatches recorded in the last frame, by pipeline label */
  function lastFramePipelines(device: MemDevice): string[] {
    return (device.encoders.at(-1)?.log ?? []).filter((entry) => entry.startsWith("pipeline:"));
  }
  function count(entries: string[], label: string): number {
    return entries.filter((entry) => entry === `pipeline:${label}`).length;
  }

  it("keeps the emissive light term, bloom horizontal pass, AO factor and shadow height pairs across light-only frames", () => {
    const { device, pipeline } = setup();
    const first = pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    const firstWork = lastFramePipelines(device);
    expect(first.shadow.packBuilds).toBe(1);
    const light = pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    expect(light.invalidation.reasons).toContain("light-direction");
    expect(light.shadow.packBuilds).toBe(0);
    // light-direction frame: shadow march and reconstruction, then the
    // composite render passes (lighting + AO apply, then AA + emissive apply
    // + bloom vertical) — but no AO factor, no light term and no bloom
    // horizontal pass
    // (the profile counts the shadow stage as one dispatch either way)
    expect(light.frame.dispatchCount).toBe(first.frame.dispatchCount - 5 /* height */ - 1 /* normal */ - 3 /* AO factor, light term, bloom horizontal */);
    // the recorded compute pipelines also drop the shadow pass's packed
    // height pairs (retained per height field)
    expect(lastFramePipelines(device).length).toBe(firstWork.length - 10);
    expect(count(lastFramePipelines(device), "ukibori-shadow-sweep")).toBe(1);
    expect(count(lastFramePipelines(device), "ukibori-shadow-pack")).toBe(0);
  });

  it("invalidates each retained result by its own inputs", () => {
    const { pipeline } = setup();
    const base = pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1 });
    const steady = base.frame.dispatchCount;
    // exposure: only the bloom horizontal pass depends on it
    const exposure = pipeline.render({ ...OPTIONS, scene: frame({ exposure: 1.3 }), dpr: 1 });
    expect(exposure.invalidation.reasons).toEqual(["environment"]);
    // phase 2-2: lighting, AO apply, AA, emissive apply and bloom vertical
    // are the composite render pass(es); the only compute dispatch left is
    // the (exposure-dependent) bloom horizontal pass
    expect(exposure.frame.dispatchCount).toBe(1);
    // light color: nothing retained is affected
    const color = pipeline.render({ ...OPTIONS, scene: frame({ exposure: 1.3, light: { ...BASE.light!, color: { r: 0.5, g: 1, b: 1 } } }), dpr: 1 });
    expect(color.invalidation.reasons).toEqual(["light-color"]);
    expect(color.frame.dispatchCount).toBe(0);
    // material values: the light term and the bloom horizontal pass re-run
    const recolored = createScene({
      ...BASE,
      exposure: 1.3,
      light: { ...BASE.light!, color: { r: 0.5, g: 1, b: 1 } },
      materials: { led: { ...BASE.materials!.led, emissive: { r: 1, g: 3, b: 0.2 } } },
    });
    const material = pipeline.render({ ...OPTIONS, scene: recolored, dpr: 1 });
    expect(material.invalidation.reasons).toEqual(["material-values"]);
    expect(material.sceneSource).toBe("retained");
    expect(material.frame.dispatchCount).toBe(2 /* light term, bloom horizontal */);
    // normal options: the light term reads the normals
    const normals = pipeline.render({ ...OPTIONS, scene: recolored, dpr: 1, normalOptions: { normalScale: 2 } });
    expect(normals.invalidation.reasons).toEqual(["normal-options"]);
    expect(normals.frame.dispatchCount).toBe(1 /* normal */ + 1 /* light term */);
    // geometry: everything is rebuilt
    const moved = createScene({ ...BASE, surfaces: [{ ...BASE.surfaces[0], elevation: 3 }, BASE.surfaces[1]] });
    const geometry = pipeline.render({ ...OPTIONS, scene: moved, dpr: 1 });
    expect(geometry.invalidation.reasons).toContain("scene");
    expect(geometry.frame.dispatchCount).toBe(steady);
    expect(geometry.shadow.packBuilds).toBe(1);
  });

  it("phase 2-2: a light-only frame writes no full-resolution color buffer (composite render passes only)", () => {
    const { device, pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    const created = device.created.length;
    const light = pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    const log = device.encoders.at(-1)!.log;
    // compute work: only the shadow sweep and its reconstruction; no
    // lighting, AO apply, AA, emissive apply or bloom vertical kernels
    const computePipelines = log.filter((entry) => entry.startsWith("pipeline:"));
    expect(computePipelines.length).toBeGreaterThan(0);
    expect(computePipelines.every((entry) => entry.startsWith("pipeline:ukibori-shadow-") || entry === "pipeline:ukibori-reconstruction-pass")).toBe(true);
    // AA on: lighting + AO into the r32uint intermediate, then AA + effects
    // + floor into the swapchain
    expect(log.filter((entry) => entry === "render")).toHaveLength(2);
    expect(log.filter((entry) => entry === "draw(3)")).toHaveLength(2);
    expect(light.lighting.workgroupCountX).toBe(0);
    expect(pipeline.getSnapshot().lightingPass).toBeNull();
    expect(pipeline.getSnapshot().presentationPass.renderPasses).toBe(2);
    // nothing new allocated on the steady path
    expect(device.created.length).toBe(created);
    // without anti-aliasing the whole chain is ONE render pass
    pipeline.render({ ...OPTIONS, compositeOptions: { ...OPTIONS.compositeOptions, finish: { ambientOcclusion: { radius: 6, intensity: 1 } } }, scene: frame(FRAME_VALUE_SEQUENCE[2]), dpr: 1, geometryGeneration: 1 });
    expect(device.encoders.at(-1)!.log.filter((entry) => entry === "render")).toHaveLength(1);
    expect(pipeline.getSnapshot().presentationPass.renderPasses).toBe(1);
  });

  it("reuses bind groups across steady light-only frames", () => {
    const { device, pipeline } = setup();
    pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    const groups = device.bindGroupCount;
    const writes = device.writes.length;
    pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[2]), dpr: 1, geometryGeneration: 1 });
    pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    expect(device.bindGroupCount).toBe(groups);
    expect(device.writes.length).toBeGreaterThan(writes);
    expect(device.submits.at(-1)).toBe(1);
  });
});

describe("frame-value encoding and classification helpers", () => {
  it("writeFrameValues reproduces encodeScene's header frame values", () => {
    const scene = frame(FRAME_VALUE_SEQUENCE[6]);
    const encoded = encodeScene(scene, 1.5).bytes;
    const header = new Uint8Array(HEADER_SIZE);
    writeFrameValues(new DataView(header.buffer), scene);
    expect(Array.from(header.subarray(FRAME_VALUES_OFFSET, HEADER_SIZE))).toEqual(
      Array.from(encoded.subarray(FRAME_VALUES_OFFSET, HEADER_SIZE)),
    );
  });

  it("classifyFrameValueChange agrees with classifySceneChange on header-only edits", () => {
    const a = encodeScene(frame({}), 1).bytes;
    for (const values of FRAME_VALUE_SEQUENCE) {
      const b = encodeScene(frame(values), 1).bytes;
      expect(classifyFrameValueChange(a, b)).toEqual(classifySceneChange(a, b));
    }
  });

  it("fingerprintScene with a reused body fingerprint equals a full fingerprint", () => {
    const a = encodeScene(frame({}), 1).bytes;
    const b = encodeScene(frame(FRAME_VALUE_SEQUENCE[2]), 1).bytes;
    const body = fingerprintScene(a).split("|")[1];
    expect(fingerprintScene(b, body)).toBe(fingerprintScene(b));
    expect(fingerprintScene(b)).not.toBe(fingerprintScene(a));
  });

  it("trusts only issued validation tokens for the exact bytes", () => {
    const bytes = encodeScene(frame({}), 1).bytes;
    const token = validateSceneOnce(bytes);
    expect(validatedHeaderFor(bytes, token)).toBe(token.header);
    // a forged token is never trusted: the bytes are validated again
    const forged = { bytes, header: { ...token.header, surfaceCount: 99 } };
    expect(validatedHeaderFor(bytes, forged).surfaceCount).toBe(2);
    // a token for other bytes is ignored too
    const copy = bytes.slice();
    expect(validatedHeaderFor(copy, token)).not.toBe(token.header);
    // patching a frame value revalidates only the patched fields
    new DataView(bytes.buffer).setFloat32(80, 3, true);
    const patched = revalidatePatchedScene(token, false);
    expect(patched.header.lightIntensity).toBe(3);
    expect(validatedHeaderFor(bytes, token)).not.toBe(token.header); // revoked
    new DataView(bytes.buffer).setFloat32(80, -1, true);
    expect(() => revalidatePatchedScene(patched, false)).toThrow(/light intensity/);
  });
});

describe("GpuScenePipeline — disposal of the new allocations", () => {
  it("destroys every buffer it created, including the debug sink and retained intermediates", () => {
    for (const options of [OPTIONS, {}]) {
      const { device, pipeline } = setup();
      pipeline.render({ ...options, scene: frame({}), dpr: 1, geometryGeneration: 1 });
      pipeline.render({ ...options, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
      pipeline.dispose();
      expect(device.created.filter((buffer) => !buffer.destroyed).map((buffer) => buffer.label ?? `#${buffer.index}`)).toEqual([]);
      // the composite pass's AA intermediate (only with anti-aliasing)
      expect(device.textures.length).toBe(options === OPTIONS ? 1 : 0);
      expect(device.textures.every((texture) => texture.destroyed)).toBe(true);
    }
  });

  it("destroys every buffer after a failed frame too", () => {
    const { device, pipeline } = setup();
    pipeline.render({ scene: frame({}), dpr: 1 });
    const original = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = () => {
      device.createCommandEncoder = original;
      throw new Error("injected");
    };
    expect(() => pipeline.render({ scene: frame({}), dpr: 1, shadowOptions: { bias: 0.3 } })).toThrow(/injected/);
    pipeline.dispose();
    expect(device.created.filter((buffer) => !buffer.destroyed).map((buffer) => buffer.label ?? `#${buffer.index}`)).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Phase 3-2 interactive quality tiers
// ---------------------------------------------------------------------------

describe("GpuScenePipeline — phase 3-2 quality tiers", () => {
  const lastLog = (device: MemDevice) => device.encoders.at(-1)?.log ?? [];
  const pipelines = (device: MemDevice) => lastLog(device).filter((entry) => entry.startsWith("pipeline:"));

  it("a full-quality input is exactly the input without `quality` (keys, GPU inputs, commands)", () => {
    const plain = setup();
    const full = setup();
    for (const [index, values] of FRAME_VALUE_SEQUENCE.entries()) {
      const scene = frame(values);
      const a = plain.pipeline.render({ ...OPTIONS, scene, dpr: 2, geometryGeneration: 3 });
      const b = full.pipeline.render({ ...OPTIONS, scene, dpr: 2, geometryGeneration: 3, quality: RENDER_QUALITY_TIERS.full });
      expect(b.invalidation, `frame ${index}`).toEqual(a.invalidation);
      expect(b.quality).toEqual({ shadowScale: 1, bloomStride: 1 });
      expect(bufferContents(full.device), `frame ${index}`).toEqual(bufferContents(plain.device));
      expect(full.device.encoders.at(-1)?.log, `frame ${index}`).toEqual(plain.device.encoders.at(-1)?.log);
    }
    const scene = encodeScene(frame({}), 2);
    expect(computeFrameKey(scene, { ...OPTIONS, dpr: 2, quality: RENDER_QUALITY_TIERS.full })).toEqual(
      computeFrameKey(scene, { ...OPTIONS, dpr: 2 }),
    );
  });

  it("a tier change is an option change: geometry retained, decimated shadow kernels, no reconstruction", () => {
    const { device, pipeline } = setup();
    // hard shadows with reconstruction: the full tier runs the refinement
    const hard = { ...OPTIONS, shadowOptions: { samples: 1 as const, reconstruction: { enabled: true, radius: 2 } } };
    const first = pipeline.render({ ...hard, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    expect(first.reconstructionActive).toBe(true);
    const medium = pipeline.render({ ...hard, scene: frame({}), dpr: 1, geometryGeneration: 1, quality: RENDER_QUALITY_TIERS.medium });
    expect(medium.sceneSource).toBe("frame-values");
    expect(medium.invalidation.reasons).toEqual(["shadow-options", "composite-options"]);
    expect(medium.invalidation.executed).not.toContain("height");
    expect(medium.invalidation.executed).not.toContain("normal");
    expect(medium.quality).toEqual({ shadowScale: 2, bloomStride: 2 });
    expect(medium.reconstructionActive).toBe(false);
    expect(medium.shadow.packBuilds).toBe(1);
    const used = pipelines(device);
    expect(used).toContain("pipeline:ukibori-shadow-pack-decimated");
    expect(used).toContain("pipeline:ukibori-shadow-sweep");
    expect(used).toContain("pipeline:ukibori-shadow-finalize-decimated");
    expect(used).toContain("pipeline:ukibori-shadow-upsample");
    expect(used).not.toContain("pipeline:ukibori-shadow-finalize");
    expect(pipeline.getSnapshot().shadowPass.lastDispatch.sweepScale).toBe(2);
    expect(pipeline.getSnapshot().shadowPass.decimation).toBe(1);
    expect(pipeline.getSnapshot().reconstructionPass).toBeNull();
    // a light move at the same tier keeps the decimated pairs
    const moved = pipeline.render({ ...hard, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1, quality: RENDER_QUALITY_TIERS.medium });
    expect(moved.invalidation.reasons).toContain("light-direction");
    expect(moved.invalidation.reasons).not.toContain("composite-options");
    expect(moved.shadow.packBuilds).toBe(0);
    // back to full: the full-resolution kernels and the reconstruction again,
    // and the full-resolution pairs were retained all along
    const back = pipeline.render({ ...hard, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    expect(back.invalidation.reasons).toEqual(["shadow-options", "composite-options"]);
    expect(back.reconstructionActive).toBe(true);
    expect(back.shadow.packBuilds).toBe(0);
    expect(pipelines(device)).toContain("pipeline:ukibori-shadow-finalize");
    expect(pipelines(device)).not.toContain("pipeline:ukibori-shadow-upsample");
    expect(pipeline.getSnapshot().shadowPass.lastDispatch.sweepScale).toBe(1);
  });

  it("the full frame after a lighter tier records exactly the commands of an uninterrupted full pipeline", () => {
    const toggled = setup();
    const steady = setup();
    toggled.pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    toggled.pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1, quality: RENDER_QUALITY_TIERS.low });
    toggled.pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    steady.pipeline.render({ ...OPTIONS, scene: frame({}), dpr: 1, geometryGeneration: 1 });
    steady.pipeline.render({ ...OPTIONS, scene: frame(FRAME_VALUE_SEQUENCE[1]), dpr: 1, geometryGeneration: 1 });
    // same full-quality kernels, in the same order (bind-group identities
    // differ only by the decimated tier's extra allocations)
    expect(pipelines(toggled.device)).toEqual(pipelines(steady.device));
    expect(pipelines(toggled.device)).toContain("pipeline:ukibori-shadow-finalize");
  });

  it("debugGpuRepeat repeats the shadow stage and the composite with identical GPU inputs", () => {
    const once = setup();
    const thrice = setup();
    for (const values of FRAME_VALUE_SEQUENCE.slice(0, 3)) {
      const scene = frame(values);
      const a = once.pipeline.render({ ...OPTIONS, scene, dpr: 1, geometryGeneration: 1 });
      const r = thrice.pipeline.render({ ...OPTIONS, scene, dpr: 1, geometryGeneration: 1, debugGpuRepeat: 3 });
      // not part of the frame key
      expect(r.invalidation).toEqual(a.invalidation);
    }
    const count = (device: MemDevice, label: string) => lastLog(device).filter((entry) => entry === `pipeline:${label}`).length;
    expect(count(thrice.device, "ukibori-shadow-sweep")).toBe(3 * count(once.device, "ukibori-shadow-sweep"));
    expect(lastLog(thrice.device).filter((e) => e === "render").length).toBe(3 * lastLog(once.device).filter((e) => e === "render").length);
    expect(bufferContents(thrice.device)).toEqual(bufferContents(once.device));
  });
});

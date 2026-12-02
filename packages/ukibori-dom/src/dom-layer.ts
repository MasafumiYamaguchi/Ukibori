import { parseBasePlaneColor, measureBasePlaneRegion } from "./base-plane";
import type { BasePlaneOptions, PointLightOptions } from "ukibori-renderer";
import {
  DEFAULT_ENVIRONMENT_INTENSITY,
  DEFAULT_ENVIRONMENT_SHARE,
  DEFAULT_EXPOSURE,
  DEFAULT_LIGHT_DIRECTION,
  GpuScenePipeline,
  composeSdfHeightField,
  encodeScene, classifySceneChange, shadePreparedFields,
  lightScene,
  normalizeVec3,
  sanitizeEmissiveEffects, emissiveEffectsActive, scaleEmissiveEffects, renderEmissiveEffects,
  applyFinish, sanitizeFinish, scaleFinish, finishActive, createFinishCache,
  sanitizeCompositeOptions,
} from "ukibori-renderer";
import { AdaptiveQualityController, renderQualityForTier } from "./adaptive-quality";
import type { AdaptiveQualitySetting, AdaptiveQualityTier } from "./adaptive-quality";
import type {
  GpuCanvasContextLike,
  GpuPipelineDeviceLike,
  GpuScenePipelineFrameStats,
  GpuTimestampFrameResult,
  HostBuffer,
  LightingBuffers,
  LinearRgb,
  Material,
} from "ukibori-renderer";
import { computeRegion, renderTargetSize, sanitizeDpr, scaleShadowOptions } from "./coords";
import { linearRgbEqual, readOpaqueComputedTextColor } from "./computed-text-color";
import { compositeSurfaceImage } from "./compositor";
import { geometriesEqual, measureSurfaceElement } from "./measure";
import { OverlayCanvas, isManagedMutation, restorePhysicalInk, restoreSurface, suppressPhysicalInk, suppressSurface } from "./overlay";
import type { Overlay } from "./overlay";
import { SurfaceRegistry, assertValidId } from "./registry";
import type { SurfaceEntry } from "./registry";
import { buildScene, withSceneFrameValues } from "./scene-builder";
import { SvgPathRasterCache } from "./svg-path";
import type {
  CompositeOptions,
  DomBackend,
  DomDebugState,
  DomEnvironmentState,
  DomGpuFrameState,
  DomLightState,
  DomRenderPhases,
  DomShadowOptions,
  DomSurfaceOptions,
} from "./types";

/**
 * UkiboriDom — the DOM integration layer (#20).
 *
 * Owns the retained DOM registry, the renderer scene, the non-interactive
 * overlay canvas and the invalidation observers. The browser DOM stays
 * authoritative for layout / semantics / accessibility / text / forms /
 * focus / pointer & keyboard interaction; UkiboriDom only adds the physical
 * rendering layer and never replaces the DOM it observes.
 *
 * Synchronization model (no whole-document rescan, no per-frame rescan):
 *
 * - register/unregister: retained scene nodes are added/removed (mount /
 *   unmount)
 * - ResizeObserver: a registered element's layout changed -> node dirty
 * - document-level MutationObserver: ANY DOM mutation can move/resize a
 *   registered element through ancestors or siblings (style, class, inserted
 *   nodes, text), so all nodes are marked dirty conservatively; the render
 *   re-measures and SKIPS when geometry is unchanged. #59: surfaces in the
 *   retained BAKED state (registered with a `bakeId` and already measured)
 *   are excluded from this conservative invalidation until explicitly
 *   invalidated (`invalidateBake`) or actually changed (ResizeObserver /
 *   option update)
 * - scroll (capture): node dirty, re-measured on the next render; with
 *   document-relative scene coordinates ordinary page scroll leaves geometry
 *   unchanged and the render is skipped. #59: baked surfaces are INCLUDED —
 *   although ordinary document scroll cannot change document-relative
 *   geometry, nested scroll containers, `position: sticky` and transformed /
 *   scroll-dependent layout CAN change `getBoundingClientRect()` under a
 *   scroll event, so correctness wins over the measurement skip (the
 *   unchanged-geometry retained path still skips the renderer)
 * - viewport resize: node dirty + scene dirty (devicePixelRatio may have
 *   changed). #59: baked surfaces are included (forced rebake — stale
 *   geometry is never acceptable)
 * - font load (`document.fonts` loadingdone): node dirty + scene dirty.
 *   #59: baked surfaces are included (font-dependent geometry)
 * - light / intensity / environment / exposure / shadow / compositing /
 *   light-position updates: scene dirty only (frame values). On the GPU path
 *   such a frame reuses the retained scene geometry and keeps the geometry
 *   generation, so the pipeline patches only the header frame values
 * - materials / dpr / margin / base plane / surface options: scene dirty AND
 *   geometry dirty (`buildScene` runs again and the generation advances)
 *
 * All invalidation coalesces through a single rAF-throttled `render()`.
 *
 * ## Backends
 *
 * The SYNCHRONOUS constructor is always the CPU reference path (existing
 * tests/compatibility contract) and never touches `navigator.gpu`. The ASYNC
 * `UkiboriDom.create()` path additionally wires the #29/#31
 * `GpuScenePipeline` when `backend` is `"auto"` (WebGPU first, honest CPU
 * fallback) or `"webgpu"` (WebGPU only; throws when unavailable). On the GPU
 * path the pipeline presents DIRECTLY to the overlay's dedicated WebGPU
 * canvas — no readback, no 2D copy, no host pixel copies — while the overlay
 * RETAINS its separate Canvas2D canvas so a GPU init/render/device-loss
 * failure can switch ONCE to the CPU path without acquiring incompatible
 * contexts on the same canvas. The fallback is never retried; the reason is
 * reported in `debugState().gpuFallbackReason` (and to `onError` on render
 * failure).
 */

/**
 * The minimal GPU adapter surface the layer needs (structural: the real
 * `GPUAdapter` satisfies it; the cast happens at the `navigator.gpu`
 * boundary, mirroring the renderer's own harness casts). A test seam can
 * supply a mock instead of `navigator.gpu`.
 */
export interface DomGpuAdapterLike {
  readonly features?: { has(feature: string): boolean };
  requestDevice(descriptor?: {
    readonly requiredFeatures?: readonly string[];
  }): Promise<GpuPipelineDeviceLike & { destroy?: () => void }>;
}

/**
 * GPU acquisition source: the `navigator.gpu`-equivalent surface used by the
 * async backend paths. Tests inject a fake via `options.gpu`.
 */
export interface DomGpuSource {
  requestAdapter(): Promise<DomGpuAdapterLike | null>;
  getPreferredCanvasFormat(): "rgba8unorm" | "bgra8unorm";
}

export interface UkiboriDomOptions {
  /** backend policy for the ASYNC `UkiboriDom.create()` path (default
   * "auto"). The synchronous constructor is always CPU: it never touches
   * `navigator.gpu`, `"webgpu"` throws there (async creation is required),
   * and `"auto"` there means the constructor alone will not attempt the GPU
   * (call `create()` for the GPU-capable lifecycle). */
  backend?: DomBackend;
  /** test seam replacing `navigator.gpu` on the async GPU paths */
  gpu?: DomGpuSource;
  /**
   * Opt into per-frame WebGPU timestamp queries (default false). When true,
   * the async create path requests `timestamp-query` only if advertised and
   * exposes resolved pass timings through `debugState().gpuFrame.gpuTiming`.
   * Unsupported/failed feature negotiation falls back to an ordinary WebGPU
   * device; rendering never fails merely because profiling is unavailable.
   */
  gpuProfiling?: boolean;
  light?: Partial<DomLightState>;
  /** shared environment illumination (#22): uniform, intensity 0 = off; the
   * diffuse/specular shares independently zero out each term */
  environment?: Partial<DomEnvironmentState>;
  /** exposure multiplier applied before sRGB encoding (#22) */
  exposure?: number;
  /** material overrides keyed by ref; built-in presets fill the gaps */
  materials?: Record<string, Material>;
  /** cast-shadow pass options forwarded to the renderer (#17) */
  shadow?: DomShadowOptions;
  /** Opaque sRGB #rgb/#rrggbb/rgb()/rgba() stage albedo. Opts into a physical matte floor. */
  basePlaneColor?: string;
  /**
   * Places the light at a finite position: CSS px from the stage's padding-box
   * origin, `z` above the base plane. Direct lighting then varies per pixel
   * (falloff and a highlight under the light). Cast shadows keep
   * `light.direction`; aim it from the stage toward this position.
   */
  lightPosition?: DomLightPosition;
  /** compositor mapping (translucent shadows unless a physical floor is enabled) */
  compositing?: CompositeOptions;
  /** scene-region margin reserved for cast shadows (CSS px, default 64) */
  margin?: number;
  /** fixed device-pixel-ratio, or a provider; default `window.devicePixelRatio` */
  dpr?: number | (() => number);
  overlay?: {
    /**
     * The stage element: the container of the registered surfaces. The
     * overlay canvas is inserted as its first child (so it paints inside
     * the stage's stacking context — above opaque ancestor backgrounds,
     * below the surfaces) and the stage receives the managed
     * `data-ukibori-stage` attribute (`isolation: isolate`, no layout
     * effect). Defaults to `document.body`; for the opaque-container case
     * pass the element that wraps your surfaces.
     */
    stage?: Element;
    /** overlay z-index (default -1: below the stage's in-flow content) */
    zIndex?: number;
    /** test seam: supply a fake overlay instead of a real canvas */
    factory?: () => Overlay;
  };
  /** scheduler for the render loop (default `requestAnimationFrame`) */
  schedule?: (cb: () => void) => void;
  /** error reporter (default `console.error`); render failures do not throw */
  onError?: (error: unknown) => void;
  /** wire DOM observers (default true; `false` also skips creating the
   * ResizeObserver / MutationObserver instances) */
  observe?: boolean;
  /**
   * Phase 3-2 adaptive quality (WebGPU path only; default `true`). While the
   * light / intensity / environment / exposure / light position change and
   * the GPU does not fit the display's frame budget, frames render at a
   * lighter tier (a decimated shadow sweep, a strided bloom gather); `settleMs`
   * (default 150) after the last such frame one full-quality frame is drawn.
   * Geometry and static frames are always full quality, and a GPU that fits
   * the budget never leaves the full tier. `false` = always full quality;
   * `{ tier }` = render EVERY GPU frame at that tier (testing / debugging).
   * See `debugState().adaptiveQuality`.
   */
  adaptiveQuality?: AdaptiveQualitySetting;
}

const DEFAULT_MARGIN = 64;
const DEFAULT_INTENSITY = 1;
/**
 * DPR handed to the GPU encoder when rendering a DOM scene.
 *
 * The DOM layer's `buildScene` applies the dpr similarity transform EXACTLY
 * ONCE: the scene grid is `floor(region.w * dpr)` texels and every surface
 * length is already scaled by dpr (raster/device-pixel space). The GPU
 * encoder, in contrast, expects a LOGICAL CSS-space scene and derives its
 * render extent as `floor(scene.width * dpr)` — feeding it the display dpr
 * would scale twice and present a DPR²-sized frame that the overlay would
 * then have to shrink AFTER presentation (discarding it). Encoding at DPR 1
 * keeps the GPU extent identical to the CPU oracle's grid for the same
 * scene, and the WGSL texel-center mapping `(tx + 0.5) / 1` samples the
 * device-pixel scene coordinates directly.
 */
const SCENE_IS_DEVICE_SPACE_DPR = 1;
/** Bounded diagnostic history for silent WebGPU failures (`uncapturederror`). */
const MAX_GPU_DIAGNOSTICS = 16;
/** Finite light position in CSS px relative to the stage padding box. */
export interface DomLightPosition { x: number; y: number; z: number }

function sanitizeLightPosition(position: DomLightPosition | undefined): DomLightPosition | undefined {
  if (!position) return undefined;
  const { x, y, z } = position;
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && z > 0 ? { x, y, z } : undefined;
}

/**
 * Document-level observer config: ANY DOM mutation (attributes, child lists,
 * text) anywhere can move or resize a registered element through ancestors
 * and siblings, so the layer invalidates conservatively via `markAllDirty`
 * and lets the rAF-coalesced render skip when geometry is unchanged. No
 * per-frame rescanning.
 *
 * #59 bake policy: the conservative invalidation EXCLUDES surfaces in the
 * retained baked state (`markAllDirty()` defaults to `includeBaked = false`).
 * A baked subtree is re-measured only through an explicit
 * `invalidateBake(bakeId)` (which cascades into nested boundaries), a bake
 * boundary rebake (a ResizeObserver event on any boundary member), an option
 * update, or a forced invalidation (scroll / window resize / font load /
 * `invalidate()`).
 */
const MUTATION_CONFIG: MutationObserverInit = {
  attributes: true,
  childList: true,
  subtree: true,
  characterData: true,
};

export class UkiboriDom {
  readonly registry: SurfaceRegistry;
  private readonly overlay: Overlay;
  private readonly scheduler: (cb: () => void) => void;
  private readonly onError: (error: unknown) => void;
  private readonly gpuSource: DomGpuSource;
  private readonly gpuProfiling: boolean;
  private margin: number;
  private dprSource: number | (() => number) | undefined;
  private compositeOptions: CompositeOptions;
  private basePlane: BasePlaneOptions | undefined;
  private lightPosition: DomLightPosition | undefined;
  /** CPU path: occlusion field retained while the height field is unchanged. */
  private readonly finishCache = createFinishCache();
  /** Scene-space point light of the frame being rendered. */
  private framePointLight: PointLightOptions | undefined;
  private readonly stage: Element | null;
  private shadowOptions: DomShadowOptions;
  /** Per-layer SVG mask ownership prevents cache retention after dispose. */
  private readonly svgPathCache = new SvgPathRasterCache();

  private light: DomLightState;
  private environment: DomEnvironmentState;
  private exposure: number;
  private materials: Record<string, Material> | undefined;
  private cpuPreviousScene: ReturnType<typeof buildScene> | null = null;
  private cpuPreviousShadowKey = "";

  private readonly resizeObserver: ResizeObserver | null;
  private readonly mutationObserver: MutationObserver | null;

  private renderScheduled = false;
  private disposed = false;
  /** Something that feeds the next frame changed (geometry or frame values). */
  private sceneDirty = true;
  private forceRender = true;
  /**
   * Phase-1 geometry generation (see `GpuScenePipelineInput.geometryGeneration`).
   *
   * `geometryDirty` is raised by everything that can change what `buildScene`
   * produces apart from the frame values (light / environment / exposure):
   * surface registration, surface options (shape and mask objects, including
   * an in-place `MaskSource.alpha` edit announced through `updateSurface`),
   * measured geometry, delegated-ink color/visibility, materials, dpr, margin,
   * base plane, stage resize, viewport resize and font loads. The render
   * additionally compares the region and dpr of the retained build.
   *
   * While it stays clear, a GPU frame reuses `geometryScene` (only the frame
   * values are replaced, no `buildScene` / `createScene` validation) and
   * hands the pipeline the SAME `geometryGeneration`, which lets the pipeline
   * skip encode / fingerprint / diff and patch only the header frame values.
   * Every `buildScene` advances the generation.
   */
  private geometryDirty = true;
  private geometryGeneration = 0;
  private geometryScene: ReturnType<typeof buildScene> | null = null;
  private geometryRegion: { x: number; y: number; w: number; h: number } | null = null;
  private geometryDpr = 0;

  /** the #29/#31 pipeline while the WebGPU path is active (null = CPU path) */
  private gpuPipeline: GpuScenePipeline | null = null;
  /** Device requested by this layer, therefore also owned and destroyed by it. */
  private gpuDevice: (GpuPipelineDeviceLike & { destroy?: () => void }) | null = null;
  /** one-shot GPU attempt: a fallback is never retried (honest "switch once") */
  private gpuAttempted = false;
  private gpuFallbackReason: string | null = null;
  private lastGpuFrame: DomGpuFrameState | null = null;
  /** bounded history of device `uncapturederror` messages (silent-failure seam) */
  private gpuDiagnostics: string[] = [];

  private lastRegion: { x: number; y: number; w: number; h: number } | null = null;
  private lastDpr = 1;
  private lastRenderSize: { width: number; height: number } | null = null;
  private lastRenderMs = 0;
  /** #46 debug seam: wall-clock ms of the last render's DOM measurement loop */
  private lastMeasureMs = 0;
  /** #46 debug seam: wall-clock ms of the last render's scene build */
  private lastSceneBuildMs = 0;
  /** #46 debug seam: entries measured by the last render's measurement loop */
  private lastMeasuredEntries = 0;
  /**
   * #59 debug seam: baked-surface re-measures (rebakes) performed by the last
   * render's measurement loop. 0 = the frame was dynamic-only or skipped.
   */
  private lastRebakeSurfaceCount = 0;
  /**
   * #46 frame-local provenance: monotonically increasing serials so a
   * consumer can tell whether THIS render attempt actually ran the
   * measurement loop / scene build (a skipped or retained render must not
   * inherit stale previous-frame timings).
   */
  private renderSerial = 0;
  private measureSerial = 0;
  private sceneBuildSerial = 0;
  /**
   * #46 frame-local provenance: advances ONLY when the GPU pipeline's
   * render() is actually invoked (never on the async gpuTiming readback,
   * which replaces `lastGpuFrame` without advancing any render serial).
   */
  private gpuRenderSerial = 0;
  /** Debug statistics only: host phase breakdown of the last render() call. */
  private lastRenderPhases: DomRenderPhases = emptyRenderPhases();
  /** Phase 3-2 adaptive quality (decision logic in `adaptive-quality.ts`). */
  private readonly adaptive: AdaptiveQualityController;
  /** a frame value (light / intensity / environment / exposure / light position) changed since the last paint */
  private interactiveDirty = false;
  /** the scheduled render is the full-quality settle redraw */
  private settleRequested = false;
  private settleTimer: ReturnType<typeof setTimeout> | null = null;
  /** frame time of the last interactive render (interval samples) */
  private lastInteractiveAt: number | null = null;
  /** rAF timestamp of the render being run by the scheduler (null otherwise) */
  private scheduledFrameTime: number | null = null;
  /** whether the render loop is the default rAF scheduler (enables the refresh probe) */
  private readonly defaultSchedule: boolean;
  /** benchmark-only slow-GPU emulation (`debugSetGpuRepeat`) */
  private debugGpuRepeat = 1;
  private lastBuffers: LightingBuffers | null = null;
  private lastObjectId: HostBuffer | null = null;

  constructor(options: UkiboriDomOptions = {}) {
    if (options.backend === "webgpu") {
      throw new TypeError(
        "UkiboriDom: the synchronous constructor is CPU-only; WebGPU requires the async UkiboriDom.create() path",
      );
    }
    this.gpuSource = options.gpu ?? defaultGpuSource();
    this.gpuProfiling = options.gpuProfiling === true;
    this.registry = new SurfaceRegistry();
    this.scheduler = options.schedule ?? defaultScheduler;
    this.defaultSchedule = options.schedule === undefined;
    this.adaptive = new AdaptiveQualityController(() => performance.now(), options.adaptiveQuality);
    this.onError = options.onError ?? ((error) => console.error(error));
    const margin = options.margin;
    this.margin =
      typeof margin === "number" && Number.isFinite(margin) && margin >= 0
        ? margin
        : DEFAULT_MARGIN;
    this.dprSource = options.dpr;
    this.compositeOptions = options.compositing ?? {};
    this.basePlane = parseBasePlaneColor(options.basePlaneColor);
    this.lightPosition = sanitizeLightPosition(options.lightPosition);
    this.stage = options.overlay?.stage ?? (typeof document === "undefined" ? null : document.body);
    this.shadowOptions = options.shadow ?? {};
    this.light = {
      direction: normalizeVec3(
        options.light?.direction ?? DEFAULT_LIGHT_DIRECTION,
        DEFAULT_LIGHT_DIRECTION,
      ),
      intensity:
        Number.isFinite(options.light?.intensity) && (options.light?.intensity ?? 0) >= 0
          ? (options.light?.intensity ?? DEFAULT_INTENSITY)
          : DEFAULT_INTENSITY,
      // #41 soft-shadow light size (radians, dimensionless): finite >= 0 is
      // forwarded; everything else (including undefined) means "renderer
      // default" — createScene sanitizes to the hard-shadow 0.
      ...(Number.isFinite(options.light?.angularRadius) &&
      (options.light?.angularRadius ?? 0) >= 0
        ? { angularRadius: options.light?.angularRadius }
        : {}),
      // #45 directional-light color (linear RGB, dimensionless): forwarded
      // verbatim — the renderer sanitizes each channel (missing /
      // non-finite / negative -> 1, HDR values preserved, white default).
      ...(options.light?.color !== undefined
        ? { color: { r: options.light.color.r, g: options.light.color.g, b: options.light.color.b } }
        : {}),
    };
    this.environment = sanitizeEnvironmentState(options.environment);
    this.exposure =
      Number.isFinite(options.exposure) && (options.exposure ?? 0) >= 0
        ? (options.exposure ?? DEFAULT_EXPOSURE)
        : DEFAULT_EXPOSURE;
    this.materials = options.materials;
    this.overlay =
      options.overlay?.factory !== undefined
        ? options.overlay.factory()
        : new OverlayCanvas(options.overlay?.stage, options.overlay?.zIndex ?? -1);

    const observe = options.observe !== false;
    this.resizeObserver =
      observe && typeof ResizeObserver === "function"
        ? new ResizeObserver((entries) => {
            let changed = false;
            for (const entry of entries) {
              if (this.basePlane && entry.target === this.stage) {
                this.sceneDirty = true;
                this.geometryDirty = true;
                this.registry.markAllDirty(true);
                changed = true;
              }
              const id = this.registry.idFor(entry.target);
              if (id !== undefined) {
                // #59: a baked surface's layout change can move SIBLINGS of
                // its boundary without resizing them (e.g. A grows -> B is
                // pushed down but keeps its own size). Re-measuring only the
                // observed target would leave stale baked geometry behind, so
                // the WHOLE bake boundary is rebaked. Dynamic surfaces keep
                // the per-node invalidation semantics.
                const surface = this.registry.get(id);
                if (surface?.options.bakeId !== undefined) {
                  // Resolve nested ownership to the ROOT boundary, then
                  // cascade through its complete registered tree. Dynamic
                  // surfaces stay on the per-node fast path below.
                  const rootId = this.registry.rootBakeId(surface.options.bakeId);
                  this.registry.markBakeTreeDirty(rootId);
                } else {
                  this.registry.markDirty(id);
                }
                changed = true;
              }
            }
            if (changed) {
              this.scheduleRender();
            }
          })
        : null;

    // One DOCUMENT-level observer: ancestor/sibling mutations can move a
    // registered element without touching it directly (the per-surface
    // observer would miss them). Conservative markAllDirty + the
    // unchanged-geometry skip keep it cheap. Ukibori's OWN DOM mutations
    // (overlay canvas, injected stylesheet, managed data-ukibori-* attributes)
    // are filtered out so the render output cannot feed back into another
    // render. #59: retained baked surfaces are NOT re-measured by this
    // conservative invalidation (markAllDirty excludes them by default).
    this.mutationObserver =
      observe && typeof MutationObserver === "function"
        ? new MutationObserver((mutations) => {
            const overlayNode = this.overlay.node ?? null;
            for (const mutation of mutations) {
              if (!isManagedMutation(mutation, overlayNode)) {
                this.registry.markAllDirty();
                this.scheduleRender();
                return;
              }
            }
          })
        : null;

    if (observe) {
      if (this.basePlane && this.stage) this.resizeObserver?.observe(this.stage);
      if (typeof window !== "undefined") {
        window.addEventListener("resize", this.onViewportChange);
      }
      if (typeof document !== "undefined") {
        document.addEventListener("scroll", this.onScroll, true);
        const fonts = document.fonts;
        fonts?.addEventListener?.("loadingdone", this.onFontsLoaded);
        this.mutationObserver?.observe(document.documentElement, MUTATION_CONFIG);
      }
    }
  }

  /**
   * ASYNC creation/initialization path (the GPU-capable lifecycle; React
   * `Ukibori` uses this for backend auto/cpu/webgpu).
   *
   * - `"cpu"`: the CPU reference path; `navigator.gpu` is never touched.
   * - `"auto"` (default): a real `navigator.gpu` adapter/device is requested
   *   and, when available, the `GpuScenePipeline` presents DIRECTLY to the
   *   overlay's WebGPU canvas (no readback, no 2D copy). Any GPU failure
   *   (unavailable adapter/device, missing webgpu context, render error,
   *   device loss) switches ONCE to the honest CPU path; the reason stays
   *   visible in `debugState().gpuFallbackReason`.
   * - `"webgpu"`: WebGPU only — throws when the GPU path cannot initialize
   *   (an explicit request is never silently downgraded).
   */
  static async create(options: UkiboriDomOptions = {}): Promise<UkiboriDom> {
    const backend = options.backend ?? "auto";
    if (backend === "cpu") {
      return new UkiboriDom(options);
    }
    // The synchronous constructor is CPU-only by contract; enable the GPU
    // through the async path here.
    const layer = new UkiboriDom({ ...options, backend: "cpu" });
    const ok = await layer.tryEnableWebGpu();
    if (!ok && backend === "webgpu") {
      const reason = layer.gpuFallbackReason ?? "unknown GPU initialization failure";
      layer.dispose();
      throw new Error(`UkiboriDom: WebGPU requested but unavailable (${reason})`);
    }
    return layer;
  }

  /** Request the WebGPU adapter/device and wire the `GpuScenePipeline`.
   * Never throws: every failure is recorded as `gpuFallbackReason` and the
   * layer stays on the CPU path. One-shot: after an attempt (success or
   * failure) later calls return the cached outcome — a GPU fallback is never
   * retried. */
  private async tryEnableWebGpu(): Promise<boolean> {
    if (this.gpuAttempted) {
      return this.gpuPipeline !== null;
    }
    this.gpuAttempted = true;
    try {
      const adapter = await this.gpuSource.requestAdapter();
      if (adapter === null) {
        throw new Error("no WebGPU adapter available");
      }
      let device: GpuPipelineDeviceLike & { destroy?: () => void };
      if (this.gpuProfiling && adapter.features?.has("timestamp-query") === true) {
        try {
          device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
        } catch {
          // Profiling is diagnostic-only. Feature negotiation must never
          // turn a usable WebGPU adapter into a rendering failure.
          device = await adapter.requestDevice();
        }
      } else {
        // Default production path: no timestamp feature, query resolve, GPU
        // buffer mapping, or per-frame telemetry overhead.
        device = await adapter.requestDevice();
      }
      const canvas = this.overlay.gpuCanvas();
      const context = canvas.getContext("webgpu") as unknown as GpuCanvasContextLike | null;
      if (context === null) {
        throw new Error("WebGPU canvas context unavailable");
      }
      const canvasFormat = this.gpuSource.getPreferredCanvasFormat();
      const pipeline = new GpuScenePipeline(device, context, canvasFormat);
      this.gpuDevice = device;
      this.gpuPipeline = pipeline;
      this.gpuFallbackReason = null;
      this.attachGpuDiagnostics(device);
      // Device loss fails the pipeline closed; switch once to CPU and
      // re-render through the retained CPU canvas.
      void device.lost.then(
        () => {
          this.onGpuDeviceLost();
        },
        () => {
          this.onGpuDeviceLost();
        },
      );
      this.overlay.setBackend("webgpu");
      this.probeRefreshRate();
      return true;
    } catch (error) {
      this.gpuFallbackReason = describeError(error);
      this.disposeGpuResources();
      this.overlay.setBackend("cpu");
      return false;
    }
  }

  /**
   * Phase 3-2: measure the display refresh period with ~20 idle rAF
   * callbacks (default rAF scheduler only; skipped when the adaptive mode is
   * not automatic). Best effort, never blocks rendering.
   */
  private probeRefreshRate(): void {
    if (!this.defaultSchedule || typeof requestAnimationFrame !== "function" || this.adaptive.currentMode !== "auto") {
      return;
    }
    const stamps: number[] = [];
    const step = (time: number): void => {
      if (this.disposed) return;
      stamps.push(time);
      if (stamps.length < 21) {
        requestAnimationFrame(step);
        return;
      }
      this.adaptive.refreshProbe(stamps.slice(1).map((t, i) => t - stamps[i]));
    };
    requestAnimationFrame(step);
  }

  /**
   * Replace the adaptive-quality setting (see
   * `UkiboriDomOptions.adaptiveQuality`). A setting equal to the current one
   * (after normalization) is a no-op; otherwise the frame is re-presented.
   */
  setAdaptiveQuality(setting: AdaptiveQualitySetting | undefined): void {
    this.throwIfDisposed();
    const before = this.adaptive.currentMode;
    if (!this.adaptive.configure(setting)) return; // unchanged: nothing to re-present
    this.clearSettleTimer();
    if (this.adaptive.currentMode === "auto" && before !== "auto") this.probeRefreshRate();
    // re-present at the new setting's static tier
    this.forceRender = true;
    this.scheduleRender();
  }

  private clearSettleTimer(): void {
    if (this.settleTimer !== null) {
      clearTimeout(this.settleTimer);
      this.settleTimer = null;
    }
    this.adaptive.settlePending = false;
  }

  /** Arm (or re-arm) the full-quality redraw after the motion stops. */
  private armSettleTimer(): void {
    if (this.settleTimer !== null) clearTimeout(this.settleTimer);
    this.adaptive.settlePending = true;
    this.settleTimer = setTimeout(() => {
      this.settleTimer = null;
      this.adaptive.settlePending = false;
      if (this.disposed || this.gpuPipeline === null) return;
      this.settleRequested = true;
      this.forceRender = true;
      this.scheduleRender();
    }, this.adaptive.settleMs);
  }

  /**
   * Record the completion of a GPU frame's queue work (no waiting: the
   * promise only stamps its resolution time).
   */
  private observeGpuCompletion(pipeline: GpuScenePipeline, tier: AdaptiveQualityTier, interactive: boolean, submitAt: number): void {
    if (this.adaptive.currentMode !== "auto") return;
    const queue = (this.gpuDevice as { queue?: { onSubmittedWorkDone?: () => Promise<unknown> } } | null)?.queue;
    if (typeof queue?.onSubmittedWorkDone !== "function") return;
    let done: Promise<unknown>;
    try {
      done = queue.onSubmittedWorkDone();
    } catch {
      return;
    }
    void done.then(
      () => {
        if (this.disposed || this.gpuPipeline !== pipeline) return;
        this.adaptive.frameCompleted(tier, interactive, submitAt, performance.now());
      },
      () => {},
    );
  }

  /** The one-time GPU -> CPU switch (device loss or a failing render). After
   * this, every render stays on the CPU path; the GPU pipeline is disposed
   * and its resources released. `forceRender` guarantees the immediately
   * scheduled re-render ignores the retained skip (the CPU canvas must be
   * painted to replace the lost GPU frame). */
  private onGpuDeviceLost(): void {
    if (this.gpuPipeline === null || this.disposed) {
      return;
    }
    this.gpuFallbackReason = "WebGPU device lost";
    this.disposeGpuResources();
    this.overlay.setBackend("cpu");
    this.forceRender = true;
    this.scheduleRender();
  }

  /**
   * Minimal silent-failure seam: WebGPU validation errors that are never
   * captured turn draws into no-ops with healthy stats and a transparent
   * canvas. The real `GPUDevice` is an EventTarget, so uncaptured errors are
   * recorded here (bounded history, exposed via `debugGpuDiagnostics()` and
   * forwarded to `onError`) without altering any render behavior. Diagnostics
   * are best-effort: mock devices without `addEventListener` are skipped.
   */
  private attachGpuDiagnostics(device: GpuPipelineDeviceLike): void {
    const target = device as unknown as {
      addEventListener?: (
        type: string,
        listener: (event: { message?: unknown }) => void,
      ) => void;
    };
    target.addEventListener?.("uncapturederror", (event) => {
      const message =
        typeof event?.message === "string" && event.message.length > 0
          ? event.message
          : "unknown uncaptured WebGPU error";
      this.recordGpuDiagnostic(message);
    });
  }

  private recordGpuDiagnostic(message: string): void {
    this.gpuDiagnostics.push(message);
    if (this.gpuDiagnostics.length > MAX_GPU_DIAGNOSTICS) {
      this.gpuDiagnostics.shift();
    }
    // Surface it through the standard reporter too: a silent blank canvas
    // must at least leave a trace in the console/error channel.
    this.onError(new Error(`WebGPU uncapturederror: ${message}`));
  }

  /** Recent WebGPU diagnostics (device `uncapturederror` messages), oldest
   * first; empty when the GPU path never produced one. */
  debugGpuDiagnostics(): readonly string[] {
    return [...this.gpuDiagnostics];
  }

  private disposeGpuResources(): void {
    const pipeline = this.gpuPipeline;
    const device = this.gpuDevice;
    // Clear these first: destroying a real GPUDevice resolves `device.lost`,
    // whose callback must see that the layer has already switched away.
    this.gpuPipeline = null;
    this.gpuDevice = null;
    if (pipeline !== null) {
      try {
        pipeline.dispose();
      } catch {
        // disposal must never mask the primary outcome
      }
    }
    try {
      device?.destroy?.();
    } catch {
      // disposal must never mask the primary outcome
    }
    this.lastGpuFrame = null;
  }

  /** Honest reason WebGPU is not in use (null when the GPU path is active). */
  debugGpuFallbackReason(): string | null {
    return this.gpuFallbackReason;
  }

  /**
   * #52 compositing intent: does this registration delegate its DOM text ink
   * to the physical glyph? Only an EXPLICIT `delegateTextInk` intent on a
   * mask shape qualifies — a generic mask surface (icon silhouette, arbitrary
   * alpha geometry) keeps its DOM text DOM-owned and visible. Shape alone is
   * never enough: `MaskSource` is a general renderer contract, and the ink
   * delegation is the UkiboriText-specific "this DOM text was rasterized into
   * THIS mask" semantic.
   */
  private static requestsInkDelegation(options: DomSurfaceOptions): boolean {
    return options.delegateTextInk === true && options.shape?.kind === "mask";
  }

  /** #56 synchronize live CSS color, visual participation and #52 ownership. */
  private syncPhysicalInk(entry: SurfaceEntry): boolean {
    const requested = UkiboriDom.requestsInkDelegation(entry.options);
    const nextColor = requested ? readOpaqueComputedTextColor(entry.element) : null;

    const previousColor = entry.computedTextColor;
    entry.computedTextColor = nextColor ?? undefined;
    const shouldDelegate = requested && nextColor !== null;
    const stateChanged =
      shouldDelegate !== entry.inkDelegated || shouldDelegate !== entry.visualGlyphDelegated;
    entry.visualGlyphDelegated = shouldDelegate;
    if (!entry.inkDelegated && shouldDelegate) {
      suppressPhysicalInk(entry.element);
      entry.inkDelegated = true;
    } else if (entry.inkDelegated && !shouldDelegate) {
      restorePhysicalInk(entry.element);
      entry.inkDelegated = false;
    }
    return stateChanged || !linearRgbEqual(previousColor, entry.computedTextColor);
  }

  /**
   * Register a DOM element as a Ukibori surface (mount). The element's own
   * background/shadow are suppressed via the managed `data-ukibori-surface`
   * attribute (stylesheet rule) and revealed again on `unregister`.
   *
   * #52 compositing policy: a surface with the EXPLICIT
   * `delegateTextInk` intent on a mask shape additionally gets the managed
   * `data-ukibori-physical-ink` attribute — its DOM text ink is delegated to
   * the physical glyph on the overlay canvas. Registration only happens in
   * physical mode, so the ink suppression is physical-backend-only by
   * construction (css mode / provider-less / SSR never register); a failed
   * mask rasterization means UkiboriText passes no shape at all, and an
   * unregistered element reveals its ink again. The ownership is
   * EDGE-TRIGGERED: it is acquired exactly once per delegation transition
   * (never per property update), so retained updates cannot multiply the
   * refcount.
   *
   * Atomic: duplicate ids / already-registered elements are rejected BEFORE
   * any attribute is touched, so a failed registration never leaves
   * suppression behind.
   */
  register(element: HTMLElement, options: DomSurfaceOptions): void {
    this.throwIfDisposed();
    assertValidId(options.id);
    if (this.registry.has(options.id)) {
      throw new TypeError(`duplicate surface id "${options.id}"`);
    }
    const existing = this.registry.idFor(element);
    if (existing !== undefined) {
      throw new TypeError(`element already registered as "${existing}"`);
    }
    suppressSurface(element);
    let inkDelegated = false;
    try {
      const entry = {
        id: options.id,
        element,
        options: { ...options },
        geometry: null,
        dirty: true,
        inkDelegated: false,
        visualGlyphDelegated: false,
      };
      this.registry.add(entry);
      this.syncPhysicalInk(entry);
      inkDelegated = entry.inkDelegated;
    } catch (error) {
      restoreSurface(element);
      if (inkDelegated) {
        restorePhysicalInk(element);
      }
      throw error;
    }
    this.resizeObserver?.observe(element);
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /** Remove a registered surface (unmount) and reveal its own styles. */
  unregister(id: string): void {
    // React may dispose the provider before a child surface runs its passive
    // cleanup. dispose() has already restored and cleared every surface, so a
    // late unregister is an idempotent no-op rather than an application error.
    if (this.disposed) {
      return;
    }
    const entry = this.registry.remove(id);
    if (entry === undefined) {
      return;
    }
    this.resizeObserver?.unobserve(entry.element);
    restoreSurface(entry.element);
    if (entry.inkDelegated) {
      entry.inkDelegated = false;
      restorePhysicalInk(entry.element);
    }
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /**
   * Merge a patch into a surface's options and invalidate it. Surface ids
   * are IMMUTABLE: changing `id` through `updateSurface` throws, because a
   * rename would re-key the registry and silently change the scene's
   * insertion / paint order. Use `unregister` + `register` to replace a
   * surface.
   */
  updateSurface(id: string, patch: Partial<DomSurfaceOptions>): void {
    this.throwIfDisposed();
    const entry = this.registry.get(id);
    if (entry === undefined) {
      return;
    }
    if (patch.id !== undefined && patch.id !== entry.options.id) {
      throw new TypeError(
        `surface ids are immutable: "${entry.options.id}" cannot be renamed to "${patch.id}"`,
      );
    }
    // #52 compositing policy: EDGE-TRIGGERED ownership on the delegation
    // transition. The old intent is read from the CURRENT options BEFORE the
    // merge; identical states do nothing, so retained property updates
    // (text/material/elevation/... changes, mask object swaps) never
    // multiply the attribute refcount.
    entry.options = { ...entry.options, ...patch, id: entry.options.id };
    this.syncPhysicalInk(entry);
    // Any option change feeds the scene (geometry, elevation, material...).
    // This is also the notification for an in-place `MaskSource.alpha` edit
    // (pass the same mask object again): the geometry generation advances,
    // so the next frame re-encodes the mask instead of reusing the retained
    // GPU scene.
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.registry.markDirty(id);
    this.scheduleRender();
  }

  /**
   * Change the shared light. `direction` is normalized; invalid -> +z.
   * #41 apparent light size (`angularRadius`, radians, dimensionless):
   *
   * - finite >= 0: the override is stored and forwarded to the renderer
   * - `undefined` (prop removal / override clear): the stored value is
   *   DELETED so the renderer default (0 = exact hard shadow) applies again
   * - NaN / +-Infinity / negative: also deleted -> hard shadow
   *
   * The deletion matters: leaving a previous soft radius behind would keep
   * soft shadows active after the caller removed the prop (stale-state bug).
   *
   * #45 `color` (linear RGB, dimensionless): forwarded verbatim — the
   * renderer sanitizes each channel (missing / non-finite / negative -> 1,
   * HDR values preserved). `undefined` DELETES the stored color so the
   * white default applies again (removing the prop must not leave a stale
   * colored light behind).
   */
  setLight(
    direction: { x: number; y: number; z: number },
    intensity?: number,
    angularRadius?: number,
    color?: LinearRgb,
  ): void {
    this.throwIfDisposed();
    this.light.direction = normalizeVec3(direction, DEFAULT_LIGHT_DIRECTION);
    if (intensity !== undefined) {
      this.light.intensity =
        Number.isFinite(intensity) && intensity >= 0 ? intensity : DEFAULT_INTENSITY;
    }
    if (
      angularRadius !== undefined &&
      Number.isFinite(angularRadius) &&
      angularRadius >= 0
    ) {
      this.light.angularRadius = angularRadius;
    } else {
      delete this.light.angularRadius;
    }
    if (color !== undefined) {
      this.light.color = { r: color.r, g: color.g, b: color.b };
    } else {
      delete this.light.color;
    }
    this.sceneDirty = true;
    this.interactiveDirty = true;
    this.scheduleRender();
  }

  setIntensity(intensity: number): void {
    this.throwIfDisposed();
    this.light.intensity =
      Number.isFinite(intensity) && intensity >= 0 ? intensity : DEFAULT_INTENSITY;
    this.sceneDirty = true;
    this.interactiveDirty = true;
    this.scheduleRender();
  }

  /**
   * Replace the shared environment illumination state (#22). FULL
   * replacement: fields absent from `environment` (including on later
   * calls) resolve to their defaults — nothing is merged, so removed
   * controls never stay stale. `intensity` 0 disables the environment;
   * `diffuseIntensity` / `specularIntensity` independently zero out each
   * term.
   */
  setEnvironment(environment: Partial<DomEnvironmentState>): void {
    this.throwIfDisposed();
    this.environment = sanitizeEnvironmentState(environment);
    this.sceneDirty = true;
    this.interactiveDirty = true;
    this.scheduleRender();
  }

  /** Replace the exposure multiplier applied before sRGB encoding. */
  setExposure(exposure: number): void {
    this.throwIfDisposed();
    this.exposure = Number.isFinite(exposure) && exposure >= 0 ? exposure : DEFAULT_EXPOSURE;
    this.sceneDirty = true;
    this.interactiveDirty = true;
    this.scheduleRender();
  }

  /** Replace the material override table (presets still resolve). */
  setMaterials(materials: Record<string, Material>): void {
    this.throwIfDisposed();
    this.materials = materials;
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /** Replace the cast-shadow pass options (#17). FULL replacement: fields
   * absent from `options` (including on later calls) resolve to their
   * defaults; nothing is merged, so removed options never stay stale. */
  setShadow(options: DomShadowOptions): void {
    this.throwIfDisposed();
    this.shadowOptions = { ...options };
    this.sceneDirty = true;
    this.scheduleRender();
  }

  /** Replace the render-target dpr source (e.g. on a zoom / display change). */
  setDpr(dpr: number | (() => number)): void {
    this.throwIfDisposed();
    this.dprSource = dpr;
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /** Replace the scene-region shadow margin (CSS px). `undefined` resets to
   * the default (64). */
  setMargin(margin: number | undefined): void {
    this.throwIfDisposed();
    this.margin =
      typeof margin === "number" && Number.isFinite(margin) && margin >= 0
        ? margin
        : DEFAULT_MARGIN;
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /** Move the finite-position light; undefined restores the purely directional light. */
  setLightPosition(position: DomLightPosition | undefined): void {
    this.throwIfDisposed();
    const next = sanitizeLightPosition(position);
    const current = this.lightPosition;
    if (next?.x === current?.x && next?.y === current?.y && next?.z === current?.z) return;
    this.lightPosition = next;
    this.sceneDirty = true;
    this.interactiveDirty = true;
    this.scheduleRender();
  }

  /** Replace the physical floor albedo; undefined restores transparent legacy compositing. */
  setBasePlaneColor(color: string | undefined): void {
    this.throwIfDisposed();
    const plane = parseBasePlaneColor(color);
    if (linearRgbEqual(plane?.baseColor, this.basePlane?.baseColor)) return;
    this.basePlane = plane;
    if (plane && this.stage) this.resizeObserver?.observe(this.stage);
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  }

  /** Replace the compositor mapping options (absent fields resolve to their
   * defaults — full replacement, nothing merged). */
  setCompositing(options: CompositeOptions): void {
    this.throwIfDisposed();
    this.compositeOptions = options;
    this.sceneDirty = true;
    this.scheduleRender();
  }

  /**
   * Force re-measure of one surface (or ALL surfaces — baked ones included —
   * when `id` is omitted). Font/text geometry changes should be followed by
   * `updateSurface(id, { shape })` with a fresh mask and/or `invalidate(id)`.
   *
   * #59: the no-argument form is a FORCED invalidation: retained baked
   * surfaces are marked dirty too (an explicit caller request is never
   * filtered by the bake policy).
   */
  invalidate(id?: string): void {
    this.throwIfDisposed();
    if (id !== undefined) {
      this.registry.markDirty(id);
    } else {
      this.registry.markAllDirty(true);
    }
    this.scheduleRender();
  }

  /**
   * #59 bake boundary invalidation: mark every surface belonging to the bake
   * boundary `bakeId` dirty so the NEXT scheduled update re-measures and
   * re-bakes that subtree, then returns it to the retained fast path.
   *
   * Semantics (fixed by issue #59 + the nested-boundary review contract):
   *
   * - NOT a synchronous recomputation: the rebuild goes through the normal
   *   coalesced scheduling, so repeated `invalidateBake` calls in the same
   *   frame (or interleaved with other invalidations) produce exactly ONE
   *   measurement pass.
   * - CASCADE: boundaries registered as DESCENDANTS of `bakeId`
   *   (`registerBake(child, parent)`) are invalidated together — an outer
   *   boundary's layout can reposition its nested boundaries. An inner
   *   `invalidateBake` does NOT cascade upward.
   * - Unknown bake ids are a no-op (the React `<Bake>` handle stays safe to
   *   call before its boundary registers or after it unmounts).
   */
  invalidateBake(bakeId: string): void {
    this.throwIfDisposed();
    assertValidId(bakeId);
    this.registry.markBakeTreeDirty(bakeId);
    this.scheduleRender();
  }

  /**
   * #59 nested-bake hierarchy registration (mount of a `<Bake>` boundary).
   * Pure invalidation-ownership metadata: no scene change, no render. The
   * parent does not need to be registered first (React runs child effects
   * before parent effects) — the hierarchy is a plain parent-id map.
   */
  registerBake(id: string, parentBakeId?: string): void {
    this.throwIfDisposed();
    assertValidId(id);
    if (parentBakeId !== undefined) {
      assertValidId(parentBakeId);
    }
    this.registry.registerBake(id, parentBakeId);
  }

  /** Remove a bake boundary registration (unmount of a `<Bake>`). Safe after
   * dispose (the provider may tear down before a child boundary's cleanup). */
  unregisterBake(id: string): void {
    if (this.disposed) {
      return;
    }
    this.registry.unregisterBake(id);
  }

  /** Schedule a render; coalesces multiple invalidations into one pass. */
  scheduleRender(): void {
    if (this.disposed || this.renderScheduled) {
      return;
    }
    this.renderScheduled = true;
    this.scheduler((frameTime?: unknown) => {
      this.renderScheduled = false;
      // rAF passes the frame's vsync-aligned timestamp (adaptive quality's
      // interval signal); other schedulers fall back to the render start.
      this.scheduledFrameTime = typeof frameTime === "number" && Number.isFinite(frameTime) ? frameTime : null;
      this.render();
      this.scheduledFrameTime = null;
    });
  }

  /**
   * Synchronous retained render: re-measure dirty nodes, skip when nothing
   * changed, otherwise rebuild the scene (geometry + light + DPR) and render
   * through the ACTIVE backend — the `GpuScenePipeline` presenting directly
   * to the WebGPU canvas when available, otherwise the CPU reference pipeline
   * composited onto the Canvas2D canvas. A GPU render failure switches ONCE
   * to the CPU path (recorded in `gpuFallbackReason`) and re-renders the same
   * frame through it.
   */
  render(): void {
    if (this.disposed) {
      return;
    }
    const startedAt = performance.now();
    const phases = emptyRenderPhases();
    this.lastRenderPhases = phases;

    const floorRegion = this.basePlane && this.stage ? measureBasePlaneRegion(this.stage) : null;
    let geometryChanged = this.basePlane !== undefined && !sameRegion(floorRegion, this.lastRegion);
    // A changed floor origin/extent can move every child, including baked
    // surfaces excluded from ordinary document mutation invalidation.
    if (geometryChanged) this.registry.markAllDirty(true);
    this.renderSerial += 1;
    const measureStartedAt = performance.now();
    phases.floorMs = measureStartedAt - startedAt;
    let measuredEntries = 0;
    // #59: how many of the measured entries belong to a bake boundary (a
    // rebake). A dynamic-only update must leave this at 0.
    let rebakedEntries = 0;
    for (const entry of this.registry.entries()) {
      // #56: class/style/inherited/custom-property changes schedule a render
      // through the existing document observer. Refresh the live computed
      // color before the unchanged-geometry early exit.
      if (this.syncPhysicalInk(entry)) {
        this.sceneDirty = true;
        this.geometryDirty = true;
      }
      if (entry.dirty || entry.geometry === null) {
        entry.dirty = false;
        let geometry;
        try {
          geometry = measureSurfaceElement(entry.element, entry.options);
        } catch (error) {
          this.onError(error);
          continue;
        }
        measuredEntries += 1;
        if (entry.options.bakeId !== undefined) {
          rebakedEntries += 1;
        }
        if (!geometriesEqual(geometry, entry.geometry)) {
          entry.geometry = geometry;
          geometryChanged = true;
        }
      }
    }
    const measuredAt = performance.now();
    this.lastMeasureMs = measuredAt - measureStartedAt;
    phases.measureMs = this.lastMeasureMs;
    this.lastMeasuredEntries = measuredEntries;
    this.lastRebakeSurfaceCount = rebakedEntries;
    if (measuredEntries > 0) {
      this.measureSerial += 1;
    }
    if (geometryChanged) {
      this.geometryDirty = true;
    }

    if (
      this.lastRegion !== null &&
      !geometryChanged &&
      !this.sceneDirty &&
      !this.forceRender
    ) {
      this.lastRenderMs = performance.now() - startedAt;
      phases.totalMs = this.lastRenderMs;
      phases.skipped = true;
      return;
    }
    this.forceRender = false;

    const effects = sanitizeEmissiveEffects(this.compositeOptions.emissive);
    const effectsMargin = Math.max(effects.lightIntensity > 0 ? effects.lightRadius : 0, effects.bloomIntensity > 0 ? effects.bloomRadius : 0);
    const region = this.basePlane ? floorRegion : computeRegion(this.registry.measuredBoxes(), Math.max(this.margin, Math.ceil(effectsMargin)));
    if (region === null) {
      // Nothing to render: show the cleared (transparent) CPU canvas and hide
      // any WebGPU canvas — the GPU pipeline itself stays alive for reuse.
      this.overlay.setBackend("cpu");
      this.overlay.clear();
      this.lastRegion = null;
      this.lastRenderSize = null;
      this.lastBuffers = null;
      this.lastObjectId = null;
      this.lastGpuFrame = null;
      this.sceneDirty = false;
      this.geometryScene = null;
      this.lastRenderMs = performance.now() - startedAt;
      phases.totalMs = this.lastRenderMs;
      return;
    }

    const dpr = this.currentDpr();
    // Stage-relative CSS px -> the device-pixel scene space of this frame.
    const stageOrigin = this.lightPosition && this.stage ? measureBasePlaneRegion(this.stage) : null;
    this.framePointLight = this.lightPosition && stageOrigin
      ? { position: {
          x: (stageOrigin.x + this.lightPosition.x - region.x) * dpr,
          y: (stageOrigin.y + this.lightPosition.y - region.y) * dpr,
          z: this.lightPosition.z * dpr,
        } }
      : undefined;
    const sceneBuildStartedAt = performance.now();
    phases.regionMs = sceneBuildStartedAt - measuredAt;
    let scene: ReturnType<typeof buildScene>;
    // Frame-value reuse (GPU path only; the CPU reference path always
    // rebuilds): nothing that feeds the scene geometry changed since the
    // retained build, so only light / environment / exposure are replaced.
    const retainedGeometry = this.geometryScene;
    const reuseGeometry =
      this.gpuPipeline !== null &&
      !this.geometryDirty &&
      retainedGeometry !== null &&
      this.geometryDpr === dpr &&
      sameRegion(region, this.geometryRegion);
    try {
      if (reuseGeometry) {
        scene = withSceneFrameValues(retainedGeometry, {
          light: this.light,
          environment: this.environment,
          exposure: this.exposure,
        });
      } else {
        scene = buildScene({
          registry: this.registry,
          region,
          dpr,
          light: this.light,
          environment: this.environment,
          exposure: this.exposure,
          materials: this.materials,
          svgPathCache: this.svgPathCache,
        });
        this.geometryGeneration += 1;
        this.geometryScene = scene;
        this.geometryRegion = { ...region };
        this.geometryDpr = dpr;
        this.geometryDirty = false;
      }
    } catch (error) {
      this.onError(error);
      this.lastRenderMs = performance.now() - startedAt;
      phases.totalMs = this.lastRenderMs;
      return;
    }
    const backendStartedAt = performance.now();
    this.lastSceneBuildMs = backendStartedAt - sceneBuildStartedAt;
    phases.sceneBuildMs = this.lastSceneBuildMs;
    phases.sceneReused = reuseGeometry;
    if (!reuseGeometry) {
      this.sceneBuildSerial += 1;
    }

    // Phase 3-2: an interactive frame changed only frame values on the
    // retained geometry (never a geometry, static or settle frame).
    const interactive = this.gpuPipeline !== null && reuseGeometry && this.interactiveDirty && !this.settleRequested;
    const settleFrame = this.settleRequested;
    this.settleRequested = false;
    this.interactiveDirty = false;
    if (interactive) {
      const frameTime = this.scheduledFrameTime ?? startedAt;
      if (this.lastInteractiveAt !== null) this.adaptive.frameInterval(frameTime - this.lastInteractiveAt);
      this.lastInteractiveAt = frameTime;
    } else {
      this.lastInteractiveAt = null;
    }
    const painted =
      this.gpuPipeline !== null
        ? this.renderGpuScene(scene, region, dpr, startedAt, interactive, settleFrame)
        : this.renderCpuScene(scene, region, dpr, startedAt);
    phases.backendMs = performance.now() - backendStartedAt - phases.overlayMs;
    phases.totalMs = performance.now() - startedAt;
    if (!painted) {
      // the failure was already reported (or the GPU->CPU switch already
      // re-rendered the frame); nothing was painted, so keep the previous
      // committed state
      return;
    }

    this.lastRegion = region;
    this.lastDpr = dpr;
    this.sceneDirty = false;
    this.lastRenderMs = performance.now() - startedAt;
    phases.totalMs = this.lastRenderMs;
  }

  /**
   * GPU frame path: drive the retained `GpuScenePipeline` end to end. The
   * pipeline uploads the encoded scene, runs the compute chain and presents
   * DIRECTLY to the overlay's WebGPU canvas — no readback and no 2D copy. A
   * thrown stage (validation/device failure) switches ONCE to the CPU path
   * and re-renders the same frame through it.
   *
   * ## Canvas lifecycle contract (blank-frame regression fix)
   *
   * The pipeline sizes the canvas backing store to the encoded render extent
   * as the LAST step BEFORE its own presentation; after `render()` returns,
   * the presented frame lives in that backing store. Only pure-CSS placement
   * (`positionCanvases`) may happen afterwards — a width/height attribute
   * write would reset the canvas, DISCARD the presented frame, and retained
   * scheduling would never re-present it (a permanently transparent canvas).
   *
   * ## DPR contract (applied exactly once)
   *
   * `buildScene` produces an ALREADY DEVICE-PIXEL scene: it applies the dpr
   * similarity transform once (`floor(region.w * dpr)` grid, every surface
   * length scaled by `dpr`). The GPU encoder expects a LOGICAL CSS-space
   * scene and derives its extent as `floor(scene.width * dpr)` itself, so
   * handing it the real display dpr would scale twice (DPR² extents). This
   * layer therefore encodes at DPR 1 (see `SCENE_IS_DEVICE_SPACE_DPR`): the
   * encoder's extent equals the scene's device-pixel size and the WGSL
   * texel-center mapping `(tx + 0.5) / 1` samples device-pixel scene space
   * directly — matching the CPU oracle, which composes the SAME device-pixel
   * grid from the SAME scene. Shadow lengths are interpreted in SCENE units
   * by both backends and are mapped through the identical transform by
   * `scaleShadowOptions(dpr)` before reaching either pass.
   */
  private renderGpuScene(
    scene: ReturnType<typeof buildScene>,
    region: { x: number; y: number; w: number; h: number },
    dpr: number,
    startedAt: number,
    interactive = false,
    settleFrame = false,
  ): boolean {
    try {
      const pipeline = this.gpuPipeline!;
      const tier = this.adaptive.tierForFrame(interactive);
      // #46 frame-local provenance: this serial advances ONLY when the GPU
      // pipeline is actually invoked — the async gpuTiming readback later
      // replaces `lastGpuFrame` WITHOUT touching it (a consumer must not
      // mistake an async timing resolution for a render).
      this.gpuRenderSerial += 1;
      const stats: GpuScenePipelineFrameStats = pipeline.render({
        scene,
        // The scene is already in raster/device-pixel space; see the DPR
        // contract above. NEVER pass the display dpr here.
        dpr: SCENE_IS_DEVICE_SPACE_DPR,
        // Unchanged generation = unchanged geometry / masks / materials /
        // extent: the pipeline then patches only the header frame values.
        geometryGeneration: this.geometryGeneration,
        shadowOptions: scaleShadowOptions(this.shadowOptions, dpr),
        lightingOptions: this.framePointLight ? { pointLight: this.framePointLight } : undefined,
        compositeOptions: { ...this.compositeOptions, basePlane: this.basePlane, emissive: scaleEmissiveEffects(this.compositeOptions.emissive, dpr), finish: scaleFinish(this.compositeOptions.finish, dpr) },
        // Phase 3-2: a full-quality frame passes no quality at all (the
        // pipeline input is exactly the pre-3-2 one).
        ...(tier !== "full" ? { quality: renderQualityForTier(tier, dpr) } : {}),
        ...(this.debugGpuRepeat !== 1 ? { debugGpuRepeat: this.debugGpuRepeat } : {}),
      });
      const submitAt = performance.now();
      this.adaptive.frameRendered(tier, interactive);
      this.observeGpuCompletion(pipeline, tier, interactive, submitAt);
      if (this.adaptive.needsSettle(tier, interactive)) {
        this.armSettleTimer();
      } else if (!interactive) {
        // a full-quality (or fixed-tier) frame replaces any degraded one
        this.clearSettleTimer();
      }
      if (settleFrame) this.adaptive.noteSettleRedraw();
      const overlayStartedAt = performance.now();
      this.overlay.setBackend("webgpu");
      // CSS placement only — the backing store was sized by the pipeline
      // BEFORE presentation and must not be touched now (see the lifecycle
      // contract above). A post-present width/height write resets the canvas
      // and discards the presented frame; retained scheduling would never
      // re-present it.
      this.overlay.positionCanvases(region);
      this.lastRenderPhases.overlayMs = performance.now() - overlayStartedAt;
      const frameState: DomGpuFrameState = {
        frame: stats,
        hostRenderMs: performance.now() - startedAt,
        gpuTiming: null,
      };
      this.lastGpuFrame = frameState;
      void stats.gpuTiming.then(
        (gpuTiming: GpuTimestampFrameResult) => {
          // A late readback must not overwrite a newer frame, a CPU
          // fallback, or a disposed layer.
          if (
            !this.disposed &&
            this.gpuPipeline === pipeline &&
            this.lastGpuFrame === frameState
          ) {
            this.lastGpuFrame = { ...frameState, gpuTiming };
          }
        },
        () => {
          // The renderer contract always fulfills; guard defensively
          // against a foreign implementation without creating an
          // unhandled rejection in application code.
        },
      );
      this.lastBuffers = null;
      this.lastObjectId = null;
      this.lastRenderSize = { width: stats.renderWidth, height: stats.renderHeight };
      return true;
    } catch (error) {
      // GPU path failed: switch once to CPU (never retried) and re-render
      // the same frame through the retained Canvas2D canvas.
      this.gpuFallbackReason = describeError(error);
      this.onError(error);
      this.disposeGpuResources();
      this.overlay.setBackend("cpu");
      return this.renderCpuScene(scene, region, dpr, startedAt);
    }
  }

  /**
   * CPU frame path (the reference implementation): compose the height field
   * once for the ownership buffer, shade, composite and paint onto the
   * Canvas2D canvas. The intermediate host buffers stay available for debug
   * views (`debugBuffers` / `debugObjectId`).
   */
  private renderCpuScene(
    scene: ReturnType<typeof buildScene>,
    region: { x: number; y: number; w: number; h: number },
    dpr: number,
    startedAt: number,
  ): boolean {
    let buffers: LightingBuffers;
    try {
      // Compose the height field once for the ownership buffer (#18 objectId);
      // `lightScene` re-runs the same composition internally for its shading
      // passes, so the two are guaranteed consistent. This CPU double-compose
      // is the reference implementation cost; the GPU backend merges them.
      const shadow = scaleShadowOptions(this.shadowOptions, dpr);
      const shadowKey = JSON.stringify(shadow);
      const previous = this.cpuPreviousScene;
      const hasGrain = (value: typeof scene) => Object.values(value.materials ?? {}).some(m => m.grain !== undefined);
      // Narrow opt-in retention for grain/material edits. Preserve the default
      // reference path and use the GPU classifier's exact semantic comparison.
      const materialOnly = previous && this.lastBuffers && this.lastObjectId &&
        shadowKey === this.cpuPreviousShadowKey && (hasGrain(scene) || hasGrain(previous)) &&
        classifySceneChange(encodeScene(previous, 1).bytes, encodeScene(scene, 1).bytes)
          .every(reason => reason === "material-values");
      if (materialOnly) {
        const retained = this.lastBuffers!;
        buffers = { ...retained, ...shadePreparedFields(scene, {
          normal: retained.normal, objectId: this.lastObjectId!, visibility: retained.visibility,
        }, { basePlane: this.basePlane, pointLight: this.framePointLight }) };
      } else {
        const composed = composeSdfHeightField(scene);
        buffers = lightScene(scene, { basePlane: this.basePlane, pointLight: this.framePointLight, shadow });
        this.lastObjectId = composed.objectId;
      }
    } catch (error) {
      this.onError(error);
      this.lastRenderMs = performance.now() - startedAt;
      return false;
    }

    // Finishing passes replace the displayed color only; the retained
    // lighting buffers stay raw so a later relight starts from them.
    const finish = sanitizeFinish(scaleFinish(this.compositeOptions.finish, dpr));
    const lit = buffers;
    if (finishActive(finish)) buffers = { ...buffers, color: applyFinish(buffers.color, buffers.height, finish, 1, this.finishCache) };

    let image = compositeSurfaceImage(
      {
        color: buffers.color,
        objectId: this.lastObjectId!,
        visibility: buffers.visibility ?? null,
      },
      { ...this.compositeOptions, basePlane: this.basePlane },
    );

    const effects = sanitizeEmissiveEffects(scaleEmissiveEffects(this.compositeOptions.emissive, dpr));
    if (emissiveEffectsActive(effects)) {
      const composite = sanitizeCompositeOptions(this.compositeOptions);
      const premultiplied = renderEmissiveEffects(scene, { ...buffers, objectId: this.lastObjectId! }, effects, composite.shadowColor, composite.shadowAlpha, 1, this.basePlane);
      const data = new Uint8ClampedArray(premultiplied.length);
      for (let i = 0; i < data.length; i += 4) {
        const alpha = premultiplied[i + 3];
        for (let c = 0; c < 3; c++) data[i + c] = alpha ? premultiplied[i + c] * 255 / alpha : 0;
        data[i + 3] = alpha;
      }
      image = { width: buffers.color.spec.width, height: buffers.color.spec.height, data };
    }
    this.overlay.setBackend("cpu");
    // Backing store FIRST (guarded same-value writes), then CSS placement,
    // then the paint: the 2D bitmap reset from a real resize happens before
    // the new pixels are written, never after.
    const target = renderTargetSize(region, dpr);
    this.overlay.resizeBackingStore(target.width, target.height);
    this.overlay.positionCanvases(region);
    this.overlay.paint(image);

    this.lastRenderSize = { width: image.width, height: image.height };
    this.lastBuffers = lit;
    this.cpuPreviousScene = scene;
    this.cpuPreviousShadowKey = JSON.stringify(scaleShadowOptions(this.shadowOptions, dpr));
    this.lastGpuFrame = null;
    return true;
  }

  /** Intermediate renderer buffers from the last CPU render (debug views).
   * Always null on the WebGPU path: the GPU frame never makes host pixel
   * copies, so there is nothing honest to expose. */
  debugBuffers(): LightingBuffers | null {
    return this.lastBuffers;
  }

  /** Owning-surface buffer (#18 objectId) from the last CPU render (debug
   * views). Always null on the WebGPU path (no host copies). */
  debugObjectId(): HostBuffer | null {
    return this.lastObjectId;
  }

  /**
   * Benchmark-only slow-GPU emulation: every GPU frame encodes its shadow
   * stage and composite pass(es) `repeat` times (1..16; the pixels are
   * unchanged, the GPU time of those stages scales). `bench:frame
   * --slowdown N` uses it to check the adaptive quality on a "slow GPU".
   * Production code never calls it.
   */
  debugSetGpuRepeat(repeat: number): void {
    this.throwIfDisposed();
    this.debugGpuRepeat = Number.isInteger(repeat) && repeat >= 1 && repeat <= 16 ? repeat : 1;
  }

  /** Current shadow pass options (debug views / tests). */
  debugShadowOptions(): Readonly<DomShadowOptions> {
    return this.shadowOptions;
  }

  /** Current environment illumination state (debug views / tests). */
  debugEnvironment(): Readonly<DomEnvironmentState> {
    return { ...this.environment };
  }

  /** Current exposure multiplier (debug views / tests). */
  debugExposure(): number {
    return this.exposure;
  }

  debugState(): DomDebugState {
    return {
      nodeCount: this.registry.size,
      dirtyCount: this.registry.dirtyCount(),
      region: this.lastRegion === null ? null : { ...this.lastRegion },
      dpr: this.lastDpr,
      lastRenderMs: this.lastRenderMs,
      lastMeasureMs: this.lastMeasureMs,
      lastSceneBuildMs: this.lastSceneBuildMs,
      lastMeasuredEntries: this.lastMeasuredEntries,
      renderSerial: this.renderSerial,
      measureSerial: this.measureSerial,
      sceneBuildSerial: this.sceneBuildSerial,
      gpuRenderSerial: this.gpuRenderSerial,
      renderSize: this.lastRenderSize === null ? null : { ...this.lastRenderSize },
      backend: this.gpuPipeline !== null ? "webgpu" : "cpu",
      gpuFallbackReason: this.gpuFallbackReason,
      gpuFrame: this.lastGpuFrame,
      gpuDiagnostics: [...this.gpuDiagnostics],
      bakeBoundaryCount: this.registry.bakeBoundaryCount(),
      bakedSurfaceCount: this.registry.bakedSurfaceCount(),
      dynamicSurfaceCount: this.registry.dynamicSurfaceCount(),
      lastRebakeSurfaceCount: this.lastRebakeSurfaceCount,
      svgRasterizationCount: this.svgPathCache.rasterizations,
      svgCacheSize: this.svgPathCache.size,
      lastRenderPhases: { ...this.lastRenderPhases },
      geometryGeneration: this.geometryGeneration,
      adaptiveQuality: this.adaptive.state(),
    };
  }

  /** Remove the overlay, disconnect observers, dispose the GPU pipeline and
   * reveal all surface styles. */
  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.clearSettleTimer();
    if (typeof window !== "undefined") {
      window.removeEventListener("resize", this.onViewportChange);
    }
    if (typeof document !== "undefined") {
      document.removeEventListener("scroll", this.onScroll, true);
      document.fonts?.removeEventListener?.("loadingdone", this.onFontsLoaded);
    }
    this.resizeObserver?.disconnect();
    this.mutationObserver?.disconnect();
    this.disposeGpuResources();
    for (const entry of this.registry.entries()) {
      restoreSurface(entry.element);
      if (entry.inkDelegated) {
        entry.inkDelegated = false;
        restorePhysicalInk(entry.element);
      }
    }
    this.registry.clear();
    this.svgPathCache.clear();
    this.cpuPreviousScene = null;
    this.geometryScene = null;
    this.lastBuffers = null;
    this.lastObjectId = null;
    this.overlay.dispose();
  }

  private currentDpr(): number {
    const source = this.dprSource;
    const value = typeof source === "function" ? source() : source;
    const win = typeof window !== "undefined" ? window : undefined;
    return sanitizeDpr(value ?? win?.devicePixelRatio ?? 1);
  }

  private readonly onViewportChange = (): void => {
    // #59: FORCED invalidation — a viewport resize can move/resize baked
    // surfaces through viewport-dependent layout, and the dpr may change.
    // Stale baked geometry is never acceptable here.
    this.registry.markAllDirty(true);
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  };

  private readonly onScroll = (): void => {
    // #59 correctness-first policy: ordinary document scroll leaves
    // document-relative geometry unchanged, but nested scroll containers,
    // `position: sticky` and transformed / scroll-dependent layout CAN change
    // getBoundingClientRect() under a scroll event — so baked surfaces are
    // re-measured too (FORCED). The unchanged-geometry retained path still
    // skips the scene rebuild when nothing actually moved.
    this.registry.markAllDirty(true);
    this.scheduleRender();
  };

  private readonly onFontsLoaded = (): void => {
    // #59: FORCED invalidation — font-dependent geometry (static labels
    // included) must re-measure once the fonts are available.
    this.registry.markAllDirty(true);
    this.sceneDirty = true;
    this.geometryDirty = true;
    this.scheduleRender();
  };

  private throwIfDisposed(): void {
    if (this.disposed) {
      throw new Error("UkiboriDom has been disposed");
    }
  }
}

function emptyRenderPhases(): DomRenderPhases {
  return {
    floorMs: 0,
    measureMs: 0,
    regionMs: 0,
    sceneBuildMs: 0,
    backendMs: 0,
    overlayMs: 0,
    totalMs: 0,
    skipped: false,
    sceneReused: false,
  };
}

function defaultScheduler(cb: () => void): void {
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(cb);
  } else {
    setTimeout(cb, 0);
  }
}

/**
 * Sanitize a partial environment state into a full one (renderer #22
 * policy): intensity finite >= 0 (invalid -> 0.5), shares finite clamped
 * to [0, 1] (invalid -> 1). 0 is preserved for all three controls.
 */
function sanitizeEnvironmentState(
  environment: Partial<DomEnvironmentState> | undefined,
): DomEnvironmentState {
  const intensity = environment?.intensity;
  return {
    intensity:
      typeof intensity === "number" && Number.isFinite(intensity) && intensity >= 0
        ? intensity
        : DEFAULT_ENVIRONMENT_INTENSITY,
    diffuseIntensity: sanitizeShare(environment?.diffuseIntensity),
    specularIntensity: sanitizeShare(environment?.specularIntensity),
  };
}

function sanitizeShare(v: number | undefined): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    return DEFAULT_ENVIRONMENT_SHARE;
  }
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * The real `navigator.gpu` acquisition surface. The GPU objects are cast at
 * this boundary (the renderer's own harness-cast convention): the real
 * `GPUAdapter`/`GPUDevice` structurally satisfy the narrow `DomGpuSource` /
 * `GpuPipelineDeviceLike` surfaces. When `navigator.gpu` is missing the
 * source simply reports no adapter, which makes the "auto" path fall back to
 * CPU with an honest reason.
 */
function defaultGpuSource(): DomGpuSource {
  const gpu = typeof navigator === "undefined" ? undefined : (navigator as { gpu?: DomGpuSource }).gpu;
  if (gpu === undefined) {
    return {
      async requestAdapter(): Promise<DomGpuAdapterLike | null> {
        return null;
      },
      getPreferredCanvasFormat(): "rgba8unorm" | "bgra8unorm" {
        return "rgba8unorm";
      },
    };
  }
  return gpu;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Region identity includes position: stage-only movement must reposition retained canvases. */
function sameRegion(a: { x: number; y: number; w: number; h: number } | null, b: { x: number; y: number; w: number; h: number } | null): boolean {
  return a === b || (a !== null && b !== null && a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h);
}

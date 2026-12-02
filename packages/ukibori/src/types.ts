import type { ComponentPropsWithRef, CSSProperties, ElementType, ReactNode } from "react";
import type {
  AdaptiveQualitySetting,
  CompositeOptions,
  DomEnvironmentState,
  DomShadowOptions,
  DomShape,
  SvgPathShape,
  UkiboriDom,
} from "ukibori-dom";
import type { HeightProfile, LinearRgb, Material } from "ukibori-renderer";
import type { MaterialTokensOverride } from "./core/materials";

export type { SvgPathShape } from "ukibori-dom";

/**
 * #21 React API types.
 *
 * The React layer is a THIN lifecycle/API layer over `ukibori-dom` +
 * `ukibori-renderer`. It never moves renderer semantics into React: the
 * physical pipeline (SDF -> height field -> material lighting -> cast
 * shadows) stays in the renderer/DOM layer, and this package only wires
 * React lifecycle to it. The only CSS output here is the EXPLICITLY LABELED
 * approximation fallback (`backend="css"`), which is NOT physical rendering.
 */

export interface LightVector {
  x: number;
  y: number;
  z: number;
}

/** CSS-approximation material names (fallback path only; glass has no
 * renderer equivalent). */
export type MaterialName = "silicone" | "matte" | "glass" | "metal";

/** CSS fallback variant. Physical carving uses profile.mode="inset". */
export type Variant = "raised" | "inset";

/**
 * Backend policy. Honest capability model:
 *
 * - `"auto"` (default): the physical layer via the async `UkiboriDom.create()`
 *   path — a real `navigator.gpu` adapter/device is requested FIRST and, when
 *   available, the #29/#31 `GpuScenePipeline` presents directly to the overlay's
 *   WebGPU canvas (no readback, no 2D copy). Any GPU init/render/device-loss
 *   failure switches ONCE to the honest CPU reference path (`debugState()` on
 *   the layer reports the actual backend and the fallback reason). When WebGPU
 *   is unavailable, `"auto"` is the CPU reference renderer — the only complete
 *   pipeline otherwise.
 * - `"cpu"`: the physical layer via the CPU reference renderer (async path,
 *   never touches `navigator.gpu`).
 * - `"webgpu"`: WebGPU only. When the adapter/device/pipeline cannot be
 *   initialized the provider reports the error and uses the explicitly labeled
 *   CSS approximation fallback so surfaces are never suppressed-but-unpainted.
 * - `"css"`: the box-shadow approximation fallback, explicitly labeled as an
 *   approximation. It is not physical rendering and must not be advertised
 *   as such.
 */
export type UkiboriBackend = "auto" | "cpu" | "webgpu" | "css";

/**
 * Enhancement mode of a Surface:
 *
 * - `"none"`: plain semantic DOM (SSR, provider-less, or before the
 *   post-hydration enhancement effect runs)
 * - `"physical"`: registered into the provider's `UkiboriDom` retained scene
 * - `"css"`: box-shadow approximation fallback (only under `backend="css"`)
 */
export type UkiboriMode = "none" | "physical" | "css";

/**
 * Render quality policy -> render-target scale factor applied on top of
 * `devicePixelRatio` (a render-target concern only; scene units stay CSS
 * pixels, renderer #13). The CPU renderer is the reference implementation,
 * so lower qualities reduce texel count and shadow cost.
 */
export type UkiboriQuality = "low" | "medium" | "high";

export interface UkiboriProps {
  /** Backend policy (default "auto"). */
  backend?: UkiboriBackend;
  /**
   * Requests the optional WebGPU `timestamp-query` device feature and exposes
   * resolved per-pass timings through `onReady`'s
   * `layer.debugState().gpuFrame?.gpuTiming`. Default false. Because WebGPU
   * features are fixed when a device is created, changing this prop recreates
   * the physical layer.
   */
  gpuProfiling?: boolean;
  /** Shared directional light (renderer #13 convention: points TOWARD the
   * light). Used by the physical layer and the CSS fallback. */
  light?: LightVector;
  intensity?: number;
  /**
   * #45 LINEAR RGB directional-light color (dimensionless, never
   * dpr-scaled; not an sRGB CSS color). Applies ONLY to the direct/
   * directional lighting contribution — ambient, environment and shadow
   * visibility are never tinted. Omitted -> white; per-channel sanitization
   * follows the renderer (missing / non-finite / negative -> 1, zero valid,
   * HDR values above 1 preserved). Removing the prop restores white.
   */
  lightColor?: LinearRgb;
  /** Physical material overrides, including optional linear-RGB emissive.
   * Surface material refs select entries. Removing this prop restores presets. */
  materials?: Record<string, Material>;
  /**
   * #41 apparent light size for the physical layer: angular radius of the
   * light cone in RADIANS (dimensionless, never dpr-scaled). 0/undefined
   * keeps the exact hard-shadow semantics; a positive value softens cast
   * shadows through deterministic multi-direction sampling. Pair with
   * `shadow={{ samples }}` to control quality.
   */
  angularRadius?: number;
  /**
   * Shared environment illumination for the physical layer (#22): a uniform
   * fill independent of the directional light, applied BEFORE exposure and
   * sRGB encoding. Three independent scene/shared controls:
   *
   * - `intensity`: overall strength (0 disables the environment; the output
   *   stays close to the ambient + direct response). Finite >= 0; default 0.5.
   * - `diffuseIntensity`: 0..1 share of the environment applied to diffuse
   *   (0 = no environment diffuse). Default 1.
   * - `specularIntensity`: 0..1 share of the environment applied to
   *   specular (0 = no environment specular, the metal black-drop lift is
   *   off). Default 1.
   */
  environment?: Partial<DomEnvironmentState>;
  /**
   * Exposure multiplier for the physical layer (#22): applied to the
   * linear lighting result (ambient + direct + environment) before sRGB
   * encoding. 0 = black, very large finite values saturate to white.
   * Finite >= 0; default 1.
   */
  exposure?: number;
  /** Base color for the CSS approximation fallback. */
  color?: string;
  /**
   * Stage element for the #20 stage-root overlay contract. Defaults to the
   * provider's own wrapper element (which contains the surfaces). The
   * provider owns the stage relationship and disposes it cleanly on unmount.
   * Client-only: never read during SSR.
   */
  stage?: Element;
  /** Render quality policy (maps to the render-target scale). */
  quality?: UkiboriQuality;
  /** Exact render-target dpr override (overrides the quality policy). */
  dpr?: number | (() => number);
  /** Scene-region shadow margin (CSS px, forwarded to the layer). */
  margin?: number;
  /** Cast-shadow pass options (CSS px, forwarded; dpr-invariant, #20). */
  shadow?: DomShadowOptions;
  /** Compositor mapping for the overlay. */
  compositing?: CompositeOptions;
  /**
   * Places the light at a finite position: CSS px from the stage's
   * padding-box origin, `z` above the base plane (> 0). Direct lighting then
   * varies per pixel, so nearby surfaces are brighter and a glossy floor shows
   * a highlight under the light. Cast shadows keep the `light` direction, so
   * aim `light` from the stage toward this position. Omitted keeps the purely
   * directional light. Physical layer only.
   */
  lightPosition?: { x: number; y: number; z: number };
  /** Explicit opaque sRGB stage albedo (#rgb/#rrggbb/rgb()/rgba()). Enables a matte physical floor over the stage padding box. */
  basePlaneColor?: string;
  /**
   * High-contrast policy. `"auto"` (default): `prefers-contrast: more` /
   * `forced-colors: active` disables the physical layer so the app's own
   * high-contrast styles apply to the untouched semantic DOM. `true` forces
   * this off-enhancement, `false` keeps enhancement regardless.
   */
  highContrast?: boolean | "auto";
  /** Wrapper element (the stage) props. */
  className?: string;
  style?: CSSProperties;
  /** Renderer/integration error reporter (default `console.error`). */
  onError?: (error: unknown) => void;
  /** Called with the created `UkiboriDom` (or null) — test/advanced seam. */
  onReady?: (layer: UkiboriDom | null) => void;
  /** Render scheduler forwarded to the layer — test seam. */
  schedule?: (cb: () => void) => void;
  /**
   * Adaptive interactive quality (WebGPU only; default `true`). While the
   * light (or intensity / environment / exposure / light position) is moving
   * and the GPU does not fit the display's frame budget, frames render at a
   * lighter tier (coarser shadow sweep, sparser bloom gather), and one
   * full-quality frame is drawn `settleMs` (default 150 ms) after the motion
   * stops. Static and geometry frames are always full quality; a GPU within
   * budget never leaves full quality. `false` disables it; `{ tier: "medium"
   * | "low" | "full" }` fixes the tier of every frame (testing / debugging).
   * Changing it keeps the layer.
   */
  adaptiveQuality?: AdaptiveQualitySetting;
  children?: ReactNode;
}

export interface SurfaceOwnProps {
  /** Polymorphic element type; semantic elements stay real (button, input, ...). */
  as?: ElementType;
  /**
   * RENDERER scene identity, STABLE for the mounted lifetime (required
   * invariant for the physical path). Defaults to an unconditional `useId()`.
   * This is separate from the ordinary DOM `id` prop (which is forwarded to
   * the element untouched). Prop updates use the retained `updateSurface`
   * path so the scene insertion/paint order never changes.
   */
  sceneId?: string;
  /** Shape source. In addition to renderer rounded rect/mask shapes, the DOM
   * integration accepts the authoring-only `svgPath` descriptor and converts
   * it to a coverage mask. Defaults to a rounded rect with the corner radius
   * measured from the element's CSS. `null` = do not register (plain semantic
   * DOM; used by <UkiboriText> before its mask exists). */
  shape?: DomShape | null;
  /**
   * #52 compositing-only intent (NOT scene data — never forwarded to the
   * renderer): delegate this surface's DOM TEXT INK to its physical glyph,
   * which then becomes the visual representation. INTERNAL: only
   * <UkiboriText> sets this, because it rasterizes its own text into the
   * mask. A generic mask surface (icon silhouette etc.) must NOT set it —
   * its DOM text stays DOM-owned and visible above the physical relief.
   */
  delegateTextInk?: boolean;
  /** Absolute scene z of the surface base (CSS px, #13). */
  elevation?: number;
  /** Profile height range above the base (CSS px). */
  thickness?: number;
  /** Inward bevel band width (CSS px). */
  bevelWidth?: number;
  /** Local height profile descriptor (default bevel). */
  profile?: HeightProfile;
  /** Renderer material ref (presets: silicone / matte / metal; or a table
   * ref provided to the layer). */
  material?: string;
  castsShadow?: boolean;
  receivesShadow?: boolean;
  /** CSS-approximation variant — applied only in `backend="css"` mode. */
  variant?: Variant;
  /** CSS-approximation corner radius — applied only in css mode (the
   * physical path uses `shape.radius` or the measured border-radius). */
  radius?: number;
  /** CSS-approximation material token overrides (css mode only). */
  materialOverrides?: MaterialTokensOverride;
}

/**
 * Polymorphic props for Surface: DOM props are resolved per element type C,
 * so `as="button"` accepts button-specific props (type, onClick, ...) and
 * rejects props of other elements at compile time.
 */
export type PolymorphicSurfaceProps<C extends ElementType = "div"> = Omit<
  ComponentPropsWithRef<C>,
  keyof SurfaceOwnProps | "as"
> &
  SurfaceOwnProps & { as?: C };

/** UkiboriText: a DOM-owned accessible text node whose glyph participates in
 * the physical scene through the #19 mask geometry path. It is a span with
 * the full polymorphic Surface props (style, className, events, ...). */
export type UkiboriTextProps = Omit<PolymorphicSurfaceProps<"span">, "children"> & {
  text: string;
  /** Canvas font used for the mask rasterization (defaults to the element's
   * computed font). Rasterization stays outside the renderer core. */
  font?: string;
};

/**
 * #59 imperative handle of a <Bake> boundary. Obtain it with a ref
 * (`useRef<BakeHandle>(null)`) and call `invalidate()` when the baked
 * subtree actually changed (theme-dependent geometry, generated-artwork seed,
 * layout mode, static label, font-dependent geometry, responsive static
 * reconstruction).
 */
export interface BakeHandle {
  /**
   * Mark every surface inside this bake boundary dirty. NOT a synchronous
   * recomputation: the re-measure / re-bake runs through Ukibori's normal
   * coalesced update (the next scheduled render), after which the boundary
   * returns to the retained fast path. Repeated `invalidate()` calls before
   * that update coalesce into exactly one rebake. Safe to call before the
   * physical layer exists (SSR / hydration) — it is a no-op then.
   */
  invalidate(): void;
}

/**
 * #59 <Bake> props: a static physical scene retention boundary. The subtree's
 * surfaces participate in the SAME physical scene (height composition,
 * ownership, shadows, lighting) but are excluded from ordinary DOM
 * mutation-driven re-measurement until `bakeRef.current?.invalidate()` is
 * called (or a forced invalidation runs: a scroll event, a viewport resize, a
 * font load, a layout change of any boundary member via ResizeObserver —
 * which rebakes the whole boundary — or a prop update on the surface).
 *
 * Bake is NOT a final-image cache: static geometry stays in the scene so
 * dynamic caster -> baked receiver and baked caster -> dynamic receiver
 * shadows keep working.
 *
 * Nested <Bake> boundaries are allowed: a surface always belongs to the
 * NEAREST enclosing boundary (the inner one overrides the outer), and an
 * outer `invalidate()` CASCADES into its descendant boundaries (their layout
 * can be repositioned by the outer subtree). An inner `invalidate()` never
 * cascades upward.
 */
export interface BakeProps {
  children?: ReactNode;
}

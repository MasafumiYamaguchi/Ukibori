// #30 golden fixture catalog.
//
// The single source of truth for the parity fixture set. Every fixture has a
// STABLE ID and explicit metadata:
//
//   - `id`: stable fixture identifier (never reused; renaming a fixture is a
//     catalog version change)
//   - `categories`: semantic categories covered (controlled vocabulary in
//     CATEGORIES; REQUIRED_COVERAGE pins the brief coverage list)
//   - `dpr`: device pixel ratio (1 / 1.5 / 2)
//   - `scene` / synthetic dims / `renders`: the concrete geometry, light,
//     environment, exposure and material parameters (finalized into `params`)
//   - `options`: normal/shadow/lighting/composite options (finalized)
//   - `buffers`: the buffers compared for the fixture and their comparison
//     policy (looked up in the central POLICY_TABLE)
//   - `golden`: when true, static CPU golden digests are checked in for every
//     compared buffer under `goldens/cpu-goldens.json`
//
// The catalog is versioned: bump CATALOG_VERSION when a fixture changes so a
// stale digest can never be silently preserved. The canonical golden payload
// additionally embeds logical/render dimensions, DPR and the full relevant
// parameter set, so a dimension/parameter change cannot preserve a stale
// digest accidentally.
//
// Scene construction mirrors the pre-#30 harness exactly; no scene feature is
// invented here. Only translation/size (position/size) and DPR transforms are
// supported by the scene contract —there is NO rotation/skew support, and
// the catalog never claims any.

import {
  FIELD_POLICY,
  FINAL_IMAGE_POLICY,
  LIGHTING_COLOR_POLICY,
  VISIBILITY_POLICY,
} from "./parity-policy.mjs";

export const CATALOG_VERSION = 13;

// #48 adversarial ShadowPass fixtures.  The real-WebGPU parity harness uses
// this explicit set as a runtime gate (rather than relying on fixture names
// or source-string checks alone).
export const ISSUE_48_ADVERSARIAL_FIXTURE_IDS = Object.freeze([
  "shadow-thin-caster-aabb-edge",
  "shadow-bilinear-support-boundary",
  "shadow-scene-edge-last-valid-step",
  "shadow-negative-threshold-cull-guard",
  "shadow-dense-full-frame-hard",
  "shadow-dense-full-frame-soft",
  "shadow-prefix-dz-positive-before-boundary",
  "shadow-prefix-dz-positive-after-boundary",
  "shadow-prefix-dz-zero",
  "shadow-prefix-dz-negative",
  "shadow-prefix-receiver-above-height",
  "shadow-prefix-small-positive-dz",
  "shadow-prefix-large-valid-stepcount",
  "shadow-prefix-nondyadic-0.1",
  "shadow-prefix-nondyadic-0.3",
  "shadow-prefix-height-equality",
  "shadow-prefix-xy-height-same-step",
]);

// ---------------------------------------------------------------------------
// Central comparison policy table (#30; parity policy v1 —
// docs/reports/PARITY_POLICY.md). One declaration, used by the browser
// harness, the static-CPU-golden canonicalization and every report.
//
//   - `tolerance`: the CPU-reference-vs-GPU bound (values come from
//     test-browser/parity-policy.mjs, the single source of the numbers)
//   - `goldenQuantum`: the quantization step the static CPU goldens hash f32
//     buffers with. It is deliberately DECOUPLED from `tolerance`: the
//     goldens are a CPU-reference regression check, so loosening the
//     CPU/GPU tolerance must never change (or weaken) a golden digest.
// ---------------------------------------------------------------------------

const POLICY_REFERENCE = "docs/reports/PARITY_POLICY.md";

export const POLICY_TABLE = Object.freeze([
  {
    buffer: "encodedHeader",
    policy: "exact",
    tolerance: 0,
    goldenQuantum: 0,
    description: "encoded scene/header bytes: exact (the #24 frozen ABI)",
  },
  {
    buffer: "coverage",
    policy: "exact",
    tolerance: 0,
    goldenQuantum: 0,
    description: "coverage: exact (discrete decision)",
  },
  {
    buffer: "objectId",
    policy: "exact",
    tolerance: 0,
    goldenQuantum: 0,
    description: "object ID: exact (discrete decision)",
  },
  {
    buffer: "materialId",
    policy: "exact",
    tolerance: 0,
    goldenQuantum: 0,
    description: "material ID: exact (discrete decision)",
  },
  {
    buffer: "visibility",
    policy: "visibility-boundary",
    tolerance: VISIBILITY_POLICY.soft.abs,
    goldenQuantum: 0,
    description:
      "raw shadow visibility (" + POLICY_REFERENCE + "): finite and inside [0,1]. " +
      "HARD (angularRadius 0 or samples 1): binary 0/1, equal to the CPU reference " +
      "except 0<->1 flips on boundary texels (3x3 reference neighborhood not uniform). " +
      "SOFT: |gpu - cpu| <= 1/64 except on boundary texels. Boundary deviations are " +
      "budgeted per field: max(4, floor(0.5% of the texels)) unless the fixture " +
      "overrides parityBudget.visibility",
  },
  {
    buffer: "visibility-reconstructed",
    policy: "visibility-boundary",
    tolerance: VISIBILITY_POLICY.soft.abs,
    goldenQuantum: 0,
    description:
      "SOFT reconstructed / half-resolution upsampled visibility: finite, inside [0,1], " +
      "|gpu - cpu| <= 1/64 except on boundary texels within the boundary budget; " +
      "max abs / max ulp errors are always reported",
  },
  {
    buffer: "visibility-reconstructed-hard",
    policy: "visibility-boundary",
    tolerance: VISIBILITY_POLICY.soft.abs,
    goldenQuantum: 0,
    description:
      "HARD ring-rule refinement (k/16 display field): finite, inside [0,1], " +
      "|gpu - cpu| <= 1/64 except on boundary texels within the boundary budget",
  },
  {
    buffer: "height",
    policy: "abs-tolerance",
    tolerance: FIELD_POLICY.height.abs,
    goldenQuantum: 1e-4,
    description:
      "height: |gpu - cpu| <= 5e-4 logical px (the razor-edge perturbation every " +
      "shadow fixture is proven stable under)",
  },
  {
    buffer: "casterHeight",
    policy: "abs-tolerance",
    tolerance: FIELD_POLICY.casterHeight.abs,
    goldenQuantum: 1e-4,
    description: "caster height: |gpu - cpu| <= 5e-4 logical px (same bound as height)",
  },
  {
    buffer: "normal",
    policy: "component-length-tolerance",
    tolerance: FIELD_POLICY.normal.component,
    goldenQuantum: 1e-4,
    description: "normals: finite, per-component error <= 1e-3 and |length - 1| <= 1e-3",
  },
  {
    buffer: "diffuse",
    policy: "abs-rel-tolerance",
    tolerance: FIELD_POLICY.diffuse.abs,
    goldenQuantum: 1e-3,
    description: "diffuse: finite, |gpu - cpu| <= 1e-3 + 1e-3 * |cpu|",
  },
  {
    buffer: "specular",
    policy: "abs-rel-tolerance",
    tolerance: FIELD_POLICY.specular.abs,
    goldenQuantum: 1e-3,
    description: "specular: finite, |gpu - cpu| <= 1e-3 + 1e-3 * |cpu|",
  },
  {
    buffer: "lightingColor",
    policy: "rgba8-boundary",
    tolerance: LIGHTING_COLOR_POLICY.channelTolerance,
    goldenQuantum: 1,
    description:
      "packed lighting RGBA8: alpha exactly 255 on both sides; every color channel " +
      "within 1 step, 2 steps on boundary texels within the boundary budget",
  },
  {
    buffer: "canvas",
    policy: "canvas-rgba8-boundary",
    tolerance: FINAL_IMAGE_POLICY.channelTolerance,
    goldenQuantum: 1,
    description:
      "final premultiplied canvas RGBA8: every channel within 1 step, 2 steps on " +
      "shadow/ownership boundary pixels within the boundary budget; reference alpha " +
      "0 and 255 must match exactly and r,g,b <= a is required (no invalid " +
      "premultiplied value)",
  },
]);

export function policyFor(bufferName) {
  return POLICY_TABLE.find((entry) => entry.buffer === bufferName) ?? null;
}

// ---------------------------------------------------------------------------
// Semantic category vocabulary and the required brief coverage.
// ---------------------------------------------------------------------------

export const CATEGORIES = Object.freeze([
  // shapes / profiles
  "analytic-shape",
  "rounded-surface",
  "bevel",
  "no-bevel",
  "mask-shape",
  "glyph-shape",
  // transform / ownership / order
  "translation",
  "resize",
  "overlap",
  "ownership-tie",
  "paint-order",
  "clipping",
  "offscreen",
  // scene states
  "empty-scene",
  "unowned-lit-background",
  "opaque-owned-pixels",
  "translucent-shadow-pixels",
  // dpr / extents
  "dpr-1",
  "dpr-1.5",
  "dpr-2",
  "fractional-extent",
  // buffers
  "height-field",
  "coverage",
  "object-id",
  "material-id",
  "caster-height",
  // normals
  "normal-flat",
  "normal-edge-bevel",
  "normal-boundary",
  "normal-synthetic",
  "extreme-f32",
  "subnormal",
  // shadow
  "shadow-visibility",
  "shadow-no-shadow-vertical",
  "shadow-opposing-directions",
  "shadow-occluder-receiver-separation",
  "shadow-max-distance",
  "shadow-options",
  "shadow-synthetic",
  // #41 area-light soft shadows
  "soft-shadow",
  "penumbra-separation",
  "sampling-boundary",
  "threshold-equality",
  // #43 edge-aware visibility reconstruction
  "reconstruction",
  "cast-flag",
  "receive-flag",
  // lighting / environment / exposure
  "lighting",
  "light-color",
  "material-silicone",
  "material-matte",
  "material-metal",
  "material-base",
  "material-override",
  "light-direction-change",
  "environment-off",
  "environment-on",
  "exposure-zero",
  "exposure-low",
  "exposure-default",
  "exposure-high",
  "exposure-extreme-finite",
  "lighting-options",
  "degenerate-half-vector",
  // canvas presentation
  "canvas-composition",
  "canvas-format-normalization",
  "canvas-transparency",
  "canvas-resize",
  "canvas-clipped-output",
  "composite-options",
  // static goldens
  "static-golden",
]);

/**
 * The brief's coverage list, expressed as category names. The structural
 * tests require every entry to be covered by at least one fixture.
 */
export const REQUIRED_COVERAGE = Object.freeze([
  "analytic-shape",
  "bevel",
  "mask-shape",
  "glyph-shape",
  "translation",
  "overlap",
  "ownership-tie",
  "paint-order",
  "clipping",
  "offscreen",
  "empty-scene",
  "unowned-lit-background",
  "opaque-owned-pixels",
  "translucent-shadow-pixels",
  "dpr-1",
  "dpr-1.5",
  "dpr-2",
  "fractional-extent",
  "height-field",
  "coverage",
  "object-id",
  "material-id",
  "caster-height",
  "normal-flat",
  "normal-edge-bevel",
  "normal-boundary",
  "shadow-visibility",
  "shadow-no-shadow-vertical",
  "shadow-opposing-directions",
  "shadow-occluder-receiver-separation",
  "shadow-max-distance",
  "material-silicone",
  "material-matte",
  "material-metal",
  "light-direction-change",
  "environment-off",
  "environment-on",
  "exposure-zero",
  "exposure-low",
  "exposure-default",
  "exposure-high",
  "exposure-extreme-finite",
  "canvas-composition",
  "canvas-format-normalization",
  "canvas-transparency",
  "canvas-resize",
  "canvas-clipped-output",
  "reconstruction",
]);

/** Buffers every integrated compute fixture compares (full-chain passes). */
export const COMPUTE_CHAIN_BUFFERS = Object.freeze([
  "height",
  "coverage",
  "objectId",
  "materialId",
  "casterHeight",
  "normal",
  "visibility",
  "diffuse",
  "specular",
  "lightingColor",
]);

// ---------------------------------------------------------------------------
// Catalog construction (the `api` is the renderer API object; the same
// catalog drives the browser harness and the Node golden tooling).
// ---------------------------------------------------------------------------

export function createCatalog(api) {
  const { createScene, encodeScene } = api;

  // largest finite f32 and the minimum positive subnormal (both f32-exact in
  // JS); used by the #26 extreme-normal fixtures
  const F32_MAX = 3.4028234663852886e38;
  const MIN_POSITIVE_SUBNORMAL = 1.401298464324817e-45;

  /** DPR 1/1.5/2 with explicit scene-unit sampling scales (scale = 0.5 * dpr). */
  const DPR_NORMAL_OPTIONS = {
    1: { scaleX: 0.5, scaleY: 0.5, normalScale: 1 },
    1.5: { scaleX: 0.75, scaleY: 0.75, normalScale: 1 },
    2: { scaleX: 1, scaleY: 1, normalScale: 1 },
  };

  // #27 shadow fixtures. All surfaces use integer positions/sizes and
  // f32-exact integer (or exact half/quarter) elevations and thicknesses, so
  // the composed full/caster fields are f32-exact on both the CPU oracle and
  // the GPU; decisions keep >= ~0.05 scene-unit margins (the harness also
  // runs the +/-5e-4 stability pre-check, which would reject any razor edge).
  // Lights use the fixed #13 sign convention (direction FROM the receiver
  // TOWARD the light).
  const LIGHT_FROM_RIGHT = { x: 0.70710678, y: 0, z: 0.70710678 };
  const LIGHT_FROM_LEFT = { x: -0.70710678, y: 0, z: 0.70710678 };
  const LIGHT_VERTICAL = { x: 0, y: 0, z: 1 };
  const LIGHT_NEAR_VERTICAL = { x: 0.1, y: 0, z: 0.995 };
  const LIGHT_HORIZONTAL = { x: 1, y: 0, z: 0 };
  const LIGHT_SHALLOW_LEFT = { x: -0.9, y: 0, z: 0.1 };
  const LIGHT_SELF_SHADOW = { x: 0.89442719, y: 0, z: 0.4472136 };

  function flatScene() {
    return createScene({
      width: 100,
      height: 80,
      surfaces: [
        {
          id: "flat",
          position: { x: 10, y: 20 },
          size: { x: 60, y: 40 },
          elevation: 2,
          thickness: 3,
          shape: { kind: "roundedRect", radius: 8 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
  }

  function bevelScene() {
    return createScene({
      width: 100,
      height: 80,
      surfaces: [
        {
          id: "bevel",
          position: { x: 20, y: 10 },
          size: { x: 50, y: 30 },
          elevation: 1,
          thickness: 5,
          bevelWidth: 4,
          shape: { kind: "roundedRect", radius: 12 },
          profile: { kind: "bevel" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
  }

  function emptyScene() {
    return createScene({ width: 64, height: 48, surfaces: [] });
  }

  function zeroHeightScene() {
    return createScene({
      width: 40,
      height: 40,
      surfaces: [
        {
          id: "zero",
          position: { x: 5, y: 5 },
          size: { x: 20, y: 20 },
          elevation: 0,
          thickness: 0,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
  }

  function tieScene() {
    // a and b are identical flat rects (exact height ties -> later b wins);
    // c sits higher and wins where it overlaps either.
    const flat = (id, position, size) => ({
      id,
      position,
      size,
      elevation: 1,
      thickness: 2,
      shape: { kind: "roundedRect", radius: 0 },
      profile: { kind: "flat" },
      material: "silicone",
      castsShadow: false,
      receivesShadow: false,
    });
    return createScene({
      width: 60,
      height: 60,
      surfaces: [
        flat("a", { x: 5, y: 5 }, { x: 30, y: 30 }),
        flat("b", { x: 15, y: 15 }, { x: 30, y: 30 }),
        {
          ...flat("c", { x: 10, y: 10 }, { x: 15, y: 15 }),
          elevation: 5,
          thickness: 1,
          material: "metal",
        },
      ],
    });
  }

  function clipScene() {
    return createScene({
      width: 50,
      height: 40,
      surfaces: [
        {
          id: "clipped",
          position: { x: -10, y: -5 },
          size: { x: 30, y: 20 },
          elevation: 2,
          thickness: 2,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
        {
          id: "offscreen",
          position: { x: 200, y: 200 },
          size: { x: 10, y: 10 },
          elevation: 9,
          thickness: 9,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
  }

  function fracScene() {
    // 13x9 logical scene: dpr 1.5 -> 19x13 and dpr 2 -> 26x18 (fractional
    // floor render extents), dpr 1 -> 13x9.
    return createScene({
      width: 13,
      height: 9,
      surfaces: [
        {
          id: "frac",
          position: { x: 2, y: 1 },
          size: { x: 8, y: 6 },
          elevation: 1,
          thickness: 2,
          shape: { kind: "roundedRect", radius: 2 },
          profile: { kind: "flat" },
          material: "silicone",
          castsShadow: false,
          receivesShadow: false,
        },
      ],
    });
  }

  function maskSurface(id, mask, position, size, elevation, thickness) {
    return {
      id,
      position,
      size,
      elevation,
      thickness,
      shape: { kind: "mask", mask },
      profile: { kind: "flat" },
      material: "silicone",
      castsShadow: false,
      receivesShadow: false,
    };
  }

  function maskScene(mask, label) {
    // 4x4 mask mapped isotropically onto an 8x8 surface; texel centers stay
    // >= 0.2 mask-pixels away from every silhouette boundary.
    return createScene({
      width: 16,
      height: 16,
      surfaces: [
        maskSurface(label, mask, { x: 2, y: 2 }, { x: 8, y: 8 }, 0, 3),
      ],
    });
  }

  function multiMaskScene() {
    const f32Edge = new Float32Array([
      0.75, 0.5, 0.75, 0.75,
      0.75, 0, 0, 0,
      0.75, 0, 0, 0,
      0.75, 0, 0, 0,
    ]);
    const u8Full = new Uint8Array(9).fill(255);
    return createScene({
      width: 20,
      height: 20,
      surfaces: [
        maskSurface("mm-f32", { width: 4, height: 4, alpha: f32Edge }, { x: 2, y: 2 }, { x: 8, y: 8 }, 0, 2),
        maskSurface("mm-u8", { width: 3, height: 3, alpha: u8Full }, { x: 10, y: 6 }, { x: 6, y: 6 }, 1, 2),
      ],
    });
  }

  /** Small synthetic f32-exact GPU-resident height field for normal fixtures. */
  function synthHeight(width, height, fn) {
    const field = new Float32Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        field[y * width + x] = Math.fround(fn(x, y));
      }
    }
    return field;
  }

  function shadowSurface(partial) {
    return {
      id: "s",
      position: { x: 0, y: 0 },
      size: { x: 10, y: 10 },
      elevation: 0,
      thickness: 0,
      shape: { kind: "roundedRect", radius: 0 },
      profile: { kind: "flat" },
      material: "silicone",
      castsShadow: true,
      receivesShadow: true,
      ...partial,
    };
  }

  function shadowScene(width, height, surfaces, light, shadowOptions) {
    return {
      scene: createScene({
        width,
        height,
        surfaces,
        light: { direction: light, intensity: 1 },
      }),
      shadowOptions,
    };
  }

  /**
   * The #17 two-level fixture: a 6-unit slab on NO_OWNER background receivers
   * (no panel surface). The slab covers render texels 8..13 x 2..3 at dpr 1.
   */
  function twoLevelScene(light, shadowOptions) {
    return shadowScene(16, 16, [shadowSurface({
      id: "slab",
      position: { x: 8, y: 2 },
      size: { x: 6, y: 2 },
      elevation: 6,
    })], light, shadowOptions);
  }

  /**
   * #41 area-light soft-shadow fixture: the light carries an angular radius
   * (radians) and the shadow options pin the deterministic sample count. The
   * slab elevation sets the caster/receiver separation that widens the
   * penumbra ring around the hard shadow.
   */
  function softShadowScene(angularRadius, samples, separation) {
    return {
      scene: createScene({
        width: 16,
        height: 16,
        surfaces: [shadowSurface({
          id: "slab",
          position: { x: 8, y: 2 },
          size: { x: 6, y: 2 },
          elevation: separation,
        })],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius },
      }),
      // the historical FULL-resolution soft raster (the half-resolution
      // default has its own fixtures, `halfResolutionSoftScene`)
      shadowOptions: { samples, resolution: "full" },
    };
  }

  /**
   * #43 reconstructed-soft-shadow fixture: the #41 soft scene with explicit
   * reconstruction options; the harness ALSO dispatches the real
   * ReconstructionPass and compares its output against the actual
   * TypeScript reconstructVisibility oracle (exact equality).
   */
  function softShadowReconstructionScene(angularRadius, samples, separation, radius) {
    return {
      ...softShadowScene(angularRadius, samples, separation),
      reconstructionOptions: { enabled: true, radius },
    };
  }

  /**
   * #43 PORTABLE reconstructed-canvas presentation scene (only used by the
   * `present-reconstructed-soft-shadow` canvas fixtures).
   *
   * Reconstructed visibility is a NON-DYADIC tap average, so the
   * premultiplied canvas products (shadowAlpha x strength, tint x strength)
   * can land arbitrarily close to an 8-bit rounding boundary and flip by one
   * byte under the small unorm8 encode variance legal backends exhibit. This
   * scene + the fixture's composite options were chosen by sweeping
   * geometry/samples/radius/tint so that the measured minimum quantization
   * margin (see oracle.reconstructedCanvasQuantizationReport) is comfortably
   * above the observed ~0.057 flip envelope —while the soft path,
   * reconstruction and a visible shadow remain real.
   *
   * #53: the kernel is the value-bilateral box (a Gaussian weight in
   * VISIBILITY value) instead of the #43 plain gated average, so the swept
   * values changed; the re-swept configuration keeps the original geometry,
   * samples and composite options and raises the radius 3 -> 4, measuring a
   * min margin of ~0.107 byte units (safety factor ~722x over the 2e-6
   * reconstruction-tolerance drift).
   */
  function portableReconstructedScene(lightOverrides = {}) {
    return {
      scene: createScene({
        width: 16,
        height: 16,
        surfaces: [shadowSurface({
          id: "slab",
          position: { x: 8, y: 2 },
          size: { x: 4, y: 2 },
          elevation: 2,
        })],
        // #45: `lightOverrides` may carry a linear-RGB `color` (e.g. the
        // warm fixture) — createScene sanitizes it; the shadow/reconstruction
        // fields stay color-invariant.
        light: {
          direction: LIGHT_FROM_RIGHT,
          intensity: 1,
          angularRadius: Math.fround(0.25),
          ...lightOverrides,
        },
      }),
      shadowOptions: { samples: 8, resolution: "full", reconstruction: { enabled: true, radius: 4 } },
    };
  }

  /**
   * Half-resolution soft raster fixture (`resolution: "half"`, the default):
   * the ShadowPass writes the ceil(W/2) x ceil(H/2) raster that must equal the
   * CPU `computeDecimatedVisibility` EXACTLY, and the harness always runs the
   * reconstruction pass in upsample mode (2) against `upsampleVisibility`
   * with the reconstruction tolerance. `samples` undefined uses the renderer
   * default (4). `extraSurfaces` adds receivers (thin parts) next to the slab.
   */
  function halfResolutionSoftScene({
    width = 16,
    height = 16,
    separation = 10,
    samples,
    reconstruction,
    extraSurfaces = [],
    mask = false,
  } = {}) {
    const caster = mask
      ? shadowSurface({
          id: "glyph",
          position: { x: 6, y: 6 },
          size: { x: 8, y: 8 },
          elevation: 4,
          shape: { kind: "mask", mask: { width: 4, height: 4, alpha: new Float32Array(16).fill(1) } },
        })
      : shadowSurface({
          id: "slab",
          position: { x: 8, y: 2 },
          size: { x: 6, y: 3 },
          elevation: separation,
        });
    return {
      scene: createScene({
        width,
        height,
        surfaces: [caster, ...extraSurfaces],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius: Math.fround(0.2) },
      }),
      shadowOptions: {
        ...(samples !== undefined ? { samples } : {}),
        ...(reconstruction !== undefined ? { reconstruction } : {}),
      },
      ...(reconstruction !== undefined ? { reconstructionOptions: reconstruction } : {}),
    };
  }

  /** Non-casting top (4.5) fully covering a lower casting slab (4). */
  function nonCastingTopScene() {
    return shadowScene(16, 16, [
      shadowSurface({ id: "caster", position: { x: 3, y: 3 }, size: { x: 10, y: 10 }, elevation: 4 }),
      shadowSurface({
        id: "top",
        position: { x: 3, y: 3 },
        size: { x: 10, y: 10 },
        elevation: 4.5,
        castsShadow: false,
      }),
    ], LIGHT_FROM_RIGHT);
  }

  /** A receiving panel with a casting button (receivesShadow true/false pair). */
  function panelButtonScene(receivesShadow) {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "panel",
        position: { x: 0, y: 0 },
        size: { x: 16, y: 16 },
        elevation: 0,
        castsShadow: false,
        receivesShadow,
      }),
      shadowSurface({
        id: "btn",
        position: { x: 3, y: 3 },
        size: { x: 10, y: 10 },
        elevation: 4,
      }),
    ], LIGHT_FROM_RIGHT);
  }

  /** Casting/non-casting bilinear boundary with a shallow light from the left. */
  function bilinearBoundaryScene() {
    return shadowScene(16, 16, [
      shadowSurface({ id: "caster", position: { x: 3, y: 3 }, size: { x: 5, y: 10 }, elevation: 4 }),
      shadowSurface({
        id: "adj",
        position: { x: 8, y: 3 },
        size: { x: 4, y: 10 },
        elevation: 0,
        castsShadow: false,
      }),
    ], LIGHT_SHALLOW_LEFT);
  }

  /** Exact f32 equality at the threshold: a 0.5-tall caster must stay lit. */
  function equalityThresholdScene() {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "half",
        position: { x: 3, y: 6 },
        size: { x: 4, y: 2 },
        elevation: 0,
        thickness: 0.5,
      }),
    ], LIGHT_HORIZONTAL);
  }

  /** Strict comparison above the threshold: a 0.75-tall caster blocks. */
  function strictThresholdScene() {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "threeQuarter",
        position: { x: 3, y: 6 },
        size: { x: 4, y: 2 },
        elevation: 0,
        thickness: 0.75,
      }),
    ], LIGHT_HORIZONTAL);
  }

  /** Overlap/tie ordering: identical ties (a/b) and a higher c (c wins). */
  function tieOverlapScene() {
    return shadowScene(16, 16, [
      shadowSurface({ id: "a", position: { x: 2, y: 2 }, size: { x: 8, y: 8 }, elevation: 1, thickness: 2 }),
      shadowSurface({ id: "b", position: { x: 4, y: 4 }, size: { x: 8, y: 8 }, elevation: 1, thickness: 2 }),
      shadowSurface({ id: "c", position: { x: 3, y: 3 }, size: { x: 4, y: 4 }, elevation: 5, thickness: 1 }),
    ], LIGHT_FROM_RIGHT);
  }

  /** A solid mask glyph as the caster (full-ink 4x4 mask on an 8x8 surface). */
  function maskCasterScene() {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "glyph",
        position: { x: 6, y: 6 },
        size: { x: 8, y: 8 },
        elevation: 4,
        shape: { kind: "mask", mask: { width: 4, height: 4, alpha: new Float32Array(16).fill(1) } },
      }),
    ], LIGHT_FROM_RIGHT);
  }

  /** A tapered one-texel mask tip for exact hard reconstruction parity. */
  function taperedTipMaskCasterScene() {
    const rows = ["00100", "01110", "11111", "01110", "00100"];
    const alpha = new Float32Array(rows.flatMap((row) => [...row].map(Number)));
    return shadowScene(20, 20, [
      shadowSurface({
        id: "tapered-tip",
        position: { x: 7, y: 7 },
        size: { x: 5, y: 5 },
        elevation: 4,
        shape: { kind: "mask", mask: { width: 5, height: 5, alpha } },
      }),
    ], LIGHT_FROM_RIGHT);
  }

  /**
   * #41 soft variant of the mask/glyph caster: same geometry, cone-sampled
   * light. The penumbra ring exercises fractional visibility through the
   * mask SDF path on both backends.
   */
  function softShadowMaskCaster(angularRadius, samples) {
    return {
      scene: createScene({
        width: 16,
        height: 16,
        surfaces: [shadowSurface({
          id: "glyph",
          position: { x: 6, y: 6 },
          size: { x: 8, y: 8 },
          elevation: 4,
          shape: { kind: "mask", mask: { width: 4, height: 4, alpha: new Float32Array(16).fill(1) } },
        })],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1, angularRadius },
      }),
      // the historical FULL-resolution soft raster (the half-resolution
      // default has its own fixtures, `halfResolutionSoftScene`)
      shadowOptions: { samples, resolution: "full" },
    };
  }

  /**
   * #43 reconstructed variant of the mask/glyph caster: the glyph silhouette
   * must be preserved by the reconstruction's ownership/height edge gates —
   * the reconstructed field never bleeds across the glyph boundary.
   */
  function softShadowMaskCasterReconstruction(angularRadius, samples, radius) {
    return {
      ...softShadowMaskCaster(angularRadius, samples),
      reconstructionOptions: { enabled: true, radius },
    };
  }

  /**
   * Clipped caster whose shadow reaches the visible field + offscreen caster.
   * The caster's left edge is offscreen (x -10) and its right edge (x 10) is
   * visible; with the light FROM THE LEFT the shadow falls onto the visible
   * base-plane texels right of x 10 (rows inside the caster's band).
   */
  function clippedCasterScene() {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "clipped",
        position: { x: -10, y: 4 },
        size: { x: 20, y: 8 },
        elevation: 3,
        thickness: 3,
      }),
      shadowSurface({
        id: "offscreen",
        position: { x: 200, y: 200 },
        size: { x: 10, y: 10 },
        elevation: 9,
        thickness: 9,
      }),
    ], LIGHT_FROM_LEFT);
  }

  /**
   * Fractional render extents with a casting surface: the logical 13x9 scene
   * maps to 19x13 (dpr 1.5) and 26x18 (dpr 2). A tall 7-top caster keeps the
   * shadow margins wide at every dpr.
   */
  function fracShadowScene() {
    return shadowScene(13, 9, [
      shadowSurface({
        id: "frac",
        position: { x: 2, y: 1 },
        size: { x: 8, y: 6 },
        elevation: 1,
        thickness: 6,
      }),
    ], LIGHT_FROM_RIGHT);
  }

  /**
   * Synthetic GPU-resident self-shadow fixture (like the #26 synth normals):
   * a f32-exact ramp H(x) = 0.55 * x with the ray ascending 0.5 per scene
   * unit. The ramp texels self-occlude with bias 0 (every ramp texel is
   * blocked; the sample/rayZ gap grows 0.0447 per step, so every decision
   * keeps a >= ~0.02 margin) and the bias-2 set suppresses every occlusion.
   */
  function selfShadowSynthFixture() {
    return {
      name: "shadow-synth-self-shadow-bias-sets",
      shadowSynth: true,
      width: 16,
      height: 16,
      field: synthHeight(16, 16, (x) => 0.55 * x),
      optionSets: [
        { stepSize: 0.5, bias: 0, maxDistance: 100 },
        { stepSize: 0.5, bias: 2, maxDistance: 100 },
      ],
      scene: shadowScene(16, 16, [
        // dummy casting surface: hasCasters = 1 (the shader marches using the
        // synthetic fields) and its top (10) is a conservative maxCasterHeight
        // bound above the ramp max (8.25)
        shadowSurface({
          id: "dummy",
          position: { x: 0, y: 0 },
          size: { x: 16, y: 16 },
          elevation: 10,
        }),
      ], LIGHT_SELF_SHADOW).scene,
    };
  }

  /**
   * f32-vs-f64 threshold fixture: the caster top is f32(0.1 + 0.2) =
   * 0.30000001192092896 (f32-exact in both the composed CPU field and the
   * composed GPU field) and the f32 threshold f32(0 + 0.3) equals it EXACTLY,
   * so the strict `>` comparison says LIT (equality) —while a naive f64
   * comparison (0.30000001192092896 > 0.3) would say BLOCKED. The equality is
   * value-exact in both arithmetic paths (not margin luck), so this fixture is
   * deliberately exempt from the +/-5e-4 perturbation pre-check.
   */
  function f32ThresholdScene() {
    return shadowScene(16, 16, [
      shadowSurface({
        id: "f32top",
        position: { x: 3, y: 6 },
        size: { x: 4, y: 2 },
        elevation: 0,
        thickness: 0.3,
      }),
    ], LIGHT_HORIZONTAL, { bias: 0.3 });
  }

  /**
   * #48 adversarial: a one-texel-wide caster sits beside the frame's right
   * edge. The ray samples exercise the conservative AABB interpolation pad
   * without relying on an oversized silhouette.
   */
  function thinCasterAabbEdgeScene() {
    return shadowScene(24, 16, [
      shadowSurface({
        id: "thin-edge",
        position: { x: 20, y: 4 },
        size: { x: 1, y: 8 },
        elevation: 4,
        thickness: 6,
      }),
    ], LIGHT_FROM_RIGHT, { stepSize: 0.5, bias: 0.5, maxDistance: 16 });
  }

  /**
   * #48 adversarial: fractional caster edges force bilinear support reads on
   * both sides of the AABB boundary. The shallow light makes those support
   * samples reachable from receiver texel centers.
   */
  function bilinearSupportBoundaryScene() {
    return shadowScene(24, 16, [
      shadowSurface({
        id: "bilinear-support",
        position: { x: 8.25, y: 3.5 },
        size: { x: 4.5, y: 7 },
        elevation: 6,
        thickness: 6,
        shape: { kind: "roundedRect", radius: 1 },
      }),
    ], LIGHT_FROM_LEFT, { stepSize: 0.25, bias: 0.5, maxDistance: 20 });
  }

  /**
   * #48 adversarial: maxDistance includes one sample just beyond the last
   * valid scene-center coordinate. The final in-bounds step is intentionally
   * close to the caster so the binary prefix and the historical break are
   * compared at the same boundary.
   */
  function sceneEdgeLastValidStepScene() {
    return shadowScene(12, 8, [
      shadowSurface({
        id: "last-step",
        position: { x: 8, y: 2 },
        size: { x: 2, y: 2 },
        elevation: 6,
        thickness: 6,
      }),
    ], LIGHT_FROM_RIGHT, { stepSize: 0.5, bias: 0.5, maxDistance: 16 });
  }

  /**
   * #48 adversarial: an off-screen caster leaves the in-frame caster field at
   * the zero base plane. A negative ray threshold therefore makes zero a
   * strict occluder; the AABB cull must not skip that read.
   */
  function negativeThresholdScene() {
    return shadowScene(12, 8, [
      shadowSurface({
        id: "offscreen-negative-threshold",
        position: { x: 100, y: 100 },
        size: { x: 2, y: 2 },
        elevation: 1,
        thickness: 1,
      }),
    ], { x: 1, y: 0, z: -0.2 }, { stepSize: 0.5, bias: 0, maxDistance: 4 });
  }

  /** Dense-frame hard/soft pair used to gate the AABB path on a real adapter. */
  function denseFullFrameScene(angularRadius, samples) {
    const base = shadowScene(24, 16, [
      shadowSurface({
        id: "dense-frame",
        position: { x: 1, y: 1 },
        size: { x: 22, y: 14 },
        elevation: 1,
        thickness: 8,
        shape: { kind: "roundedRect", radius: 4 },
        profile: { kind: "bevel" },
      }),
    ], LIGHT_FROM_RIGHT, { stepSize: 0.5, bias: 0.5, maxDistance: 32, samples, resolution: "full" });
    return {
      ...base,
      scene: createScene({
        ...base.scene,
        light: { ...base.scene.light, angularRadius: Math.fround(angularRadius) },
      }),
    };
  }

  /**
   * #48 exact-prefix real-WebGPU fixtures. The integrated scene is only used
   * to provide the validated light direction and the conservative caster-top
   * ABI bound; the two f32 fields are uploaded directly so height exits can be
   * placed independently of the receiver field. Every fixture compares the
   * production ShadowPass readback with the TypeScript oracle on a real
   * adapter, rather than relying on a source-string check.
   */
  function shadowPrefixSynthFixture(
    name,
    direction,
    shadowOptions,
    {
      maxHeight = 4,
      receiverHeight = 0,
      casterX0 = 8,
      casterX1 = 13,
      casterY0 = 1,
      casterY1 = 10,
    } = {},
  ) {
    const width = 24;
    const height = 12;
    const casterTop = Math.fround(maxHeight);
    const heightField = synthHeight(width, height, () => receiverHeight);
    const casterField = synthHeight(width, height, (x, y) =>
      x >= casterX0 && x <= casterX1 && y >= casterY0 && y <= casterY1 ? casterTop : 0,
    );
    const scene = createScene({
      width,
      height,
      surfaces: [shadowSurface({
        id: `${name}-bound`,
        position: { x: 0, y: 0 },
        size: { x: width, y: height },
        elevation: casterTop,
        thickness: 0,
      })],
      light: { direction, intensity: 1 },
    });
    return {
      name,
      shadowPrefixSynth: true,
      width,
      height,
      heightField,
      casterField,
      scene,
      shadowOptions,
      shadowThresholdExact: true,
    };
  }

  const SHADOW_FIXTURES = [
    { ...twoLevelScene(LIGHT_FROM_RIGHT), name: "shadow-two-level-light-right", dpr: 1 },
    { ...twoLevelScene(LIGHT_FROM_LEFT), name: "shadow-two-level-light-left", dpr: 1 },
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT),
      name: "shadow-occluder-removed",
      dpr: 1,
      scene: createScene({
        width: 16,
        height: 16,
        surfaces: [shadowSurface({
          id: "slab",
          position: { x: 8, y: 2 },
          size: { x: 6, y: 2 },
          elevation: 6,
          castsShadow: false,
        })],
        light: { direction: LIGHT_FROM_RIGHT, intensity: 1 },
      }),
    },
    { ...nonCastingTopScene(), name: "shadow-non-casting-top", dpr: 1 },
    { ...panelButtonScene(true), name: "shadow-panel-receives", dpr: 1 },
    { ...panelButtonScene(false), name: "shadow-receives-false", dpr: 1 },
    { ...bilinearBoundaryScene(), name: "shadow-bilinear-boundary", dpr: 1 },
    { ...thinCasterAabbEdgeScene(), name: "shadow-thin-caster-aabb-edge", dpr: 1 },
    { ...bilinearSupportBoundaryScene(), name: "shadow-bilinear-support-boundary", dpr: 1 },
    { ...sceneEdgeLastValidStepScene(), name: "shadow-scene-edge-last-valid-step", dpr: 1 },
    { ...negativeThresholdScene(), name: "shadow-negative-threshold-cull-guard", dpr: 1 },
    {
      ...equalityThresholdScene(),
      name: "shadow-equality-at-threshold",
      dpr: 1,
      shadowThresholdExact: true,
    },
    { ...strictThresholdScene(), name: "shadow-strict-above-threshold", dpr: 1 },
    { ...tieOverlapScene(), name: "shadow-tie-overlap-ordering", dpr: 1 },
    { ...maskCasterScene(), name: "shadow-mask-caster", dpr: 1 },
    {
      // #41 soft shadow cast by a MASK/GLYPH caster: exact fractional GPU
      // parity through the mask SDF path
      ...softShadowMaskCaster(Math.fround(0.25), 8),
      name: "shadow-soft-mask-caster",
      dpr: 1,
    },
    {
      // #48 dense/full-frame hard path: every AABB edge and near-edge
      // receiver is checked against the historical CPU oracle on the real
      // adapter.
      ...denseFullFrameScene(0, 1),
      name: "shadow-dense-full-frame-hard",
      dpr: 1,
    },
    {
      // #48 dense/full-frame soft path: the same geometry through the real
      // cone-sampling path (four dyadic directions).
      ...denseFullFrameScene(Math.fround(0.2), 4),
      name: "shadow-dense-full-frame-soft",
      dpr: 1,
    },
    { ...clippedCasterScene(), name: "shadow-clipped-offscreen-caster", dpr: 1 },
    { ...twoLevelScene(LIGHT_VERTICAL), name: "shadow-vertical-light", dpr: 1 },
    { ...twoLevelScene(LIGHT_NEAR_VERTICAL), name: "shadow-near-vertical-light", dpr: 1 },
    // +/-y lights: the shadow falls on the -y/+y side and rays from the
    // bottom/top edge receivers leave the field through the bottom/top edge
    { ...twoLevelScene({ x: 0, y: 1, z: 1 }), name: "shadow-y-light-bottom-exit", dpr: 1 },
    { ...twoLevelScene({ x: 0, y: -1, z: 1 }), name: "shadow-y-light-top-exit", dpr: 1 },
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT, { maxDistance: 3 }),
      name: "shadow-short-max-distance",
      dpr: 1,
    },
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT, { stepSize: 0.25, bias: 0.25, maxDistance: 6 }),
      name: "shadow-custom-options-a",
      dpr: 1,
    },
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT, { stepSize: 1, bias: 0, maxDistance: 20 }),
      name: "shadow-custom-options-b",
      dpr: 1,
    },
    // #41 area-light soft shadows: the GPU visibility field must match the
    // CPU oracle EXACTLY (dyadic fractions of identical f32 cone rays).
    {
      ...softShadowScene(Math.fround(0.15), 8, 6),
      name: "shadow-soft-radius-0.15-samples-8",
      dpr: 1,
    },
    {
      ...softShadowScene(Math.fround(0.3), 16, 6),
      name: "shadow-soft-radius-0.3-samples-16",
      dpr: 1,
    },
    {
      ...softShadowScene(Math.fround(0.05), 4, 6),
      name: "shadow-soft-radius-0.05-samples-4",
      dpr: 1,
    },
    {
      // samples 1 forces the hard path even with a positive radius
      ...softShadowScene(Math.fround(0.3), 1, 6),
      name: "shadow-soft-samples-1-hard-compatible",
      dpr: 1,
    },
    {
      // taller caster = larger separation = wider penumbra ring
      ...softShadowScene(Math.fround(0.25), 8, 12),
      name: "shadow-soft-tall-caster-separation",
      dpr: 1,
    },
    // #43 edge-aware reconstruction of the raw soft field: 4-sample inputs
    // are noisy (layered hard shadows); the reconstructed field must match
    // the TypeScript reconstructVisibility oracle EXACTLY on the real GPU.
    {
      ...softShadowReconstructionScene(Math.fround(0.25), 4, 6, 2),
      name: "shadow-reconstruction-radius-0.25-samples-4-r2",
      dpr: 1,
    },
    {
      ...softShadowReconstructionScene(Math.fround(0.15), 8, 6, 2),
      name: "shadow-reconstruction-radius-0.15-samples-8-r2",
      dpr: 1,
    },
    {
      // larger caster/receiver separation: the reconstruction must follow
      // the physical penumbra widening (never a fixed blur)
      ...softShadowReconstructionScene(Math.fround(0.25), 8, 12, 3),
      name: "shadow-reconstruction-tall-separation-r3",
      dpr: 1,
    },
    {
      ...softShadowMaskCasterReconstruction(Math.fround(0.25), 8, 2),
      name: "shadow-reconstruction-mask-caster-r2",
      dpr: 1,
    },
    // #43 DPR coverage: the same CSS scene at 1.5 / 2 render DPR must
    // produce the same CSS-space reconstruction footprint (radius in scene
    // units, texel conversion round(radius * dpr) exactly once).
    // NOTE: separation 10 (not the 6 used by the DPR-1 soft fixtures): at
    // separation 6 the dpr-2 grid puts a penumbra edge exactly on a texel
    // center, so the CPU oracle's razor-edge stability pre-check
    // (stableShadowOracle) correctly refuses to certify exact parity there.
    // Separation 10 keeps both DPRs clear of every razor edge (verified via
    // the oracle itself) while still exercising the DPR-invariant footprint.
    {
      ...softShadowReconstructionScene(Math.fround(0.2), 8, 10, 2),
      name: "shadow-reconstruction-dpr1.5",
      dpr: 1.5,
    },
    {
      ...softShadowReconstructionScene(Math.fround(0.2), 8, 10, 2),
      name: "shadow-reconstruction-dpr2",
      dpr: 2,
    },
    // #43 non-dyadic tap count: radius 1 gives 9-tap neighborhoods whose
    // gated averages produce non-dyadic quotients (1/3, 2/3, ...) —the
    // reconstructed-vs-oracle comparison must use the documented tolerance,
    // never a bit-exact promise.
    {
      ...softShadowReconstructionScene(Math.fround(0.25), 4, 6, 1),
      name: "shadow-reconstruction-nondyadic-9-tap-r1",
      dpr: 1,
    },
    // Half-resolution soft raster (the default `resolution: "half"`): the raw
    // decimated raster must match computeDecimatedVisibility EXACTLY and the
    // mode 2 upsample must match upsampleVisibility within the
    // reconstruction tolerance (DPR 1 / 1.5 / 2, odd extents, a mask
    // caster, parts narrower than the 2-texel tap spacing, and
    // reconstruction disabled — the upsample still runs at radius 1).
    { ...halfResolutionSoftScene(), name: "shadow-half-dpr1", dpr: 1 },
    { ...halfResolutionSoftScene(), name: "shadow-half-dpr1.5", dpr: 1.5 },
    { ...halfResolutionSoftScene({ reconstruction: { enabled: true, radius: 2 } }), name: "shadow-half-dpr2", dpr: 2 },
    { ...halfResolutionSoftScene({ width: 15, height: 13 }), name: "shadow-half-odd-extent", dpr: 1 },
    { ...halfResolutionSoftScene({ samples: 8, mask: true }), name: "shadow-half-mask-caster", dpr: 1 },
    {
      ...halfResolutionSoftScene({
        width: 24,
        extraSurfaces: [
          // a 1-texel strip at an odd column (no representative of its own)
          // and a 2-texel strip with a height step inside it
          shadowSurface({ id: "thin-1", position: { x: 17, y: 4 }, size: { x: 1, y: 10 }, elevation: 1, castsShadow: false }),
          shadowSurface({ id: "thin-2a", position: { x: 19, y: 4 }, size: { x: 1, y: 10 }, elevation: 3, castsShadow: false }),
          shadowSurface({ id: "thin-2b", position: { x: 20, y: 4 }, size: { x: 1, y: 10 }, elevation: 1, castsShadow: false }),
        ],
      }),
      name: "shadow-half-thin-parts",
      dpr: 1,
    },
    {
      ...halfResolutionSoftScene({ reconstruction: { enabled: false } }),
      name: "shadow-half-reconstruction-disabled",
      dpr: 1,
    },
    {
      ...halfResolutionSoftScene({ reconstruction: { enabled: true, radius: 4 } }),
      name: "shadow-half-radius-4",
      dpr: 1,
    },
    // #53 HARD-mode ring-rule edge refinement: the reconstruction pass runs
    // the kernel mode 1 (the ring-rule binomial refinement of the BINARY
    // {0,1} raw field) and must match the refineHardEdgeVisibility oracle
    // BIT-EXACTLY (the zero-tolerance `visibility-reconstructed-hard`
    // policy) while the raw {0,1} contract above stays unchanged. The slab
    // scene provides diagonal-adjacent edges; the thin caster and the mask
    // glyph pin narrow-feature preservation; the DPR-2 variant pins the
    // texel-space behavior.
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT),
      name: "shadow-reconstruction-hard-slab-r2",
      dpr: 1,
      reconstructionOptions: { enabled: true, radius: 2 },
      reconstructionMode: 1,
    },
    {
      ...maskCasterScene(),
      name: "shadow-reconstruction-hard-mask-caster",
      dpr: 1,
      reconstructionOptions: { enabled: true, radius: 2 },
      reconstructionMode: 1,
    },
    {
      ...thinCasterAabbEdgeScene(),
      name: "shadow-reconstruction-hard-thin-caster",
      dpr: 1,
      reconstructionOptions: { enabled: true, radius: 2 },
      reconstructionMode: 1,
    },
    {
      ...taperedTipMaskCasterScene(),
      name: "shadow-reconstruction-hard-thin-tip",
      dpr: 1,
      reconstructionOptions: { enabled: true, radius: 2 },
      reconstructionMode: 1,
    },
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT),
      name: "shadow-reconstruction-hard-dpr2",
      dpr: 2,
      reconstructionOptions: { enabled: true, radius: 2 },
      reconstructionMode: 1,
    },
    // non-dyadic step: pins the explicit f32-multiple march series
    // (t = f32(k * stepSize)) end-to-end on the real GPU
    {
      ...twoLevelScene(LIGHT_FROM_RIGHT, { stepSize: 0.1, bias: 0.25, maxDistance: 10 }),
      name: "shadow-non-binary-step-0.1",
      dpr: 1,
    },
    {
      ...f32ThresholdScene(),
      name: "shadow-f32-vs-f64-equality",
      dpr: 1,
      shadowThresholdExact: true,
    },
    { ...fracShadowScene(), name: "shadow-frac-dpr1", dpr: 1 },
    { ...fracShadowScene(), name: "shadow-frac-dpr1.5", dpr: 1.5 },
    { ...fracShadowScene(), name: "shadow-frac-dpr2", dpr: 2 },
    selfShadowSynthFixture(),
    shadowPrefixSynthFixture(
      "shadow-prefix-dz-positive-before-boundary",
      { x: 3, y: 0, z: 4 },
      { stepSize: 0.5, bias: 0, maxDistance: 12 },
      { maxHeight: 1.59 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-dz-positive-after-boundary",
      { x: 3, y: 0, z: 4 },
      { stepSize: 0.5, bias: 0, maxDistance: 12 },
      { maxHeight: 1.61 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-dz-zero",
      { x: 1, y: 0, z: 0 },
      { stepSize: 0.5, bias: 0, maxDistance: 32 },
      { maxHeight: 4 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-dz-negative",
      { x: 3, y: 0, z: -4 },
      { stepSize: 0.5, bias: 0, maxDistance: 12 },
      { maxHeight: 4 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-receiver-above-height",
      { x: 1, y: 0, z: 0 },
      { stepSize: 0.5, bias: 0, maxDistance: 32 },
      { maxHeight: 4, receiverHeight: 5 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-small-positive-dz",
      { x: 1, y: 0, z: 1e-7 },
      { stepSize: 0.3, bias: 0, maxDistance: 32 },
      { maxHeight: 4 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-large-valid-stepcount",
      { x: 1, y: 0, z: 0 },
      { stepSize: 0.5, bias: 0, maxDistance: 4096 },
      { maxHeight: 0, casterX0: 100, casterX1: 101, casterY0: 0, casterY1: 0 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-nondyadic-0.1",
      { x: 3, y: 0, z: 4 },
      { stepSize: 0.1, bias: 0.25, maxDistance: 12 },
      { maxHeight: 4 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-nondyadic-0.3",
      { x: 4, y: 0, z: 3 },
      { stepSize: 0.3, bias: 0.25, maxDistance: 12 },
      { maxHeight: 4 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-height-equality",
      { x: 3, y: 0, z: 4 },
      { stepSize: 0.5, bias: 0, maxDistance: 12 },
      { maxHeight: 1.6 },
    ),
    shadowPrefixSynthFixture(
      "shadow-prefix-xy-height-same-step",
      { x: 4, y: 0, z: 3 },
      { stepSize: 1, bias: 0, maxDistance: 24 },
      { maxHeight: 2.4, casterX0: 5, casterX1: 8 },
    ),
  ];

  // -------------------------------------------------------------------------
  // #28 lighting fixtures. Every fixture runs the FULL integrated chain
  // (SceneUploader -> HeightPass -> NormalPass -> ShadowPass -> LightingPass)
  // and compares diffuse/specular/RGBA8 against the actual TypeScript
  // `shadePreparedFields` oracle fed with the CPU reference fields, the
  // f32-packed scene values and the GPU's effective ambient. Scenes use
  // integer positions/sizes and f32-exact elevations; the lighting button is
  // a FLAT-profile caster so the shadow decisions keep wide stability margins
  // (the +/-5e-4 pre-check still guards every fixture).
  // -------------------------------------------------------------------------

  /**
   * A 32x32 panel with a flat casting button. `material` is the button's
   * built-in preset ref; the panel uses a custom override material (proving
   * the uploaded MaterialRecord table is consumed). `extra` may override
   * light/environment/exposure/materials for the #22/#28 variants.
   */
  function lightingPanel(material, light = LIGHT_FROM_RIGHT, extra = {}) {
    return createScene({
      width: 32,
      height: 32,
      surfaces: [
        {
          id: "panel",
          position: { x: 0, y: 0 },
          size: { x: 32, y: 32 },
          elevation: 0,
          thickness: 0,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material: "panel",
          castsShadow: false,
          receivesShadow: true,
        },
        {
          id: "btn",
          position: { x: 6, y: 6 },
          size: { x: 14, y: 14 },
          elevation: 3,
          thickness: 2,
          shape: { kind: "roundedRect", radius: 0 },
          profile: { kind: "flat" },
          material,
          castsShadow: true,
          receivesShadow: true,
        },
      ],
      materials: {
        panel: { baseColor: { r: 0.6, g: 0.6, b: 0.6 }, roughness: 0.5, metallic: 0 },
      },
      light: { direction: light, intensity: 1 },
      ...extra,
    });
  }

  const withEnv = (scene, intensity, diffuseShare, specularShare) => ({
    ...scene,
    environment: { intensity, diffuseIntensity: diffuseShare, specularIntensity: specularShare },
  });

  const withExposure = (scene, exposure) => ({ ...scene, exposure });

  const withLight = (scene, direction) => ({
    ...scene,
    // #45: a replaced light must carry the full sanitized DirectionalLight
    // contract — the white color default, exactly as createScene emits it.
    light: { direction, intensity: 1, color: { r: 1, g: 1, b: 1 } },
  });

  // #45: replace only the directional-light COLOR of an already-created
  // scene (linear RGB; the other light fields stay as createScene emitted
  // them).
  const withLightColor = (scene, color) => ({
    ...scene,
    light: { ...scene.light, color },
  });

  // #45 review: the EXTREME-HDR direct-light overflow fixture. A flat
  // full-coverage panel + button (both this material) under a VERTICAL light
  // gives NdotL = NdotV = NdotH = 1 and visibility 1 everywhere, so every
  // texel is ONE deterministic channel evaluation:
  //
  //   brdfSpecular ~= D*V*F ~= 0.00796 (metallic 1, roughness 1, F0 = 0.1)
  //   directR = brdfSum * NdotL * vis * 2 * F32_MAX  ~= 5.4e36  (< F32_MAX)
  //
  // lightColor.r = F32_MAX with intensity 2 EXCEEDS F32_MAX before the BRDF
  // scales it back: with the canonical factor order (BRDF sum -> NdotL ->
  // visibility -> intensity -> lightColor) the intermediate stays
  // representable on BOTH backends, and exposure 1e-37 brings the final red
  // back to a visible mid-range byte. The OLD early-saturation order
  // (lightColor -> intensity, then the BRDF) clamps at F32_MAX and produces
  // a DIFFERENT visible byte — this fixture detects that CPU/GPU divergence.
  // ambient 0, environment 0.
  const HDR_EXTREME_MATERIAL = {
    baseColor: { r: 0.1, g: 0.1, b: 0.1 },
    roughness: 1,
    metallic: 1,
    ior: 1.5,
  };

  function hdrExtremeScene() {
    return lightingPanel("metal", LIGHT_VERTICAL, {
      materials: {
        panel: HDR_EXTREME_MATERIAL,
        metal: HDR_EXTREME_MATERIAL,
      },
      environment: { intensity: 0, diffuseIntensity: 1, specularIntensity: 1 },
      exposure: 1e-37,
      light: { direction: LIGHT_VERTICAL, intensity: 2, color: { r: F32_MAX, g: 2, b: 0 } },
    });
  }

  const LIGHTING_FIXTURES = [
    // built-in material coverage (silicone / matte / metal presets)
    { name: "lighting-silicone", scene: lightingPanel("silicone"), dpr: 1 },
    { name: "lighting-matte", scene: lightingPanel("matte"), dpr: 1 },
    { name: "lighting-metal", scene: lightingPanel("metal"), dpr: 1 },
    // base plane only: every texel is NO_OWNER -> BASE_MATERIAL, and the
    // scene carries a ZERO-length logical material table (the one-record ABI
    // floor binding is never read by the shader)
    { name: "lighting-base-plane", scene: emptyScene(), dpr: 1 },
    // material overrides: custom baseColor/roughness/metallic/ior in the
    // scene materials table, consumed through the uploaded MaterialRecords
    {
      name: "lighting-material-overrides",
      scene: lightingPanel("silicone", LIGHT_FROM_RIGHT, {
        materials: {
          panel: { baseColor: { r: 0.15, g: 0.55, b: 0.9 }, roughness: 0.1, metallic: 0.5, ior: 1.33 },
          silicone: { baseColor: { r: 0.95, g: 0.3, b: 0.25 }, roughness: 0.7, metallic: 0.2 },
        },
      }),
      dpr: 1,
    },
    // environment OFF / ON with share endpoints and mixed shares
    { name: "lighting-env-off", scene: withEnv(lightingPanel("silicone"), 0, 1, 1), dpr: 1 },
    { name: "lighting-env-shares", scene: withEnv(lightingPanel("metal"), 1, 0.25, 0.75), dpr: 1 },
    { name: "lighting-env-no-shares", scene: withEnv(lightingPanel("silicone"), 1, 0, 0), dpr: 1 },
    // exposure 0 / low / default / high
    { name: "lighting-exposure-0", scene: withExposure(lightingPanel("silicone"), 0), dpr: 1 },
    { name: "lighting-exposure-low", scene: withExposure(lightingPanel("silicone"), 0.5), dpr: 1 },
    { name: "lighting-exposure-default", scene: withExposure(lightingPanel("silicone"), 1), dpr: 1 },
    { name: "lighting-exposure-high", scene: withExposure(lightingPanel("silicone"), 4), dpr: 1 },
    // visibility 0/1: the two-level slab casts a hard shadow on the base
    // plane (visibility 0 texels keep ambient + environment); the vertical
    // light produces no shadow at all (visibility 1 everywhere)
    { name: "lighting-visibility-shadowed", scene: twoLevelScene(LIGHT_FROM_RIGHT).scene, dpr: 1 },
    { name: "lighting-visibility-lit", scene: twoLevelScene(LIGHT_VERTICAL).scene, dpr: 1 },
    // light movement over the same scene
    { name: "lighting-light-right", scene: lightingPanel("silicone", LIGHT_FROM_RIGHT), dpr: 1 },
    { name: "lighting-light-left", scene: lightingPanel("silicone", LIGHT_FROM_LEFT), dpr: 1 },
    { name: "lighting-light-vertical", scene: lightingPanel("silicone", LIGHT_VERTICAL), dpr: 1 },
    // degenerate half vector (L = -V): zero direct BRDF, no NaN, ambient +
    // environment only (no casters so the shadow field is exactly 1)
    {
      name: "lighting-degenerate-half-vector",
      scene: (() => {
        const base = lightingPanel("metal", { x: 0, y: 0, z: -1 });
        return { ...base, surfaces: base.surfaces.map((s) => ({ ...s, castsShadow: false })) };
      })(),
      dpr: 1,
    },
    // fractional render extents at DPR 1 / 1.5 / 2
    { name: "lighting-frac-dpr1", scene: lightingPanel("silicone"), dpr: 1, normalOptions: DPR_NORMAL_OPTIONS[1] },
    { name: "lighting-frac-dpr1.5", scene: lightingPanel("silicone"), dpr: 1.5, normalOptions: DPR_NORMAL_OPTIONS[1.5] },
    { name: "lighting-frac-dpr2", scene: lightingPanel("silicone"), dpr: 2, normalOptions: DPR_NORMAL_OPTIONS[2] },
    // finite f32 stress: intensity/environment/exposure at the largest finite
    // f32 —saturated non-negative accumulation must stay finite and saturate
    // to white on both the f64 oracle and the f32 shader
    {
      name: "lighting-f32-stress",
      scene: withEnv(
        withExposure(withLight(lightingPanel("metal"), LIGHT_FROM_RIGHT), F32_MAX),
        F32_MAX,
        1,
        1,
      ),
      dpr: 1,
    },
    // ambient variants: off, half, and a value above 1 (clamped to 1)
    { name: "lighting-ambient-0", scene: lightingPanel("silicone"), dpr: 1, lightingOptions: { ambient: 0 } },
    { name: "lighting-ambient-half", scene: lightingPanel("silicone"), dpr: 1, lightingOptions: { ambient: 0.5 } },
    { name: "lighting-ambient-saturated", scene: lightingPanel("silicone"), dpr: 1, lightingOptions: { ambient: 2 } },
    // #45 directional-light color: linear-RGB tints of the DIRECT
    // contribution — white (historical), red, green, blue, warm, and an HDR
    // multiplier above 1. The shadows/reconstruction are color-invariant;
    // only the final lighting color differs.
    { name: "lighting-color-white", scene: lightingPanel("silicone"), dpr: 1 },
    { name: "lighting-color-red", scene: withLightColor(lightingPanel("silicone"), { r: 1, g: 0, b: 0 }), dpr: 1 },
    { name: "lighting-color-green", scene: withLightColor(lightingPanel("matte"), { r: 0, g: 1, b: 0 }), dpr: 1 },
    { name: "lighting-color-blue", scene: withLightColor(lightingPanel("metal"), { r: 0, g: 0, b: 1 }), dpr: 1 },
    { name: "lighting-color-warm", scene: withLightColor(lightingPanel("silicone"), { r: 1, g: 0.55, b: 0.25 }), dpr: 1 },
    { name: "lighting-color-hdr", scene: withLightColor(lightingPanel("metal"), { r: 2, g: 1, b: 0.5 }), dpr: 1 },
    // #45 review: extreme HDR light color (F32_MAX * intensity 2 > F32_MAX)
    // scaled back by a small BRDF and a tiny exposure — pins the canonical
    // CPU/GPU factor order and saturation policy on the real adapter.
    { name: "lighting-color-hdr-extreme", scene: hdrExtremeScene(), dpr: 1, lightingOptions: { ambient: 0 } },
  ];

  const FIXTURES = [
    { name: "rounded-flat-dpr1", scene: flatScene(), dpr: 1 },
    { name: "rounded-bevel-dpr1", scene: bevelScene(), dpr: 1 },
    { name: "background-only-dpr1", scene: emptyScene(), dpr: 1 },
    { name: "zero-height-ownership-dpr1", scene: zeroHeightScene(), dpr: 1 },
    { name: "overlap-exact-ties-dpr1", scene: tieScene(), dpr: 1 },
    { name: "clipping-offscreen-dpr1", scene: clipScene(), dpr: 1 },
    {
      name: "dpr1-fractional-floor",
      scene: fracScene(),
      dpr: 1,
      normalOptions: DPR_NORMAL_OPTIONS[1],
    },
    {
      name: "dpr1.5-fractional-floor",
      scene: fracScene(),
      dpr: 1.5,
      normalOptions: DPR_NORMAL_OPTIONS[1.5],
    },
    {
      name: "dpr2-fractional-floor",
      scene: fracScene(),
      dpr: 2,
      normalOptions: DPR_NORMAL_OPTIONS[2],
    },
    {
      name: "mask-f32-empty",
      scene: maskScene({ width: 4, height: 4, alpha: new Float32Array(16) }, "m-f32-empty"),
      dpr: 1,
    },
    {
      name: "mask-f32-full",
      scene: maskScene({ width: 4, height: 4, alpha: new Float32Array(16).fill(1) }, "m-f32-full"),
      dpr: 1,
    },
    {
      name: "mask-f32-edge",
      scene: maskScene(
        {
          width: 4,
          height: 4,
          alpha: new Float32Array([
            0.75, 0.5, 0.75, 0.75,
            0.75, 0, 0, 0,
            0.75, 0, 0, 0,
            0.75, 0, 0, 0,
          ]),
        },
        "m-f32-edge",
      ),
      dpr: 1,
    },
    {
      name: "mask-u8-empty",
      scene: maskScene({ width: 4, height: 4, alpha: new Uint8Array(16) }, "m-u8-empty"),
      dpr: 1,
    },
    {
      name: "mask-u8-full",
      scene: maskScene({ width: 4, height: 4, alpha: new Uint8Array(16).fill(255) }, "m-u8-full"),
      dpr: 1,
    },
    {
      name: "mask-u8-edge",
      scene: maskScene(
        {
          width: 4,
          height: 4,
          alpha: new Uint8Array([
            255, 128, 255, 255,
            255, 0, 0, 0,
            255, 0, 0, 0,
            255, 0, 0, 0,
          ]),
        },
        "m-u8-edge",
      ),
      dpr: 1,
    },
    { name: "multi-mask-f32-u8", scene: multiMaskScene(), dpr: 1 },
    // #26 synthetic GPU-resident height inputs (f32-exact, no #25 scene):
    // flat +Z, x ramp/sign + replicate-clamp outer borders, diagonal slope,
    // plateau edges in both directions, and a wrap-guard ramp whose border
    // texels would diverge if the shader wrapped instead of clamping.
    {
      name: "synth-flat-constant",
      synthetic: true,
      width: 16,
      height: 12,
      field: synthHeight(16, 12, () => 0),
    },
    {
      name: "synth-x-ramp-sign",
      synthetic: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
    },
    {
      name: "synth-diagonal-slope",
      synthetic: true,
      width: 8,
      height: 8,
      field: synthHeight(8, 8, (x, y) => 0.25 * (x + y)),
    },
    {
      name: "synth-plateau-edges",
      synthetic: true,
      width: 12,
      height: 12,
      field: synthHeight(12, 12, (x, y) => (x >= 2 && x <= 9 && y >= 2 && y <= 9 ? 3 : 0)),
    },
    {
      name: "synth-wrap-guard",
      synthetic: true,
      width: 7,
      height: 4,
      field: synthHeight(7, 4, (x) => 0.25 * x),
    },
    // #26 two custom option sets on one unchanged height field: the normal
    // output must change while the source height bytes stay EXACTLY the same
    // in the test-only readback.
    {
      name: "synth-options-change",
      optionChange: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
      optionSets: [
        { scaleX: 2, scaleY: 0.25, normalScale: 0.5 },
        { scaleX: -1, scaleY: -1, normalScale: 3 },
      ],
    },
    // #26 extreme-normal fixtures: the f32 height differences here are the
    // largest FINITE f32 values (F32_MAX, exact), so `dx * scaleX` with a
    // largest-finite-f32 scale overflows to infinity in naive f32 —the
    // exponent-aligned normalization must still match the f64 oracle.
    {
      name: "synth-extreme-f32-diff-scale",
      synthetic: true,
      width: 3,
      height: 1,
      field: synthHeight(3, 1, (x) => (x === 2 ? 0 : F32_MAX)),
      normalOptions: { scaleX: F32_MAX, scaleY: F32_MAX, normalScale: 1 },
    },
    {
      name: "synth-extreme-diagonal-signs",
      synthetic: true,
      width: 4,
      height: 4,
      field: synthHeight(4, 4, (x, y) => (x >= 2 && y >= 2 ? F32_MAX / 2 : 0)),
      normalOptions: { scaleX: F32_MAX, scaleY: -F32_MAX, normalScale: 1 },
    },
    {
      name: "synth-extreme-x-scale-small-heights",
      synthetic: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
      normalOptions: { scaleX: F32_MAX, scaleY: F32_MAX, normalScale: 1 },
    },
    {
      name: "synth-extreme-normal-scale-small-heights",
      synthetic: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
      normalOptions: { scaleX: 0.5, scaleY: 0.5, normalScale: F32_MAX },
    },
    // #26 subnormal normalScale: below the minimum positive subnormal the
    // host sanitizer's fround-based fallback forces 1 (5e-324 -> f32 0), while
    // the minimum positive subnormal itself is kept and must survive the
    // exponent-aligned normalization on the GPU without a subnormal
    // reciprocal.
    {
      name: "synth-normal-scale-below-min-subnormal",
      synthetic: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
      normalOptions: { scaleX: 2, scaleY: 0.5, normalScale: 5e-324 },
    },
    {
      name: "synth-normal-scale-min-subnormal",
      synthetic: true,
      width: 9,
      height: 5,
      field: synthHeight(9, 5, (x) => 0.25 * x),
      normalOptions: { scaleX: 0.5, scaleY: 0.5, normalScale: MIN_POSITIVE_SUBNORMAL },
    },
    {
      name: "synth-normal-scale-min-subnormal-flat",
      synthetic: true,
      width: 8,
      height: 6,
      field: synthHeight(8, 6, () => 0),
      normalOptions: { normalScale: MIN_POSITIVE_SUBNORMAL },
    },
    // #27 shadow fixtures (the real-GPU shadow stage: HeightPass ->
    // NormalPass -> ShadowPass, exact 0/1 visibility parity, tight
    // caster-height parity, and the +/-5e-4 stability pre-check on every
    // fixture).
    ...SHADOW_FIXTURES,
    // #28 lighting fixtures (the real-GPU lighting stage: the full integrated
    // chain plus LightingPass, diffuse/specular tolerance parity and the
    // RGBA8 color policy —all compared against shadePreparedFields).
    ...LIGHTING_FIXTURES,
  ];

  // -------------------------------------------------------------------------
  // #29 presentation fixtures: the full public GpuScenePipeline into a real
  // GPUCanvasContext, compared against the CPU reference composition.
  // -------------------------------------------------------------------------

  const PRESENTATION_FIXTURES = [
    // opaque silicone/matte/metal surfaces and lit base-plane transparency
    { name: "present-silicone-opaque", scene: lightingPanel("silicone"), dpr: 1 },
    { name: "present-matte-opaque", scene: lightingPanel("matte"), dpr: 1 },
    { name: "present-metal-opaque", scene: lightingPanel("metal"), dpr: 1 },
    // vertical light: no shadow anywhere, the base plane is transparent
    { name: "present-lit-background", scene: twoLevelScene(LIGHT_VERTICAL).scene, dpr: 1 },
    // shadowed and lit background, custom shadow tint/alpha, alpha 0 and 1
    { name: "present-shadow-default", scene: twoLevelScene(LIGHT_FROM_RIGHT).scene, dpr: 1 },
    {
      // pins the CUSTOM tint/alpha composition semantics end-to-end on the
      // historical RAW hard field: the #53 hard refinement (default-enabled)
      // would change the hard-edge canvas bytes (fractional k/16 visibility
      // inputs round near tone-map boundaries in more than one channel on a
      // few texels, which the exact-ish at-most-one-channel-by-one canvas
      // policy rejects); this fixture tests the composite-option contract,
      // not the refinement, so it explicitly disables reconstruction —the
      // #53 refined hard canvas is covered by present-reconstructed-hard
      // below (same #43 precedent as present-soft-shadow-custom-tint-alpha).
      name: "present-shadow-custom-tint-alpha",
      scene: twoLevelScene(LIGHT_FROM_RIGHT).scene,
      dpr: 1,
      shadowOptions: { reconstruction: { enabled: false } },
      compositeOptions: { shadowColor: [200, 40, 220], shadowAlpha: 0.6 },
    },
    {
      name: "present-shadow-alpha-0",
      scene: twoLevelScene(LIGHT_FROM_RIGHT).scene,
      dpr: 1,
      compositeOptions: { shadowAlpha: 0 },
    },
    {
      name: "present-shadow-alpha-1",
      scene: twoLevelScene(LIGHT_FROM_RIGHT).scene,
      dpr: 1,
      compositeOptions: { shadowAlpha: 1 },
    },
    // #41 soft shadow reaching the CANVAS: intermediate visibilities scale
    // the premultiplied tint through the continuous occlusion strength.
    // shadowAlpha 0.5 -> full-strength alpha byte round(0.5 * 255) = 128;
    // with samples=4 every dyadic strength keeps the products integral
    // (128 * 0.25 = 32, 128 * 0.5 = 64, 128 * 0.75 = 96), so NO texel ever
    // lands on a halfway quantization boundary —the fixture stays portable
    // across WebGPU backends instead of depending on a rounding tie-break.
    // resolution "full" deliberately DIFFERS from the renderer default
    // ("half", which would upsample into non-dyadic values): if the
    // fixture's shadowOptions stopped being forwarded to pipeline.render,
    // the canvas would silently fall back to the half-resolution upsample
    // and this fixture would fail. (samples=4 is now also the default.)
    // #43: the pipeline reconstructs the soft field by DEFAULT, which would
    // break this fixture's integral-product portability argument (recon
    // quotients are non-dyadic); this fixture tests the RAW dyadic field
    // end-to-end, so it explicitly disables reconstruction (the #43
    // reconstructed-canvas path is covered by
    // present-reconstructed-soft-shadow below).
    {
      name: "present-soft-shadow-custom-tint-alpha",
      ...softShadowScene(Math.fround(0.25), 4, 6),
      shadowOptions: { samples: 4, resolution: "full", reconstruction: { enabled: false } },
      dpr: 1,
      compositeOptions: { shadowColor: [200, 40, 220], shadowAlpha: 0.5 },
    },
    // #43/#53 reconstructed soft shadow reaching the CANVAS: the presentation
    // pipeline consumes the RECONSTRUCTED visibility (default-enabled on the
    // soft path), so the canvas bytes must equal the reconstructVisibility
    // oracle composed with the same tint/alpha. The explicit radius pins the
    // option forwarding end-to-end.
    //
    // PORTABLE geometry/params: the reconstructed (non-dyadic) strength
    // products must sit FAR from any 8-bit rounding boundary, because the
    // canvas policy is exact-alpha and unorm8 encode behavior can vary by a
    // small margin across legal backends (the parity harness verifies this
    // fixture's minimum quantization margin via
    // reconstructedCanvasQuantizationReport). This configuration (low slab,
    // samples 8, radius 4, shadowAlpha ~0.29, tint [160,70,180]) measures a
    // min margin of ~0.107 byte units —comfortably above the ~0.057
    // backend flip envelope observed in the parity sweep (#53 re-sweep: the
    // value-bilateral kernel changed the reconstructed values).
    {
      name: "present-reconstructed-soft-shadow",
      ...portableReconstructedScene(),
      dpr: 1,
      compositeOptions: { shadowColor: [160, 70, 180], shadowAlpha: Math.fround(74 / 255) },
    },
    // #45 colored light through the FULL soft + reconstruction chain: the
    // final canvas carries the warm tint of the direct contribution while
    // the reconstructed soft shadow reaches the canvas unchanged (the
    // reconstructed-shadow canvas quantization guard applies as usual).
    {
      name: "present-reconstructed-soft-shadow-colored-light",
      ...portableReconstructedScene({ color: { r: 1, g: 0.55, b: 0.25 } }),
      dpr: 1,
      compositeOptions: { shadowColor: [160, 70, 180], shadowAlpha: Math.fround(74 / 255) },
    },
    // #53 refined HARD shadow reaching the CANVAS: the presentation pipeline
    // consumes the ring-rule binomial refinement of the binary {0,1} field
    // (default-enabled on the hard path), so the canvas bytes must equal the
    // refineHardEdgeVisibility oracle composed with the same composite
    // options. The refined values are exact dyadic k/16 rationals with ZERO
    // cross-backend tolerance, so the quantization-margin guard runs with
    // value tolerance 0 (portable by construction; see
    // reconstructedCanvasQuantizationReport). The explicit enabled:true pins
    // the option forwarding end-to-end (the default-composite variant of
    // present-shadow-default would also exercise this path, but an explicit
    // fixture names the behavior).
    {
      name: "present-reconstructed-hard",
      scene: twoLevelScene(LIGHT_FROM_RIGHT).scene,
      dpr: 1,
      shadowOptions: { reconstruction: { enabled: true } },
    },
    // #45 review: the EXTREME-HDR scene reaching the final CANVAS — the same
    // canonical factor order / f32 saturation contract is compared end-to-end
    // (lighting color via the compute fixture, final canvas here).
    {
      name: "present-color-hdr-extreme",
      scene: hdrExtremeScene(),
      dpr: 1,
      lightingOptions: { ambient: 0 },
    },
    // overlap/ownership, clipped/offscreen surfaces and empty scene behavior
    { name: "present-overlap-ownership", scene: tieOverlapScene().scene, dpr: 1 },
    { name: "present-clipped-offscreen", scene: clipScene(), dpr: 1 },
    { name: "present-empty-scene", scene: emptyScene(), dpr: 1 },
    // DPR 1 / 1.5 / 2 and fractional floor render extents (13x9 logical)
    { name: "present-frac-dpr1", scene: fracShadowScene().scene, dpr: 1 },
    {
      name: "present-frac-dpr1.5",
      scene: fracShadowScene().scene,
      dpr: 1.5,
      normalOptions: DPR_NORMAL_OPTIONS[1.5],
    },
    {
      name: "present-frac-dpr2",
      scene: fracShadowScene().scene,
      dpr: 2,
      normalOptions: DPR_NORMAL_OPTIONS[2],
    },
    // two backing-store resizes on the SAME presenter (32x32 -> 16x16 ->
    // 32x32), each frame compared
    {
      name: "present-two-resizes",
      renders: [
        { scene: lightingPanel("silicone"), dpr: 1 },
        { scene: twoLevelScene(LIGHT_FROM_RIGHT).scene, dpr: 1 },
        { scene: lightingPanel("silicone"), dpr: 1 },
      ],
    },
    // light/environment/exposure changes without stale presentation
    // dimensions (the same 32x32 presenter every frame)
    { name: "present-light-change", scene: lightingPanel("silicone", LIGHT_FROM_LEFT), dpr: 1 },
    {
      name: "present-env-exposure-change",
      scene: withEnv(withExposure(lightingPanel("silicone"), 4), 1, 0.25, 0.75),
      dpr: 1,
    },
  ];

  // -------------------------------------------------------------------------
  // Finalize: explicit catalog metadata for every fixture (stable id,
  // categories, logical/render dimensions, DPR, parameters, buffers+policy).
  // -------------------------------------------------------------------------

  function alphaHex(alpha) {
    if (alpha instanceof Uint8Array) {
      return Array.from(alpha, (v) => v.toString(16).padStart(2, "0")).join("");
    }
    const view = new DataView(alpha.buffer, alpha.byteOffset, alpha.byteLength);
    let hex = "";
    for (let i = 0; i < alpha.length; i++) {
      const bits = view.getUint32(i * 4, true);
      hex += (bits >>> 8).toString(16).padStart(6, "0") + (bits & 0xff).toString(16).padStart(2, "0");
    }
    return hex;
  }

  /**
   * Deterministic serializable description of a created scene: every field
   * that can affect output (geometry, material table, light, environment,
   * exposure). Typed mask alpha arrays become canonical hex so the payload is
   * a plain JSON structure.
   */
  function describeScene(scene) {
    const lightDescription = {
      direction: { x: scene.light.direction.x, y: scene.light.direction.y, z: scene.light.direction.z },
      intensity: scene.light.intensity,
      // #41: the apparent light size (radians) affects the rendered
      // visibility/canvas output, so it MUST be part of the canonical
      // fixture metadata (mismatch reports and static-golden parameters).
      angularRadius: scene.light.angularRadius ?? 0,
    };
    // #45: the canonical f32 light color affects the rendered output, so a
    // NON-WHITE color must be part of the fixture metadata. The white
    // default is deliberately OMITTED so the historical white-light golden
    // payloads (and their digests) stay byte-identical.
    const color = scene.light.color;
    if (color !== undefined && (color.r !== 1 || color.g !== 1 || color.b !== 1)) {
      lightDescription.color = {
        r: color.r,
        g: color.g,
        b: color.b,
      };
    }
    return {
      width: scene.width,
      height: scene.height,
      surfaces: scene.surfaces.map((s) => ({
        id: s.id,
        position: { x: s.position.x, y: s.position.y },
        size: { x: s.size.x, y: s.size.y },
        elevation: s.elevation,
        thickness: s.thickness,
        bevelWidth: s.bevelWidth,
        profile: s.profile.kind,
        shape:
          s.shape.kind === "roundedRect"
            ? { kind: "roundedRect", radius: s.shape.radius }
            : {
                kind: "mask",
                mask: { width: s.shape.mask.width, height: s.shape.mask.height, alphaHex: alphaHex(s.shape.mask.alpha) },
              },
        material: s.material,
        castsShadow: s.castsShadow,
        receivesShadow: s.receivesShadow,
      })),
      materials: scene.materials,
      light: lightDescription,
      environment: {
        intensity: scene.environment.intensity,
        diffuseIntensity: scene.environment.diffuseIntensity,
        specularIntensity: scene.environment.specularIntensity,
      },
      exposure: scene.exposure,
    };
  }

  const CATEGORY_BY_FIXTURE = {
    // base fixtures
    "rounded-flat-dpr1": ["analytic-shape", "rounded-surface", "no-bevel", "height-field", "coverage", "object-id", "material-id", "normal-flat", "material-silicone", "opaque-owned-pixels", "static-golden"],
    "rounded-bevel-dpr1": ["analytic-shape", "rounded-surface", "bevel", "height-field", "normal-edge-bevel", "material-silicone", "static-golden"],
    "background-only-dpr1": ["empty-scene", "unowned-lit-background", "canvas-transparency", "static-golden"],
    "zero-height-ownership-dpr1": ["height-field", "ownership-tie", "opaque-owned-pixels", "static-golden"],
    "overlap-exact-ties-dpr1": ["overlap", "ownership-tie", "paint-order", "height-field", "material-metal", "static-golden"],
    "clipping-offscreen-dpr1": ["clipping", "offscreen", "translation", "static-golden"],
    "dpr1-fractional-floor": ["dpr-1", "fractional-extent"],
    "dpr1.5-fractional-floor": ["dpr-1.5", "fractional-extent"],
    "dpr2-fractional-floor": ["dpr-2", "fractional-extent", "static-golden"],
    "mask-f32-empty": ["mask-shape", "height-field"],
    "mask-f32-full": ["mask-shape", "height-field"],
    "mask-f32-edge": ["mask-shape", "height-field", "normal-boundary", "static-golden"],
    "mask-u8-empty": ["mask-shape"],
    "mask-u8-full": ["mask-shape", "static-golden"],
    "mask-u8-edge": ["mask-shape"],
    "multi-mask-f32-u8": ["mask-shape", "overlap", "paint-order"],
    // synthetic normals
    "synth-flat-constant": ["normal-synthetic"],
    "synth-x-ramp-sign": ["normal-synthetic", "static-golden"],
    "synth-diagonal-slope": ["normal-synthetic"],
    "synth-plateau-edges": ["normal-synthetic", "normal-boundary"],
    "synth-wrap-guard": ["normal-synthetic"],
    "synth-options-change": ["normal-synthetic"],
    "synth-extreme-f32-diff-scale": ["normal-synthetic", "extreme-f32", "static-golden"],
    "synth-extreme-diagonal-signs": ["normal-synthetic", "extreme-f32"],
    "synth-extreme-x-scale-small-heights": ["normal-synthetic", "extreme-f32"],
    "synth-extreme-normal-scale-small-heights": ["normal-synthetic", "extreme-f32"],
    "synth-normal-scale-below-min-subnormal": ["normal-synthetic", "subnormal"],
    "synth-normal-scale-min-subnormal": ["normal-synthetic", "subnormal"],
    "synth-normal-scale-min-subnormal-flat": ["normal-synthetic", "subnormal"],
    // shadow fixtures
    "shadow-two-level-light-right": ["shadow-visibility", "caster-height", "shadow-occluder-receiver-separation", "translucent-shadow-pixels", "static-golden"],
    "shadow-two-level-light-left": ["shadow-visibility", "caster-height", "shadow-opposing-directions"],
    "shadow-occluder-removed": ["shadow-visibility", "shadow-occluder-receiver-separation", "cast-flag"],
    "shadow-non-casting-top": ["shadow-visibility", "cast-flag"],
    "shadow-panel-receives": ["shadow-visibility", "receive-flag"],
    "shadow-receives-false": ["shadow-visibility", "receive-flag"],
    "shadow-bilinear-boundary": ["shadow-visibility", "sampling-boundary"],
    "shadow-thin-caster-aabb-edge": ["shadow-visibility", "sampling-boundary", "clipping"],
    "shadow-bilinear-support-boundary": ["shadow-visibility", "sampling-boundary", "threshold-equality"],
    "shadow-scene-edge-last-valid-step": ["shadow-visibility", "shadow-max-distance", "clipping"],
    "shadow-negative-threshold-cull-guard": ["shadow-visibility", "shadow-options", "offscreen"],
    "shadow-equality-at-threshold": ["shadow-visibility", "threshold-equality"],
    "shadow-strict-above-threshold": ["shadow-visibility", "threshold-equality"],
    "shadow-tie-overlap-ordering": ["shadow-visibility", "overlap", "ownership-tie", "paint-order"],
    "shadow-mask-caster": ["shadow-visibility", "mask-shape", "glyph-shape"],
    "shadow-clipped-offscreen-caster": ["shadow-visibility", "clipping", "offscreen"],
    "shadow-vertical-light": ["shadow-visibility", "shadow-no-shadow-vertical"],
    "shadow-near-vertical-light": ["shadow-visibility", "shadow-no-shadow-vertical"],
    "shadow-y-light-bottom-exit": ["shadow-visibility", "light-direction-change"],
    "shadow-y-light-top-exit": ["shadow-visibility", "light-direction-change"],
    "shadow-short-max-distance": ["shadow-visibility", "shadow-max-distance", "static-golden"],
    "shadow-custom-options-a": ["shadow-visibility", "shadow-options"],
    "shadow-custom-options-b": ["shadow-visibility", "shadow-options"],
    "shadow-soft-radius-0.15-samples-8": ["shadow-visibility", "soft-shadow"],
    "shadow-soft-radius-0.3-samples-16": ["shadow-visibility", "soft-shadow"],
    "shadow-soft-radius-0.05-samples-4": ["shadow-visibility", "soft-shadow"],
    "shadow-soft-samples-1-hard-compatible": ["shadow-visibility", "soft-shadow"],
    "shadow-soft-tall-caster-separation": [
      "shadow-visibility",
      "soft-shadow",
      "penumbra-separation",
    ],
    "shadow-soft-mask-caster": ["shadow-visibility", "soft-shadow", "mask-shape", "glyph-shape"],
    "shadow-dense-full-frame-hard": ["shadow-visibility", "shadow-options", "opaque-owned-pixels"],
    "shadow-dense-full-frame-soft": ["shadow-visibility", "soft-shadow", "sampling-boundary", "opaque-owned-pixels"],
    "shadow-prefix-dz-positive-before-boundary": ["shadow-visibility", "shadow-options", "shadow-synthetic", "shadow-max-distance"],
    "shadow-prefix-dz-positive-after-boundary": ["shadow-visibility", "shadow-options", "shadow-synthetic", "shadow-max-distance"],
    "shadow-prefix-dz-zero": ["shadow-visibility", "shadow-options", "shadow-synthetic"],
    "shadow-prefix-dz-negative": ["shadow-visibility", "shadow-options", "shadow-synthetic", "shadow-opposing-directions"],
    "shadow-prefix-receiver-above-height": ["shadow-visibility", "shadow-options", "shadow-synthetic", "threshold-equality"],
    "shadow-prefix-small-positive-dz": ["shadow-visibility", "shadow-options", "shadow-synthetic"],
    "shadow-prefix-large-valid-stepcount": ["shadow-visibility", "shadow-options", "shadow-synthetic", "shadow-max-distance"],
    "shadow-prefix-nondyadic-0.1": ["shadow-visibility", "shadow-options", "shadow-synthetic"],
    "shadow-prefix-nondyadic-0.3": ["shadow-visibility", "shadow-options", "shadow-synthetic"],
    "shadow-prefix-height-equality": ["shadow-visibility", "shadow-options", "shadow-synthetic", "threshold-equality"],
    "shadow-prefix-xy-height-same-step": ["shadow-visibility", "shadow-options", "shadow-synthetic", "shadow-max-distance"],
    // #43 reconstructed soft shadows (edge-aware visibility reconstruction)
    "shadow-reconstruction-radius-0.25-samples-4-r2": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-reconstruction-radius-0.15-samples-8-r2": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-reconstruction-tall-separation-r3": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-reconstruction-mask-caster-r2": ["shadow-visibility", "soft-shadow", "reconstruction", "mask-shape", "glyph-shape"],
    "shadow-reconstruction-dpr1.5": ["shadow-visibility", "soft-shadow", "reconstruction", "dpr-1.5", "fractional-extent"],
    "shadow-reconstruction-dpr2": ["shadow-visibility", "soft-shadow", "reconstruction", "dpr-2"],
    "shadow-reconstruction-nondyadic-9-tap-r1": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-half-dpr1": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-half-dpr1.5": ["shadow-visibility", "soft-shadow", "reconstruction", "dpr-1.5", "fractional-extent"],
    "shadow-half-dpr2": ["shadow-visibility", "soft-shadow", "reconstruction", "dpr-2"],
    "shadow-half-odd-extent": ["shadow-visibility", "soft-shadow", "reconstruction", "fractional-extent"],
    "shadow-half-mask-caster": ["shadow-visibility", "soft-shadow", "reconstruction", "mask-shape", "glyph-shape"],
    "shadow-half-thin-parts": ["shadow-visibility", "soft-shadow", "reconstruction", "sampling-boundary"],
    "shadow-half-reconstruction-disabled": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-half-radius-4": ["shadow-visibility", "soft-shadow", "reconstruction"],
    "shadow-reconstruction-hard-slab-r2": ["shadow-visibility", "reconstruction", "static-golden"],
    "shadow-reconstruction-hard-mask-caster": ["shadow-visibility", "reconstruction", "mask-shape", "glyph-shape", "static-golden"],
    "shadow-reconstruction-hard-thin-caster": ["shadow-visibility", "reconstruction", "sampling-boundary", "clipping", "static-golden"],
    "shadow-reconstruction-hard-thin-tip": ["shadow-visibility", "reconstruction", "mask-shape", "glyph-shape"],
    "shadow-reconstruction-hard-dpr2": ["shadow-visibility", "reconstruction", "dpr-2", "static-golden"],
    "shadow-non-binary-step-0.1": ["shadow-visibility", "shadow-options"],
    "shadow-f32-vs-f64-equality": ["shadow-visibility", "threshold-equality"],
    "shadow-frac-dpr1": ["shadow-visibility", "dpr-1", "fractional-extent"],
    "shadow-frac-dpr1.5": ["shadow-visibility", "dpr-1.5", "fractional-extent"],
    "shadow-frac-dpr2": ["shadow-visibility", "dpr-2", "fractional-extent", "static-golden"],
    "shadow-synth-self-shadow-bias-sets": ["shadow-synthetic", "shadow-options"],
    // lighting fixtures
    "lighting-silicone": ["lighting", "material-silicone", "static-golden"],
    "lighting-matte": ["lighting", "material-matte", "static-golden"],
    "lighting-metal": ["lighting", "material-metal", "static-golden"],
    "lighting-base-plane": ["lighting", "material-base", "unowned-lit-background"],
    "lighting-material-overrides": ["lighting", "material-override"],
    "lighting-env-off": ["lighting", "environment-off", "static-golden"],
    "lighting-env-shares": ["lighting", "environment-on"],
    "lighting-env-no-shares": ["lighting", "environment-on"],
    "lighting-exposure-0": ["lighting", "exposure-zero", "static-golden"],
    "lighting-exposure-low": ["lighting", "exposure-low"],
    "lighting-exposure-default": ["lighting", "exposure-default"],
    "lighting-exposure-high": ["lighting", "exposure-high"],
    "lighting-visibility-shadowed": ["lighting", "shadow-visibility", "translucent-shadow-pixels"],
    "lighting-visibility-lit": ["lighting", "shadow-no-shadow-vertical"],
    "lighting-light-right": ["lighting", "light-direction-change"],
    "lighting-light-left": ["lighting", "light-direction-change", "static-golden"],
    "lighting-light-vertical": ["lighting", "light-direction-change"],
    "lighting-degenerate-half-vector": ["lighting", "degenerate-half-vector"],
    "lighting-frac-dpr1": ["lighting", "dpr-1", "fractional-extent"],
    "lighting-frac-dpr1.5": ["lighting", "dpr-1.5", "fractional-extent", "static-golden"],
    "lighting-frac-dpr2": ["lighting", "dpr-2", "fractional-extent"],
    "lighting-f32-stress": ["lighting", "exposure-extreme-finite", "extreme-f32", "environment-on", "static-golden"],
    "lighting-ambient-0": ["lighting", "lighting-options"],
    "lighting-ambient-half": ["lighting", "lighting-options"],
    "lighting-ambient-saturated": ["lighting", "lighting-options"],
    // #45 directional-light color (linear RGB)
    "lighting-color-white": ["lighting", "light-color"],
    "lighting-color-red": ["lighting", "light-color"],
    "lighting-color-green": ["lighting", "light-color"],
    "lighting-color-blue": ["lighting", "light-color"],
    "lighting-color-warm": ["lighting", "light-color"],
    "lighting-color-hdr": ["lighting", "light-color"],
    "lighting-color-hdr-extreme": ["lighting", "light-color", "extreme-f32", "static-golden"],
    // presentation fixtures
    "present-silicone-opaque": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "material-silicone", "opaque-owned-pixels", "static-golden"],
    "present-matte-opaque": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "material-matte"],
    "present-metal-opaque": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "material-metal"],
    "present-lit-background": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "unowned-lit-background"],
    "present-shadow-default": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "translucent-shadow-pixels", "static-golden"],
    "present-shadow-custom-tint-alpha": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "translucent-shadow-pixels", "composite-options"],
    "present-shadow-alpha-0": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "composite-options"],
    "present-shadow-alpha-1": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "composite-options"],
    "present-soft-shadow-custom-tint-alpha": [
      "canvas-composition",
      "canvas-format-normalization",
      "canvas-transparency",
      "composite-options",
      "soft-shadow",
    ],
    "present-reconstructed-soft-shadow": [
      "canvas-composition",
      "canvas-format-normalization",
      "canvas-transparency",
      "composite-options",
      "soft-shadow",
      "reconstruction",
    ],
    "present-reconstructed-soft-shadow-colored-light": [
      "canvas-composition",
      "canvas-format-normalization",
      "canvas-transparency",
      "composite-options",
      "soft-shadow",
      "reconstruction",
      "light-color",
    ],
    "present-reconstructed-hard": [
      "canvas-composition",
      "canvas-format-normalization",
      "canvas-transparency",
      "reconstruction",
    ],
    "present-color-hdr-extreme": [
      "canvas-composition",
      "canvas-format-normalization",
      "light-color",
      "extreme-f32",
    ],
    "present-overlap-ownership": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "overlap", "ownership-tie", "paint-order"],
    "present-clipped-offscreen": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "clipping", "offscreen", "canvas-clipped-output"],
    "present-empty-scene": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "empty-scene"],
    "present-frac-dpr1": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "dpr-1", "fractional-extent"],
    "present-frac-dpr1.5": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "dpr-1.5", "fractional-extent", "static-golden"],
    "present-frac-dpr2": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "dpr-2", "fractional-extent"],
    "present-two-resizes": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "canvas-resize", "resize", "static-golden"],
    "present-light-change": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "light-direction-change"],
    "present-env-exposure-change": ["canvas-composition", "canvas-format-normalization", "canvas-transparency", "environment-on", "exposure-high"],
  };

  const GOLDEN_FIXTURES = new Set([
    "rounded-flat-dpr1",
    "rounded-bevel-dpr1",
    "background-only-dpr1",
    "zero-height-ownership-dpr1",
    "overlap-exact-ties-dpr1",
    "clipping-offscreen-dpr1",
    "dpr2-fractional-floor",
    "mask-f32-edge",
    "mask-u8-full",
    "synth-x-ramp-sign",
    "synth-extreme-f32-diff-scale",
    "shadow-two-level-light-right",
    "shadow-reconstruction-hard-slab-r2",
    "shadow-reconstruction-hard-mask-caster",
    "shadow-reconstruction-hard-thin-caster",
    "shadow-reconstruction-hard-dpr2",
    "shadow-short-max-distance",
    "shadow-frac-dpr2",
    "lighting-silicone",
    "lighting-matte",
    "lighting-metal",
    "lighting-env-off",
    "lighting-exposure-0",
    "lighting-light-left",
    "lighting-frac-dpr1.5",
    "lighting-f32-stress",
    "lighting-color-hdr-extreme",
    "present-silicone-opaque",
    "present-shadow-default",
    "present-frac-dpr1.5",
    "present-two-resizes",
  ]);

  function finalizeFixture(entry, index, isPresentation) {
    const id = entry.name;
    const categories = CATEGORY_BY_FIXTURE[id];
    if (categories === undefined) {
      throw new Error(`catalog: fixture "${id}" has no declared categories`);
    }
    for (const category of categories) {
      if (!CATEGORIES.includes(category)) {
        throw new Error(`catalog: fixture "${id}" declares unknown category "${category}"`);
      }
    }
    const dpr = entry.dpr ?? 1;
    const source = entry.renders !== undefined ? entry.renders[0].scene : entry.scene;
    const logical =
      source !== undefined
        ? { width: source.width, height: source.height }
        : { width: entry.width, height: entry.height };
    const dprF = Math.fround(dpr);
    const render = {
      width: Math.max(1, Math.floor(logical.width * dprF)),
      height: Math.max(1, Math.floor(logical.height * dprF)),
    };
    const options = {};
    if (entry.normalOptions !== undefined) options.normal = entry.normalOptions;
    if (entry.shadowOptions !== undefined) options.shadow = entry.shadowOptions;
    if (entry.lightingOptions !== undefined) options.lighting = entry.lightingOptions;
    if (entry.compositeOptions !== undefined) options.composite = entry.compositeOptions;
    if (entry.shadowSynth === true && entry.optionSets !== undefined) {
      options.shadowSets = entry.optionSets;
    } else if (entry.optionSets !== undefined) {
      options.normalSets = entry.optionSets;
    }
    const params = {
      scene: source !== undefined ? describeScene(source) : { width: entry.width, height: entry.height },
      dpr,
      render: { width: render.width, height: render.height },
      options,
    };
    if (isPresentation === true && entry.renders !== undefined) {
      params.frames = entry.renders.map((frame, frameIndex) => ({
        frame: frameIndex,
        dpr: frame.dpr ?? 1,
        scene: describeScene(frame.scene),
        options: {
          ...(frame.normalOptions !== undefined ? { normal: frame.normalOptions } : {}),
          ...(frame.shadowOptions !== undefined ? { shadow: frame.shadowOptions } : {}),
          ...(frame.lightingOptions !== undefined ? { lighting: frame.lightingOptions } : {}),
          ...(frame.compositeOptions !== undefined ? { composite: frame.compositeOptions } : {}),
        },
      }));
    }
    let buffers;
    if (entry.synthetic === true || entry.optionChange === true) {
      buffers = ["normal"];
    } else if (entry.shadowSynth === true || entry.shadowPrefixSynth === true) {
      buffers = ["visibility"];
    } else if (isPresentation === true) {
      buffers =
        entry.renders !== undefined
          ? entry.renders.map((_, frameIndex) => `canvas-frame-${frameIndex}`)
          : ["canvas-frame-0"];
    } else {
      buffers = [...COMPUTE_CHAIN_BUFFERS];
    }
    return {
      ...entry,
      id,
      name: id,
      categories: Object.freeze([...categories]),
      dpr,
      logical: Object.freeze(logical),
      render: Object.freeze(render),
      params: Object.freeze(params),
      buffers: Object.freeze(buffers),
      golden: GOLDEN_FIXTURES.has(id),
      catalogIndex: index,
    };
  }

  const computeFixtures = Object.freeze(FIXTURES.map((entry, index) => finalizeFixture(entry, index, false)));
  const presentationFixtures = Object.freeze(
    PRESENTATION_FIXTURES.map((entry, index) => finalizeFixture(entry, index, true)),
  );

  // encodeScene smoke check: every scene fixture must encode at its DPR (the
  // golden payload depends on the frozen ABI, so a broken encoder is caught
  // at catalog load time).
  for (const fixture of computeFixtures) {
    if (fixture.scene !== undefined) {
      encodeScene(fixture.scene, fixture.dpr);
    }
  }
  for (const fixture of presentationFixtures) {
    for (const frame of fixture.renders ?? [{ scene: fixture.scene, dpr: fixture.dpr }]) {
      encodeScene(frame.scene, frame.dpr);
    }
  }

  return {
    catalogVersion: CATALOG_VERSION,
    computeFixtures,
    presentationFixtures,
  };
}

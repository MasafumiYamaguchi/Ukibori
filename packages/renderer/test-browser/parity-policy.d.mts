// Type declarations for parity-policy.mjs (consumed by the vitest unit tests).

type NumericArray = ArrayLike<number>;

export interface BoundaryBudget {
  readonly count: number;
  readonly fraction: number;
}

export declare const PARITY_POLICY_VERSION: number;
export declare const DEFAULT_BOUNDARY_BUDGET: BoundaryBudget;
export declare const FINAL_IMAGE_POLICY: {
  readonly channelTolerance: number;
  readonly boundaryChannelTolerance: number;
  readonly boundaryBudget: BoundaryBudget;
  readonly exactAlphaValues: readonly number[];
  readonly premultiplied: true;
};
export declare const LIGHTING_COLOR_POLICY: {
  readonly channelTolerance: number;
  readonly boundaryChannelTolerance: number;
  readonly boundaryBudget: BoundaryBudget;
  readonly exactAlpha: number;
};
export interface VisibilityModePolicy {
  readonly abs: number;
  readonly binary: boolean;
  readonly boundaryBudget: BoundaryBudget;
}
export declare const VISIBILITY_POLICY: {
  readonly hard: VisibilityModePolicy;
  readonly soft: VisibilityModePolicy;
};
export declare const FIELD_POLICY: {
  readonly height: { readonly abs: number };
  readonly casterHeight: { readonly abs: number };
  readonly maskSdf: { readonly abs: number };
  readonly normal: { readonly component: number; readonly length: number };
  readonly diffuse: { readonly abs: number; readonly rel: number };
  readonly specular: { readonly abs: number; readonly rel: number };
};
export declare const EXACT_FIELDS: readonly string[];

export declare function allowedBoundaryCount(budget: Partial<BoundaryBudget> | undefined, total: number): number;
export declare function budgetFor(
  fixture: { parityBudget?: Record<string, Partial<BoundaryBudget>> } | null | undefined,
  buffer: string,
  fallback?: BoundaryBudget,
): BoundaryBudget;
export declare function boundaryMaskFromFields(
  fields: ReadonlyArray<NumericArray | null | undefined>,
  width: number,
  height: number,
  options?: { radius?: number; threshold?: number },
): Uint8Array;

export interface Rgba8Sample {
  index: number;
  x: number;
  y: number;
  reference: number[];
  actual: number[];
  delta: number[];
  reason: string;
  alphaMismatch: boolean;
}
export interface Rgba8Report {
  total: number;
  failures: number;
  alphaBad: number;
  premultipliedBad: number;
  boundaryCount: number;
  boundaryAllowed: number;
  boundaryOverflow: number;
  oneStepPixels: number;
  maxDelta: number[];
  maxChannelDelta: number;
  ok: boolean;
  samples: Rgba8Sample[];
}
export declare function compareRgba8Image(
  reference: Uint8Array | Uint8ClampedArray,
  actual: Uint8Array | Uint8ClampedArray,
  width: number,
  options?: {
    channelTolerance?: number;
    boundaryChannelTolerance?: number;
    boundaryBudget?: Partial<BoundaryBudget>;
    boundaryMask?: Uint8Array | null;
    exactAlphaValues?: readonly number[];
    exactAlpha?: number;
    premultiplied?: boolean;
    sampleLimit?: number;
  },
): Rgba8Report;

export interface VisibilityReport {
  total: number;
  failures: number;
  domainFailures: number;
  boundaryCount: number;
  boundaryAllowed: number;
  boundaryOverflow: number;
  maxAbsError: number;
  maxNonBoundaryError: number;
  ok: boolean;
  samples: Array<{ index: number; reference: number; actual: number; delta: number; reason: string; classification: string }>;
}
export declare function compareVisibilityField(
  reference: NumericArray,
  actual: NumericArray,
  width: number,
  options?: {
    mode?: "hard" | "soft";
    abs?: number;
    binary?: boolean;
    boundaryBudget?: Partial<BoundaryBudget>;
    boundaryMask?: Uint8Array;
    rows?: [number, number];
    sampleLimit?: number;
  },
): VisibilityReport;

export interface ScalarReport {
  total: number;
  failures: number;
  maxAbsError: number;
  ok: boolean;
  samples: Array<{ index: number; reference: number; actual: number; delta: number; bound: number }>;
}
export declare function compareScalarField(
  reference: NumericArray,
  actual: NumericArray,
  options?: { abs?: number; rel?: number; sampleLimit?: number },
): ScalarReport;

export interface UnitVectorReport {
  total: number;
  failures: number;
  maxComponentError: number;
  maxLengthError: number;
  ok: boolean;
  samples: unknown[];
}
export declare function compareUnitVectorField(
  reference: NumericArray,
  actual: NumericArray,
  options?: { component: number; length: number; sampleLimit?: number },
): UnitVectorReport;

export declare function compareExactValues(
  a: NumericArray,
  b: NumericArray,
): { total: number; failures: number; firstIndex: number; ok: boolean; lengthMismatch?: boolean };

export declare function createParityLedger(): {
  add(key: string, report: Partial<{ total: number; failures: number; maxAbsError: number; maxComponentError: number; maxChannelDelta: number; boundaryCount: number }>): void;
  rows(): Record<string, {
    comparisons: number;
    total: number;
    failures: number;
    maxAbsError: number;
    maxChannelDelta: number;
    boundaryCount: number;
    maxBoundaryFraction: number;
  }>;
};

/** v2: the interactive (lighter) quality tiers against the full tier of the same frame. */
export interface InteractiveTierBudget {
  readonly visibilityMean: number;
  readonly visibilityOver: number;
  readonly visibilityOverFraction: number;
  readonly imageMean: number;
  readonly imageOver: number;
  readonly imageOverFraction: number;
}
export declare const INTERACTIVE_TIER_POLICY: {
  readonly medium: InteractiveTierBudget;
  readonly low: InteractiveTierBudget;
};
export interface InteractiveTierReport {
  readonly ok: boolean;
  readonly problems: readonly string[];
  readonly measured: {
    readonly visibilityMean: number;
    readonly visibilityMax: number;
    readonly visibilityOverFraction: number;
    readonly imageMean: number;
    readonly imageMax: number;
    readonly imageOverFraction: number;
    readonly coverageMismatches: number;
    readonly premultipliedViolations: number;
    readonly width: number;
  };
}
export declare function compareInteractiveTier(
  input: {
    readonly fullImage: Uint8Array;
    readonly image: Uint8Array;
    readonly fullVisibility: Float32Array;
    readonly visibility: Float32Array;
    readonly width: number;
  },
  policy?: InteractiveTierBudget,
): InteractiveTierReport;

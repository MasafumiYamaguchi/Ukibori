import { RENDER_QUALITY_TIERS, RENDER_QUALITY_TIER_ORDER } from "ukibori-renderer";
import type { EffectiveRenderQuality, RenderQualityTier } from "ukibori-renderer";

/**
 * Phase 3-2 adaptive quality (DOM layer): while the light (or another frame
 * value) is moving, render at a lighter `RenderQualityTier` ONLY when the
 * GPU does not fit the display's frame budget; once the motion has stopped
 * for `settleMs`, render ONE full-quality frame. Geometry frames and static
 * frames are always full quality. On a GPU that fits the budget the tier
 * stays `"full"` and nothing changes (no extra frames are drawn).
 *
 * ## Signals (default configuration: no timestamp-query)
 *
 * - **Display refresh period**: a short `requestAnimationFrame` probe when
 *   the layer starts (~20 rAF deltas), refined by the last 30 intervals
 *   between consecutive interactive renders (below 50 ms; only a SHORTER
 *   period replaces the estimate: a slow GPU or input device can only make
 *   the intervals longer). Each estimate is the common rate (240 / 165 /
 *   144 / 120 / 100 / 90 / 75 / 60 / 50 / 30 Hz) that explains the most
 *   deltas within +-10 % (`estimateRefreshPeriod`; ties pick the longer
 *   period). Until a sample exists the period is 60 Hz.
 * - **Late frames**: a frame is late when its queue work completed more than
 *   `LATE_FACTOR` refresh periods after its submit (the GPU
 *   is behind and the compositor drops frames — Chrome keeps rAF at the
 *   display rate even then), or when the interval between consecutive
 *   interactive renders (rAF timestamps under the default scheduler) is
 *   longer than `MISS_FACTOR` x the refresh period. A late frame alone is
 *   not proof of a GPU problem (a busy main thread or a slow input device
 *   also cause long intervals), and an over-budget estimate alone may be
 *   delivery latency on a GPU that still keeps up, so a step down needs
 *   both.
 * - **GPU frame time**: `GPUQueue.onSubmittedWorkDone()` is requested right
 *   after each GPU frame's single submit (no waiting: the promise only
 *   records its resolution time). The frame's GPU time is estimated as
 *   `done - max(submit, previous done)`: the queue starts the frame when it
 *   was submitted or when the previous frame finished, whichever is later.
 *   The estimate includes the promise's delivery latency, so it is an upper
 *   bound.
 *
 * ## Decision (hysteresis)
 *
 * - budget = `BUDGET_FRACTION` x refresh period.
 * - **down**: among the last `DOWN_WINDOW` interactive frames rendered at
 *   the current tier, at least `DOWN_COUNT` exceed the budget, AND at least
 *   `MISS_COUNT` of those frames were late (or `MISS_COUNT` of the last
 *   `DOWN_WINDOW` render intervals missed a refresh) -> one tier lighter. The window is cleared on every change, so a decision always
 *   uses frames rendered at the new tier.
 * - **up**: at least `UP_WINDOW` interactive frames at the current tier,
 *   `UP_HOLD_MS` (doubled after every up-step that is reverted within
 *   `REVERT_MS`, up to `UP_HOLD_MAX_MS`) since the last change, and the
 *   predicted cost of the heavier tier below `UP_FRACTION` x budget. The
 *   prediction is the heavier tier's last measured median when it is less
 *   than `COST_TTL_MS` old (the full tier is also measured by every settle
 *   frame), otherwise the current median x `TIER_COST_RATIO`.
 */

/** Interactive tiers, heaviest first (the renderer's `RENDER_QUALITY_TIER_ORDER`). */
export type AdaptiveQualityTier = RenderQualityTier;

/** `adaptiveQuality` option object. */
export interface AdaptiveQualityOptions {
  /**
   * Fix the tier of EVERY GPU frame (testing / debugging): no measurement,
   * no settle redraw. Omit for the automatic mode.
   */
  readonly tier?: AdaptiveQualityTier;
  /** idle time after the last interactive frame before the full-quality redraw (ms, default 150) */
  readonly settleMs?: number;
}

/** `true` / omitted = automatic, `false` = always full quality, or the options. */
export type AdaptiveQualitySetting = boolean | AdaptiveQualityOptions;

export type AdaptiveQualityMode = "auto" | "fixed" | "off";

/** `debugState().adaptiveQuality`: the current tier and the evidence behind it. */
export interface AdaptiveQualityState {
  readonly mode: AdaptiveQualityMode;
  /** the tier interactive frames render at now */
  readonly tier: AdaptiveQualityTier;
  /** the tier the last GPU frame was rendered at */
  readonly lastFrameTier: AdaptiveQualityTier;
  /** whether the last GPU frame was an interactive (frame-value only) frame */
  readonly lastFrameInteractive: boolean;
  /** a full-quality redraw is scheduled (motion stopped at a lighter tier) */
  readonly settlePending: boolean;
  readonly settleMs: number;
  /** estimated display refresh period (ms) */
  readonly refreshMs: number;
  readonly refreshSource: "default" | "probe" | "frames";
  /** GPU time budget per frame (ms) */
  readonly budgetMs: number;
  /** median GPU-time estimate of the current tier's interactive window (ms) */
  readonly gpuMs: number | null;
  /** most recent GPU-time estimates of interactive frames at the current tier (ms, oldest first) */
  readonly recentGpuMs: readonly number[];
  /** frames of the current window over the budget */
  readonly overBudget: number;
  /** recent interactive render intervals (ms) and how many missed a refresh */
  readonly recentIntervalsMs: readonly number[];
  readonly missedFrames: number;
  /** frames of the current window that completed more than one refresh after their submit */
  readonly lateFrames: number;
  /** `done - submit` of the recent interactive frames at the current tier (ms, oldest first) */
  readonly recentLatencyMs: readonly number[];
  /** last measured median per tier (ms) */
  readonly tierCostMs: Readonly<Partial<Record<AdaptiveQualityTier, number>>>;
  /** GPU-time estimates are available (`onSubmittedWorkDone` exists) */
  readonly measuring: boolean;
  /** number of tier changes so far */
  readonly changes: number;
  readonly lastChange: {
    readonly from: AdaptiveQualityTier;
    readonly to: AdaptiveQualityTier;
    readonly reason: string;
    readonly atMs: number;
  } | null;
  /** full-quality settle redraws drawn so far */
  readonly settleRedraws: number;
}

export const DEFAULT_SETTLE_MS = 150;
export const DEFAULT_REFRESH_MS = 1000 / 60;
/**
 * GPU budget as a fraction of the refresh period. The estimate carries the
 * completion promise's delivery latency (measured ~1.5 ms over the
 * timestamp-query GPU time on Apple M4 Pro / Chrome), so the budget is close
 * to the whole period.
 */
export const BUDGET_FRACTION = 0.9;
/** a frame is late when `done - submit` exceeds this many refresh periods */
export const LATE_FACTOR = 1.25;
export const DOWN_WINDOW = 8;
export const DOWN_COUNT = 6;
export const MISS_COUNT = 4;
export const MISS_FACTOR = 1.5;
export const UP_WINDOW = 24;
export const UP_FRACTION = 0.6;
export const UP_HOLD_MS = 1000;
export const UP_HOLD_MAX_MS = 16000;
export const REVERT_MS = 3000;
export const COST_TTL_MS = 10000;
export const TIER_COST_RATIO = 2;
/** estimates above this are discarded (hidden tab, suspended device) */
const MAX_ESTIMATE_MS = 250;
const REFRESH_RATES_HZ = [240, 165, 144, 120, 100, 90, 75, 60, 50, 30];
const REFRESH_WINDOW = 30;
const MAX_REFRESH_SAMPLE_MS = 50;

/** Snap a measured frame period to the nearest common refresh rate. */
export function snapRefreshPeriod(periodMs: number): number {
  let best = DEFAULT_REFRESH_MS;
  let bestError = Infinity;
  for (const hz of REFRESH_RATES_HZ) {
    const candidate = 1000 / hz;
    const error = Math.abs(Math.log(periodMs / candidate));
    if (error < bestError) {
      best = candidate;
      bestError = error;
    }
  }
  return best;
}

/**
 * The refresh period that explains the most frame deltas: for each common
 * rate, the number of deltas within +-10 % of that period; the rate with the
 * most hits wins (ties: the LONGER period, the conservative budget). Jittery
 * vsync timestamps (a delta of 7.6 ms on a 120 Hz display) never select a
 * faster display the way a snapped median can. Null without hits.
 */
export function estimateRefreshPeriod(deltas: readonly number[]): number | null {
  let best: number | null = null;
  let bestHits = 0;
  for (const hz of [...REFRESH_RATES_HZ].reverse()) {
    const period = 1000 / hz;
    const hits = deltas.filter((d) => Math.abs(d - period) <= period * 0.1).length;
    if (hits > bestHits) {
      best = period;
      bestHits = hits;
    }
  }
  return best;
}

function percentile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

/**
 * The renderer quality knobs of a tier at a display `dpr`. The shadow sweep
 * decimation is capped so one decimated texel covers at most 2 CSS px
 * (`scale <= 2 * dpr`; scales are 1, 2 or 4): at DPR 1 the `"low"` tier
 * sweeps at 1/2 resolution like `"medium"` (a 4 CSS px raster showed blocky
 * shadow edges in the phase 3-2 screenshots), at DPR 2 at 1/4.
 */
export function renderQualityForTier(tier: AdaptiveQualityTier, dpr: number): EffectiveRenderQuality {
  const knobs = RENDER_QUALITY_TIERS[tier];
  const cap = Math.max(1, 2 * (Number.isFinite(dpr) ? dpr : 1));
  const shadowScale = ([4, 2, 1] as const).find((s) => s <= knobs.shadowScale && s <= cap) ?? 1;
  return { ...knobs, shadowScale };
}

/** Normalize the public setting. */
export function resolveAdaptiveQuality(setting: AdaptiveQualitySetting | undefined): {
  readonly mode: AdaptiveQualityMode;
  readonly tier: AdaptiveQualityTier;
  readonly settleMs: number;
} {
  if (setting === false) return { mode: "off", tier: "full", settleMs: DEFAULT_SETTLE_MS };
  const options = typeof setting === "object" && setting !== null ? setting : {};
  const settleMs =
    typeof options.settleMs === "number" && Number.isFinite(options.settleMs) && options.settleMs >= 0
      ? options.settleMs
      : DEFAULT_SETTLE_MS;
  if (options.tier !== undefined && (RENDER_QUALITY_TIER_ORDER as readonly string[]).includes(options.tier)) {
    return { mode: "fixed", tier: options.tier, settleMs };
  }
  return { mode: "auto", tier: "full", settleMs };
}

interface Sample {
  readonly tier: AdaptiveQualityTier;
  /** GPU-time estimate */
  readonly ms: number;
  /** completed more than one refresh period after its submit */
  readonly late: boolean;
  /** done - submit (ms) */
  readonly latency: number;
}

/**
 * The pure decision logic (clock injected; no DOM, no GPU). `UkiboriDom`
 * feeds it frame submissions / completions and refresh samples and asks it
 * for each frame's tier.
 */
export class AdaptiveQualityController {
  private mode: AdaptiveQualityMode = "auto";
  private fixedTier: AdaptiveQualityTier = "full";
  private settleMsValue = DEFAULT_SETTLE_MS;
  private tierIndex = 0;
  private refreshMsValue = DEFAULT_REFRESH_MS;
  private refreshSource: AdaptiveQualityState["refreshSource"] = "default";
  private readonly refreshSamples: number[] = [];
  /** recent interactive render intervals (ms) for the missed-frame signal */
  private intervals: number[] = [];
  private window: Sample[] = [];
  private readonly tierCost: Partial<Record<AdaptiveQualityTier, { ms: number; at: number }>> = {};
  private lastDone = -Infinity;
  private lastChangeAt = -Infinity;
  private upHoldMs = UP_HOLD_MS;
  private lastUpAt = -Infinity;
  private changeCount = 0;
  private lastChangeInfo: AdaptiveQualityState["lastChange"] = null;
  private lastFrame: { tier: AdaptiveQualityTier; interactive: boolean } = { tier: "full", interactive: false };
  private measuring = false;
  private settlePendingValue = false;
  private settleRedrawCount = 0;

  constructor(private readonly now: () => number, setting?: AdaptiveQualitySetting) {
    this.configure(setting);
  }

  /**
   * Apply the public setting; returns whether it changed. Switching the mode
   * or the fixed tier resets the automatic state (back to full quality).
   */
  configure(setting: AdaptiveQualitySetting | undefined): boolean {
    const resolved = resolveAdaptiveQuality(setting);
    const modeChanged = resolved.mode !== this.mode || resolved.tier !== this.fixedTier;
    const changed = modeChanged || resolved.settleMs !== this.settleMsValue;
    if (modeChanged) {
      this.tierIndex = 0;
      this.window = [];
      this.lastChangeAt = -Infinity;
      this.upHoldMs = UP_HOLD_MS;
    }
    this.mode = resolved.mode;
    this.fixedTier = resolved.tier;
    this.settleMsValue = resolved.settleMs;
    return changed;
  }

  get settleMs(): number {
    return this.settleMsValue;
  }

  get currentMode(): AdaptiveQualityMode {
    return this.mode;
  }

  /** The tier interactive frames render at now. */
  get interactiveTier(): AdaptiveQualityTier {
    if (this.mode === "off") return "full";
    if (this.mode === "fixed") return this.fixedTier;
    return RENDER_QUALITY_TIER_ORDER[this.tierIndex];
  }

  /** The tier of one frame: static / geometry / settle frames are full (except a fixed tier). */
  tierForFrame(interactive: boolean): AdaptiveQualityTier {
    if (this.mode === "fixed") return this.fixedTier;
    return interactive ? this.interactiveTier : "full";
  }

  /** Whether a full-quality redraw should follow `settleMs` after this frame. */
  needsSettle(tier: AdaptiveQualityTier, interactive: boolean): boolean {
    return this.mode === "auto" && interactive && tier !== "full";
  }

  get budgetMs(): number {
    return this.refreshMsValue * BUDGET_FRACTION;
  }

  get refreshMs(): number {
    return this.refreshMsValue;
  }

  set settlePending(value: boolean) {
    this.settlePendingValue = value;
  }

  noteSettleRedraw(): void {
    this.settleRedrawCount += 1;
  }

  /** Refresh period from an idle rAF probe (deltas in ms). */
  refreshProbe(deltas: readonly number[]): void {
    const valid = deltas.filter((d) => d > 1 && d < MAX_REFRESH_SAMPLE_MS);
    if (valid.length < 4) return;
    const period = estimateRefreshPeriod(valid);
    if (period === null) return;
    this.refreshMsValue = period;
    this.refreshSource = "probe";
  }

  /**
   * Interval between two consecutive interactive renders (rAF time when
   * available). Feeds the missed-frame signal and, without a probe, the
   * refresh estimate (a slow GPU or input device can only make the intervals
   * LONGER than the refresh period, so only a shorter median replaces it).
   */
  frameInterval(intervalMs: number): void {
    if (!(intervalMs > 1)) return;
    this.intervals.push(intervalMs);
    if (this.intervals.length > DOWN_WINDOW) this.intervals.shift();
    if (intervalMs >= MAX_REFRESH_SAMPLE_MS) return;
    this.refreshSamples.push(intervalMs);
    if (this.refreshSamples.length > REFRESH_WINDOW) this.refreshSamples.shift();
    if (this.refreshSamples.length < 8) return;
    const snapped = estimateRefreshPeriod(this.refreshSamples) ?? this.refreshMsValue;
    if (snapped < this.refreshMsValue - 0.01) {
      this.refreshMsValue = snapped;
      this.refreshSource = "frames";
    }
  }

  /** Missed refreshes among the recent interactive intervals. */
  private missedFrames(): number {
    return this.intervals.filter((ms) => ms > this.refreshMsValue * MISS_FACTOR).length;
  }

  /** Record what the last GPU frame was rendered at. */
  frameRendered(tier: AdaptiveQualityTier, interactive: boolean): void {
    this.lastFrame = { tier, interactive };
  }

  /**
   * A frame's queue work completed (`onSubmittedWorkDone` resolution time).
   * `submitAt` is the host time right after its submit.
   */
  frameCompleted(tier: AdaptiveQualityTier, interactive: boolean, submitAt: number, doneAt: number): void {
    this.measuring = true;
    const start = Math.max(submitAt, this.lastDone);
    this.lastDone = Math.max(this.lastDone, doneAt);
    const ms = doneAt - start;
    if (!(ms >= 0 && ms <= MAX_ESTIMATE_MS) || this.mode !== "auto") return;
    const now = this.now();
    if (!interactive) {
      // a settle / static full-quality frame: an isolated measurement of the
      // full tier (upper bound: the GPU was idle before it)
      if (tier === "full") this.tierCost.full = { ms, at: now };
      return;
    }
    if (tier !== this.interactiveTier) return; // rendered before the last change
    this.window.push({ tier, ms, late: doneAt - submitAt > this.refreshMsValue * LATE_FACTOR, latency: doneAt - submitAt });
    if (this.window.length > UP_WINDOW) this.window.shift();
    this.decide(now);
  }

  private decide(now: number): void {
    const budget = this.budgetMs;
    const recent = this.window.slice(-DOWN_WINDOW);
    const over = recent.filter((s) => s.ms > budget).length;
    const missed = this.missedFrames();
    const late = recent.filter((s) => s.late).length;
    const lightest = RENDER_QUALITY_TIER_ORDER.length - 1;
    if (recent.length >= DOWN_WINDOW && over >= DOWN_COUNT && (late >= MISS_COUNT || missed >= MISS_COUNT) && this.tierIndex < lightest) {
      const median = percentile(recent.map((s) => s.ms), 0.5);
      if (now - this.lastUpAt < REVERT_MS) {
        this.upHoldMs = Math.min(UP_HOLD_MAX_MS, this.upHoldMs * 2);
      }
      this.change(this.tierIndex + 1, now,
        `${over}/${recent.length} frames over the ${budget.toFixed(2)} ms budget (median ${median.toFixed(2)} ms), ` +
          `${late}/${recent.length} frames late, ${missed}/${this.intervals.length} intervals missed ` +
          `(refresh ${this.refreshMsValue.toFixed(2)} ms)`, median);
      return;
    }
    if (this.tierIndex === 0 || this.window.length < UP_WINDOW || now - this.lastChangeAt < this.upHoldMs) return;
    const median = percentile(this.window.map((s) => s.ms), 0.5);
    const heavier = RENDER_QUALITY_TIER_ORDER[this.tierIndex - 1];
    const known = this.tierCost[heavier];
    const predicted = known !== undefined && now - known.at < COST_TTL_MS ? known.ms : median * TIER_COST_RATIO;
    if (predicted < budget * UP_FRACTION) {
      this.change(this.tierIndex - 1, now,
        `predicted ${heavier} ${predicted.toFixed(2)} ms < ${(budget * UP_FRACTION).toFixed(2)} ms (current median ${median.toFixed(2)} ms)`, median);
      this.lastUpAt = now;
    }
  }

  private change(index: number, now: number, reason: string, currentMedian: number): void {
    const from = RENDER_QUALITY_TIER_ORDER[this.tierIndex];
    this.tierCost[from] = { ms: currentMedian, at: now };
    this.tierIndex = index;
    this.window = [];
    this.intervals = [];
    this.lastChangeAt = now;
    this.changeCount += 1;
    this.lastChangeInfo = { from, to: RENDER_QUALITY_TIER_ORDER[index], reason, atMs: now };
  }

  state(): AdaptiveQualityState {
    const tierCostMs: Partial<Record<AdaptiveQualityTier, number>> = {};
    for (const tier of RENDER_QUALITY_TIER_ORDER) {
      const cost = this.tierCost[tier];
      if (cost !== undefined) tierCostMs[tier] = cost.ms;
    }
    const budget = this.budgetMs;
    return {
      mode: this.mode,
      tier: this.interactiveTier,
      lastFrameTier: this.lastFrame.tier,
      lastFrameInteractive: this.lastFrame.interactive,
      settlePending: this.settlePendingValue,
      settleMs: this.settleMsValue,
      refreshMs: this.refreshMsValue,
      refreshSource: this.refreshSource,
      budgetMs: budget,
      gpuMs: this.window.length > 0 ? percentile(this.window.map((s) => s.ms), 0.5) : null,
      recentGpuMs: this.window.slice(-DOWN_WINDOW).map((s) => s.ms),
      overBudget: this.window.slice(-DOWN_WINDOW).filter((s) => s.ms > budget).length,
      recentIntervalsMs: [...this.intervals],
      missedFrames: this.missedFrames(),
      lateFrames: this.window.slice(-DOWN_WINDOW).filter((s) => s.late).length,
      recentLatencyMs: this.window.slice(-DOWN_WINDOW).map((s) => s.latency),
      tierCostMs,
      measuring: this.measuring,
      changes: this.changeCount,
      lastChange: this.lastChangeInfo,
      settleRedraws: this.settleRedrawCount,
    };
  }
}

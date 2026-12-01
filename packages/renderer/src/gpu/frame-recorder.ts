import type {
  GpuBindGroupEntryLike,
  GpuBindGroupLayoutLike,
  GpuBindGroupLike,
  GpuCommandBufferLike,
  GpuCommandEncoderLike,
} from "./height-pass";
import type { GpuPresentationEncoderLike } from "./presentation-pass";

/**
 * One frame's shared command encoder (#phase-1 single submission).
 *
 * `GpuScenePipeline` records every executed stage of a frame into ONE
 * command encoder and submits it once. A pass that receives a recorder
 * encodes its compute/render passes into `encoder()` and does NOT submit;
 * a pass used on its own (no recorder) keeps the historical per-pass
 * encoder + submit.
 *
 * Ordering: `queue.writeBuffer` calls execute on the queue timeline at call
 * time, i.e. BEFORE the frame's single submission. That is safe because
 * every pass writes its own uniforms once per frame and no earlier stage of
 * the same frame reads them. The one exception is the limit-split chunk path
 * (`planDispatchChunks`): each chunk rewrites the pass uniform, so a chunked
 * pass calls `flush()` after encoding each chunk — the queue then orders
 * "write chunk k, submit chunk k" exactly like the historical per-chunk
 * submissions, and everything recorded before the chunk is submitted first.
 */
export interface GpuFrameRecorder {
  /** The frame's shared encoder (created lazily after each flush). */
  encoder(): GpuCommandEncoderLike & GpuPresentationEncoderLike;
  /** Submit everything recorded so far. Returns the number of submissions (0 or 1). */
  flush(): number;
}

interface RecorderDevice {
  readonly queue: { submit(commandBuffers: readonly GpuCommandBufferLike[]): void };
  createCommandEncoder(desc?: { readonly label?: string }): GpuCommandEncoderLike;
}

export class FrameCommandRecorder implements GpuFrameRecorder {
  private current: (GpuCommandEncoderLike & GpuPresentationEncoderLike) | null = null;
  /** queue submissions performed by this recorder */
  submissions = 0;

  constructor(
    private readonly device: RecorderDevice,
    private readonly label = "ukibori-frame",
  ) {}

  encoder(): GpuCommandEncoderLike & GpuPresentationEncoderLike {
    if (this.current === null) {
      // The real GPUCommandEncoder satisfies both structural mirrors.
      this.current = this.device.createCommandEncoder({ label: this.label }) as GpuCommandEncoderLike &
        GpuPresentationEncoderLike;
    }
    return this.current;
  }

  /** True when commands were recorded since the last flush. */
  get pending(): boolean {
    return this.current !== null;
  }

  flush(): number {
    if (this.current === null) return 0;
    const encoder = this.current;
    this.current = null;
    this.device.queue.submit([encoder.finish()]);
    this.submissions += 1;
    return 1;
  }

  /** Drop unsubmitted work (a failed frame never submits half a frame). */
  discard(): void {
    this.current = null;
  }
}

/**
 * Begin encoding one stage: the frame recorder's shared encoder, or a fresh
 * per-pass encoder when the pass runs on its own.
 */
export function stageEncoder<E>(
  device: { createCommandEncoder(desc?: { readonly label?: string }): E },
  recorder: GpuFrameRecorder | undefined,
  label: string,
): E {
  return recorder !== undefined ? (recorder.encoder() as unknown as E) : device.createCommandEncoder({ label });
}

/**
 * Finish one stage's encoding. Without a recorder the stage submits its own
 * encoder (historical behavior, 1 submission). With a recorder nothing is
 * submitted unless `mustFlush` (the limit-split chunk path), in which case
 * the shared encoder is flushed. Returns the submissions performed.
 */
export function endStage(
  device: { readonly queue: { submit(commandBuffers: readonly GpuCommandBufferLike[]): void } },
  recorder: GpuFrameRecorder | undefined,
  encoder: { finish(): GpuCommandBufferLike },
  mustFlush: boolean,
): number {
  if (recorder === undefined) {
    device.queue.submit([encoder.finish()]);
    return 1;
  }
  return mustFlush ? recorder.flush() : 0;
}

/**
 * Single-entry bind group cache: returns the previously created bind group
 * while the layout and every entry (binding slot, buffer identity, offset,
 * size) are unchanged, else creates a new one. Bind groups only reference
 * buffers, so a reused group observes the buffers' current contents.
 */
export class BindGroupCache {
  private layout: GpuBindGroupLayoutLike | null = null;
  private entries: readonly GpuBindGroupEntryLike[] | null = null;
  private group: GpuBindGroupLike | null = null;

  get(
    device: {
      createBindGroup(desc: {
        readonly layout: GpuBindGroupLayoutLike;
        readonly entries: readonly GpuBindGroupEntryLike[];
        readonly label?: string;
      }): GpuBindGroupLike;
    },
    desc: {
      readonly layout: GpuBindGroupLayoutLike;
      readonly entries: readonly GpuBindGroupEntryLike[];
      readonly label?: string;
    },
  ): GpuBindGroupLike {
    if (
      this.group !== null &&
      this.layout === desc.layout &&
      this.entries !== null &&
      sameEntries(this.entries, desc.entries)
    ) {
      return this.group;
    }
    const group = device.createBindGroup(desc);
    this.layout = desc.layout;
    this.entries = desc.entries.map((entry) => ({
      binding: entry.binding,
      resource: { ...entry.resource },
    }));
    this.group = group;
    return group;
  }

  clear(): void {
    this.layout = null;
    this.entries = null;
    this.group = null;
  }
}

function sameEntries(
  a: readonly GpuBindGroupEntryLike[],
  b: readonly GpuBindGroupEntryLike[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (
      x.binding !== y.binding ||
      x.resource.buffer !== y.resource.buffer ||
      (x.resource.offset ?? 0) !== (y.resource.offset ?? 0) ||
      x.resource.size !== y.resource.size
    ) {
      return false;
    }
  }
  return true;
}

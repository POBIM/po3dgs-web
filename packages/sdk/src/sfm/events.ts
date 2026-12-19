// SPDX-License-Identifier: MIT
/** Sends what the camera placement does to a listener on another thread, in few messages. */
import type { MapSnapshot, PairPass, PairRecord, PipelineEvent, PipelineStep } from "../pipeline";

/** Longest time an event waits for others to share its message. */
const BATCH_MS = 100;
/** Least time between two samples. */
const SAMPLE_MS = 250;

/** What the reporter reads of a `PomapSession` about a pair it has just taken. */
export interface PairSource {
  /** Matches, verified matches, and 1 for a valid pair. */
  pairCounts(a: number, b: number): Uint32Array;
  /** Verified matches of the pair to draw. */
  pairSample(a: number, b: number): Float32Array;
}

export type SendEvents = (events: PipelineEvent[], transfer: ArrayBuffer[]) => void;

type StepEvent = Extract<PipelineEvent, { type: "step" }>;

export class PipelineReporter {
  private readonly send: SendEvents;
  private readonly now: () => number;
  private batch: PipelineEvent[] = [];
  private transfer: ArrayBuffer[] = [];
  private timer: ReturnType<typeof setTimeout> | undefined;
  /** When the oldest event of the batch came. */
  private since = 0;
  private sampled = -Infinity;
  /** The running step as it is now. */
  private step: StepEvent | null = null;
  /** Its progress in the batch, where a later one takes its place. */
  private queued: StepEvent | null = null;

  constructor(send: SendEvents, now: () => number = () => performance.now()) {
    this.send = send;
    this.now = now;
  }

  /** Starts a step. Start and end go out at once, because the listener times the steps by them. */
  begin(step: PipelineStep, total = 0): void {
    this.step = { type: "step", step, done: 0, total, finished: false };
    this.push({ ...this.step });
    this.flush();
  }

  /** How far the running step is. Of several calls in one batch only the last is sent. */
  progress(done: number, total: number): void {
    if (!this.step || (this.step.done === done && this.step.total === total)) return;
    this.step = { ...this.step, done, total };
    if (this.queued) {
      Object.assign(this.queued, { done, total });
      this.flushWhenDue();
    } else {
      this.queued = { ...this.step };
      this.push(this.queued);
    }
  }

  end(): void {
    if (!this.step) return;
    this.push({ ...this.step, finished: true });
    this.step = null;
    this.flush();
  }

  features(photo: number, count: number, kept: number): void {
    this.push({ type: "features", photo, count, kept });
  }

  /** A pair that `source` has just taken: as a sample when it is time for one, else as numbers. */
  pair(source: PairSource, a: number, b: number, pass: PairPass): void {
    const [matches, inliers, valid] = source.pairCounts(a, b);
    const pair: PairRecord = { a, b, matches, inliers, valid: valid === 1, pass };
    const now = this.now();
    if (pair.valid && now - this.sampled >= SAMPLE_MS) {
      this.sampled = now;
      const points = source.pairSample(a, b);
      this.push({ type: "sample", pair, points }, [points]);
    } else this.push({ type: "pair", pair });
  }

  /** Goes out at once: the thread that places the cameras lets no timer run. */
  map(map: MapSnapshot): void {
    this.push({ type: "map", map }, [map.photos, map.poses, map.fov, map.points, map.colors, ...(map.k ? [map.k] : [])]);
    this.flush();
  }

  flush(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    if (this.batch.length === 0) return;
    const { batch, transfer } = this;
    this.batch = [];
    this.transfer = [];
    this.queued = null;
    this.send(batch, transfer);
  }

  /** `owned` arrays move to the listener instead of being copied. */
  private push(event: PipelineEvent, owned: ArrayBufferView[] = []): void {
    if (this.batch.length === 0) {
      this.since = this.now();
      this.timer = setTimeout(() => this.flush(), BATCH_MS);
    }
    this.batch.push(event);
    for (const array of owned) this.transfer.push(array.buffer as ArrayBuffer);
    this.flushWhenDue();
  }

  /** For work that does not let the timer run, like matching on the processor. */
  private flushWhenDue(): void {
    if (this.now() - this.since >= BATCH_MS) this.flush();
  }
}

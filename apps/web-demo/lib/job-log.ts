import type {
  CloudStats,
  GridBalanceSummary,
  MapSnapshot,
  PairRecord,
  PipelineEvent,
  PipelineStep,
  ProjectReport,
  RefinePoint,
  SplatCloud,
  StepStats,
  TrainingPoint,
} from "@po3dgs/web-sdk";
import { useCallback, useSyncExternalStore } from "react";

export interface StepTiming {
  step: PipelineStep;
  /** `performance.now()`; `ended` is null while the step runs. */
  started: number;
  ended: number | null;
  done: number;
  total: number;
}

export interface PairSample {
  /** Where the pair is in `pairs`. */
  index: number;
  /** Up to 48 verified matches as [xa, ya, xb, yb], from 0 to 1. */
  points: Float32Array;
}

const MAX_SAMPLES = 240;
const MAX_TRAINING_POINTS = 2000;
/** Changes are shown together at most this often, whatever the pipeline sends. */
const PUBLISH_MS = 120;

/**
 * Everything the running job has reported, for the processing page, the report and the projects.
 *
 * The lists grow in place, because thousands of pairs arrive in a few seconds. Components read them
 * through `useJobLog`, which renders them again once per batch; take what a component needs from the
 * end of a list instead of copying it.
 */
class JobLog {
  photos: readonly File[] = [];
  steps: StepTiming[] = [];
  /** By photo. */
  features = new Map<number, { count: number; kept: number }>();
  pairs: PairRecord[] = [];
  valid = 0;
  samples: PairSample[] = [];
  map: MapSnapshot | null = null;
  splats: SplatCloud | null = null;
  training: TrainingPoint[] = [];
  refines: RefinePoint[] = [];
  cloud: CloudStats | null = null;
  grid: GridBalanceSummary | null = null;
  /** The step at which the number of splats levelled off, as the trainer reported it. */
  saturatedAt: number | null = null;
  trainStarted: number | null = null;
  trainMs: number | null = null;

  /** Counts the published changes. */
  version = 0;
  private listeners = new Set<() => void>();
  private timer = 0;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private changed(): void {
    if (this.timer) return;
    this.timer = window.setTimeout(() => {
      this.timer = 0;
      this.version++;
      for (const listener of this.listeners) listener();
    }, PUBLISH_MS);
  }

  /** Forget the last job. */
  clear(): void {
    this.photos = [];
    this.steps = [];
    this.features = new Map();
    this.pairs = [];
    this.valid = 0;
    this.samples = [];
    this.map = null;
    this.splats = null;
    this.training = [];
    this.refines = [];
    this.cloud = null;
    this.grid = null;
    this.saturatedAt = null;
    this.trainStarted = null;
    this.trainMs = null;
    this.changed();
  }

  add = (events: PipelineEvent[]): void => {
    const now = performance.now();
    for (const event of events) {
      if (event.type === "photos") this.photos = event.photos;
      else if (event.type === "features") this.features.set(event.photo, { count: event.count, kept: event.kept });
      else if (event.type === "map") this.map = event.map;
      else if (event.type === "pair") this.addPair(event.pair);
      else if (event.type === "sample") {
        this.samples.push({ index: this.addPair(event.pair), points: event.points });
        if (this.samples.length > MAX_SAMPLES) this.samples.shift();
      } else {
        let timing = this.steps.find((s) => s.step === event.step);
        if (!timing) {
          timing = { step: event.step, started: now, ended: null, done: 0, total: 0 };
          this.steps.push(timing);
        }
        timing.done = event.done;
        timing.total = event.total;
        if (event.finished) timing.ended = now;
      }
    }
    this.changed();
  };

  private addPair(pair: PairRecord): number {
    if (pair.valid) this.valid++;
    return this.pairs.push(pair) - 1;
  }

  setSplats(splats: SplatCloud | null): void {
    this.splats = splats;
    this.changed();
  }

  trained(stats: StepStats): void {
    const now = performance.now();
    this.trainStarted ??= now;
    this.trainMs = now - this.trainStarted;
    const last = this.training.at(-1);
    const loss = Number.isFinite(stats.loss) ? stats.loss : null;
    if (!last || loss !== last.loss || stats.psnr !== last.psnr) {
      this.training.push({ step: stats.step, loss, psnr: stats.psnr, splats: stats.num_splats });
      // Thin the curve out instead of dropping its start.
      if (this.training.length > MAX_TRAINING_POINTS) this.training = this.training.filter((_, i) => i % 2 === 0);
    }
    if (stats.refine) {
      const { num_added, num_pruned, total_splats } = stats.refine;
      this.refines.push({ step: stats.step, added: num_added, pruned: num_pruned, total: total_splats });
    }
    this.cloud = stats.cloud ?? this.cloud;
    this.grid = stats.grid ?? this.grid;
    this.saturatedAt = stats.saturation?.step ?? this.saturatedAt;
    this.changed();
  }

  /** What the report page shows, in a form to save with the project. */
  report(): ProjectReport {
    const steps: ProjectReport["steps"] = {};
    for (const s of this.steps) steps[s.step] = (s.ended ?? performance.now()) - s.started;
    const cameras: number[] = [];
    const poses = this.map?.poses ?? [];
    for (let i = 0; i < poses.length; i += 7) cameras.push(poses[i], poses[i + 1], poses[i + 2]);
    return { steps, trainMs: this.trainMs, training: this.training, refines: this.refines, cameras, up: this.map?.up ?? null };
  }
}

export const jobLog = new JobLog();

/**
 * The job's log; the component renders again whenever a batch of changes has arrived, or at most
 * every `everyMs` for pages that need not follow the job closely.
 */
export function useJobLog(everyMs = 0): JobLog {
  const subscribe = useCallback(
    (listener: () => void) => {
      if (!everyMs) return jobLog.subscribe(listener);
      let timer = 0;
      const stop = jobLog.subscribe(() => {
        timer ||= window.setTimeout(() => {
          timer = 0;
          listener();
        }, everyMs);
      });
      return () => {
        window.clearTimeout(timer);
        stop();
      };
    },
    [everyMs]
  );
  useSyncExternalStore(
    subscribe,
    () => jobLog.version,
    () => 0
  );
  return jobLog;
}

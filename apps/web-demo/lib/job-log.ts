import { PIPELINE_STEPS } from "@po3dgs/web-sdk";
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

export interface PhotoMask {
  /** Black is left out, dark grey is sky, white is used; null when the whole photo is used. */
  mask: Blob | null;
  /** Shares of the photo. */
  removed: number;
  sky: number;
}

export interface PairSample {
  /** Where the pair is in `pairs`. */
  index: number;
  /** Up to 48 verified matches as [xa, ya, xb, yb], from 0 to 1. */
  points: Float32Array;
}

export type LoadingEvent = Extract<PipelineEvent, { type: "loading" }>;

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
  /** The newest photo from a video, until `photos` has them all. */
  frame: Blob | null = null;
  /** What a step waits for, as it was last heard of. */
  loading = new Map<LoadingEvent["what"], LoadingEvent>();
  /** By photo. */
  features = new Map<number, { count: number; kept: number }>();
  masks = new Map<number, PhotoMask>();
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
  private latest: ProjectReport["training"][number] | null = null;
  trainStarted: number | null = null;
  trainMs: number | null = null;

  /** Counts the jobs, so that others can forget what they kept of the last one. */
  job = 0;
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
    this.job++;
    this.photos = [];
    this.steps = [];
    this.frame = null;
    this.loading = new Map();
    this.features = new Map();
    this.masks = new Map();
    this.pairs = [];
    this.valid = 0;
    this.samples = [];
    this.map = null;
    this.splats = null;
    this.training = [];
    this.latest = null;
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
      if (event.type === "photos") {
        this.photos = event.photos;
        this.frame = null;
      } else if (event.type === "frame") this.frame = event.picture;
      else if (event.type === "loading") this.loading.set(event.what, event);
      else if (event.type === "features") this.features.set(event.photo, { count: event.count, kept: event.kept });
      else if (event.type === "mask") this.masks.set(event.photo, event);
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

  /** The sharpness as it was last measured. */
  get psnr(): number | null {
    for (let i = this.training.length - 1; i >= 0; i--) {
      if (this.training[i].psnr !== null) return this.training[i].psnr;
    }
    return null;
  }

  /** Training starts or goes on. Pauses before this do not count as training time. */
  trainingGoesOn(): void {
    this.trainStarted = performance.now() - (this.trainMs ?? 0);
  }

  trained(stats: StepStats): void {
    this.trainMs = performance.now() - (this.trainStarted ?? performance.now());
    const last = this.training.at(-1);
    const loss = Number.isFinite(stats.loss) ? stats.loss : null;
    const now = { step: stats.step, loss, psnr: stats.psnr, splats: stats.num_splats };
    this.latest = now;
    if (!last || loss !== last.loss || stats.psnr !== last.psnr) {
      this.training.push(now);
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

  /** Show a saved job: its placed cameras, and the numbers of its training when there are any. */
  load(photos: readonly File[], map: MapSnapshot, report: ProjectReport | null): void {
    this.photos = photos;
    this.map = map;
    if (report) {
      this.steps = PIPELINE_STEPS.filter((step) => report.steps[step] !== undefined).map((step) => ({
        step,
        started: 0,
        ended: report.steps[step]!,
        done: 1,
        total: 1,
      }));
      this.training = report.training;
      this.refines = report.refines;
      this.trainMs = report.trainMs;
    }
    this.changed();
  }

  /** What the report page shows, in a form to save with the project. */
  report(): ProjectReport {
    const steps: ProjectReport["steps"] = {};
    for (const s of this.steps) steps[s.step] = (s.ended ?? performance.now()) - s.started;
    const cameras: number[] = [];
    const poses = this.map?.poses ?? [];
    for (let i = 0; i < poses.length; i += 7) cameras.push(poses[i], poses[i + 1], poses[i + 2]);
    // The curve leaves out steps without a change, but a report ends with the last one.
    const { latest } = this;
    const ended = !latest || this.training.at(-1)?.step === latest.step;
    const training = ended ? this.training : [...this.training, latest];
    return { steps, trainMs: this.trainMs, training, refines: this.refines, cameras, up: this.map?.up ?? null };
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

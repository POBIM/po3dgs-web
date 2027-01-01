// SPDX-License-Identifier: MIT
/// <reference types="@webgpu/types" />
/**
 * The WASM trainer behind calls that can be sent to another thread. It runs in `trainer.worker.ts`,
 * or on the page itself where workers have no WebGPU.
 */
import initSplatWasm, { decodePhoto, initWebGpu, reclaimGpuMemoryAt, runSmokeTest, WebTrainer } from "../../pkg/splat_wasm.js";
import type { AdapterSummary, Evaluation, StepStats, TrainPlan } from "../types";
import { HANDHELD } from "../resources/device";
import { sweep } from "../resources/sweep";
import { usage } from "../resources/usage";
import { freeStorage, openPhotoFile, type PhotoFile } from "../resources/room";
import type { SplatCloud } from "../viewer/types";
import { PhotoDecoder, type PhotoFiles } from "./photos";
import type { PhotoRequest } from "./photos.worker";

/** A file of a COLMAP model. Files of the user are read here, not on the page. */
export interface ModelFile {
  data: Blob | Uint8Array;
  isText: boolean;
}

/** What the page has to know about a trainer without asking for it. */
export interface Model {
  views: Array<{ width: number; height: number }>;
  plan: TrainPlan;
  step: number;
  total: number;
  splats: number;
}

/** GPU memory in MiB that the trainer of a phone may keep for later steps. */
const HANDHELD_GPU_MIB = 256;
/** Steps between two calls of `sweep`. */
const SWEEP_STEPS = 10;
/** Safari holds the memory of destroyed buffers, too, until it looks: no more than this. */
const SWEEP_BYTES = 128 * 2 ** 20;
/** While it trains by itself, a trainer reports its steps this often. */
const BATCH_MS = 100;

/** Lets waiting messages in. Timers would wait at least 4 ms. */
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      resolve();
    };
    port2.postMessage(null);
  });
}

const bytesOf = async (data: Blob | Uint8Array) =>
  data instanceof Uint8Array ? data : new Uint8Array(await data.arrayBuffer());

export class TrainerEngine {
  private trainer: WebTrainer | null = null;
  private files: Record<"photo" | "mask", PhotoFiles> = { photo: new Map(), mask: new Map() };
  /** For the photos that memory has no room for. */
  private photoFile: Promise<PhotoFile | null> | null = null;
  /** The call that was made last: the WASM trainer can only do one thing at a time. */
  private last: Promise<unknown> = Promise.resolve();
  private stopped = false;
  /** Steps since this engine began, and the bytes that were destroyed up to the last `sweep`. */
  private steps = 0;
  private swept = 0;
  private readonly onSteps: (steps: StepStats[]) => void;
  private readonly onPhoto: (done: number, total: number) => void;

  constructor(onSteps: (steps: StepStats[]) => void, onPhoto: (done: number, total: number) => void = () => undefined) {
    this.onSteps = onSteps;
    this.onPhoto = onPhoto;
  }

  /** Load the WASM module. False when this thread finds no GPU. */
  async load(): Promise<boolean> {
    await initSplatWasm();
    if (HANDHELD) reclaimGpuMemoryAt(HANDHELD_GPU_MIB);
    return Boolean(await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null));
  }

  async adapter(): Promise<AdapterSummary> {
    return (await initWebGpu()) as AdapterSummary;
  }

  smokeTest(): Promise<void> {
    return runSmokeTest();
  }

  /** Bytes of photos that can wait outside of memory; 0 when this thread has no file for them. */
  async photoStorage(): Promise<number> {
    this.photoFile ??= openPhotoFile();
    return (await this.photoFile) ? freeStorage() : 0;
  }

  async createSynthetic(views: number, width: number, height: number, config?: string): Promise<Model> {
    return this.opened(await WebTrainer.createSynthetic(views, width, height, config));
  }

  /** Hand over a photo or mask for `createFromColmap`, one at a time so that the page never copies many at once. */
  addFile(kind: "photo" | "mask", name: string, data: Blob | Uint8Array): void {
    this.files[kind].set(name, data);
  }

  async createFromColmap(
    cameras: ModelFile,
    images: ModelFile,
    points: ModelFile,
    maxDim: number,
    photoMemory: number,
    config?: string
  ): Promise<Model> {
    this.photoFile ??= openPhotoFile();
    const photoFile = await this.photoFile;
    const { photo, mask } = this.files;
    this.files = { photo: new Map(), mask: new Map() };
    const model = await Promise.all([cameras.data, images.data, points.data].map(bytesOf));
    const decodeHere = async (r: PhotoRequest) =>
      decodePhoto(r.name, await bytesOf(r.photo), r.mask && (await bytesOf(r.mask)), r.maxDim);
    const decoder = new PhotoDecoder(photo, mask, maxDim, decodeHere, this.onPhoto);
    try {
      return this.opened(
        await WebTrainer.createFromColmap(
          model[0],
          cameras.isText,
          model[1],
          images.isText,
          model[2],
          points.isText,
          [],
          [],
          maxDim,
          config,
          [],
          [],
          photoFile ?? undefined,
          photoMemory,
          decoder.start
        )
      );
    } finally {
      decoder.dispose();
    }
  }

  private opened(trainer: WebTrainer): Model {
    this.trainer = trainer;
    return {
      views: Array.from({ length: trainer.numViews() }, (_, i) => ({
        width: trainer.viewWidth(i),
        height: trainer.viewHeight(i),
      })),
      plan: trainer.plan() as TrainPlan,
      step: trainer.stepCount(),
      total: trainer.totalSteps(),
      splats: trainer.numSplats(),
    };
  }

  /** Runs `work` once every earlier call is done. */
  private next<T>(work: (trainer: WebTrainer) => T | Promise<T>): Promise<T> {
    const run = this.last.then(() => {
      if (!this.trainer) throw new Error("There is no model to train.");
      return work(this.trainer);
    });
    this.last = run.catch(() => undefined);
    return run;
  }

  step(): Promise<StepStats> {
    const many = usage.destroyed - this.swept > SWEEP_BYTES;
    if (++this.steps % SWEEP_STEPS === 0 || many) {
      this.swept = usage.destroyed;
      sweep(many ? 16 : 2);
    }
    return this.next((t) => t.step() as Promise<StepStats>);
  }

  /** Trains by itself and reports the steps in batches. Other calls run between two steps. */
  async train(steps: number): Promise<void> {
    this.stopped = false;
    let batch: StepStats[] = [];
    let sent = performance.now();
    const send = () => {
      if (batch.length > 0) this.onSteps(batch);
      batch = [];
      sent = performance.now();
    };
    let ended = await this.next((t) => t.stepCount() >= t.totalSteps());
    try {
      for (let done = 0; done < steps && !ended && !this.stopped; done++) {
        const stats = await this.step();
        batch.push(stats);
        if (performance.now() - sent >= BATCH_MS) send();
        ended = stats.step >= stats.total;
        await nextTask();
      }
    } finally {
      send();
    }
  }

  /** Ends `train` after the step it is at. */
  stop(): void {
    this.stopped = true;
  }

  evaluate(): Promise<Evaluation> {
    return this.next((t) => t.evaluate() as Promise<Evaluation>);
  }

  photo(view: number): Promise<Uint8Array> {
    return this.next((t) => t.viewGroundTruthRgba(view));
  }

  renderView(view: number): Promise<Uint8Array> {
    return this.next((t) => t.renderViewRgba(view));
  }

  renderOrbit(yaw: number, pitch: number, radius: number, width: number, height: number): Promise<Uint8Array> {
    return this.next((t) => t.renderOrbitRgba(yaw, pitch, radius, width, height));
  }

  async splatCloud(): Promise<SplatCloud | null> {
    // The trainer copies the splats on the GPU at once, so the next step does not wait for the bytes:
    // inside an object, their promise does not hold up the queue.
    const { step, bytes } = await this.next((t: WebTrainer & { splatCloud?: () => Promise<Uint8Array> }) => ({
      step: t.stepCount(),
      bytes: t.splatCloud?.(),
    }));
    const data = await bytes;
    return data ? { count: data.length / 32, step, data } : null;
  }

  exportPly(): Promise<Uint8Array> {
    return this.next((t) => t.exportPly());
  }

  dispose(): void {
    this.stopped = true;
    void this.next((t) => {
      this.trainer = null;
      t.free();
    }).catch(() => undefined);
  }
}

/** The calls a link can send. */
export type TrainerCall = Exclude<keyof TrainerEngine, "dispose">;
export type CallArgs<K extends TrainerCall> = Parameters<TrainerEngine[K]>;
export type CallResult<K extends TrainerCall> = Awaited<ReturnType<TrainerEngine[K]>>;

export interface CallMessage<K extends TrainerCall = TrainerCall> {
  id: number;
  call: K;
  args: CallArgs<K>;
}

export type TrainerMessage =
  | { id: number; result: unknown }
  | { id: number; error: unknown }
  | { steps: StepStats[] }
  | { photos: { done: number; total: number } };

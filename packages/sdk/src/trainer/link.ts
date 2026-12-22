// SPDX-License-Identifier: MIT
/** How the page reaches a trainer: in a worker, or on the page where workers have no WebGPU. */
import { workerName } from "../resources/names";
import { sweepAfterTrainer } from "../resources/room";
import type { StepStats } from "../types";
import type { CallArgs, CallMessage, CallResult, TrainerCall, TrainerMessage } from "./engine";

export interface TrainerLink {
  /** Buffers in `transfer` move to the trainer; the caller loses them. */
  call<K extends TrainerCall>(call: K, args: CallArgs<K>, transfer?: Transferable[]): Promise<CallResult<K>>;
  /** Receives the steps of the `train` call. */
  onSteps: ((steps: StepStats[]) => void) | null;
  /** Hears of every photo that `createFromColmap` has loaded. */
  onPhoto: ((done: number, total: number) => void) | null;
  /** Frees the model with all its memory. Calls that still run fail with `reason`. */
  close(reason?: unknown): void;
}

/** The worker did not even start, e.g. because the site does not allow workers. */
class NoWorkerError extends Error {}

const disposed = () => new Error("The trainer was disposed.");

class WorkerLink implements TrainerLink {
  onSteps: TrainerLink["onSteps"] = null;
  onPhoto: TrainerLink["onPhoto"] = null;
  private readonly worker: Worker;
  private readonly waiting = new Map<number, { resolve: (value: never) => void; reject: (reason: unknown) => void }>();
  private calls = 0;
  private started = false;
  private closed: { reason: unknown } | null = null;

  constructor() {
    this.worker = new Worker(new URL("./trainer.worker.ts", import.meta.url), {
      type: "module",
      name: workerName("trainer"),
    });
    this.worker.onmessage = ({ data }: MessageEvent<TrainerMessage>) => {
      this.started = true;
      if ("steps" in data) return this.onSteps?.(data.steps);
      if ("photos" in data) return this.onPhoto?.(data.photos.done, data.photos.total);
      const call = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      if ("error" in data) call?.reject(data.error);
      else call?.resolve(data.result as never);
    };
    // A crash of the trainer does not answer the call it happened in.
    this.worker.onerror = ({ message }) =>
      this.fail(this.started ? new Error(message || "The training worker stopped.") : new NoWorkerError(message));
  }

  private fail(reason: unknown): void {
    for (const { reject } of this.waiting.values()) reject(reason);
    this.waiting.clear();
  }

  call<K extends TrainerCall>(call: K, args: CallArgs<K>, transfer: Transferable[] = []): Promise<CallResult<K>> {
    return new Promise((resolve, reject) => {
      if (this.closed) return reject(this.closed.reason);
      const id = ++this.calls;
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ id, call, args } satisfies CallMessage<K>, transfer);
    });
  }

  close(reason: unknown = disposed()): void {
    // WASM memory never shrinks, so only the end of the thread gives all of it back.
    this.worker.terminate();
    this.closed ??= { reason };
    this.fail(reason);
    void sweepAfterTrainer();
  }
}

async function pageLink(): Promise<TrainerLink> {
  const { TrainerEngine } = await import("./engine");
  const engine = new TrainerEngine(
    (steps) => link.onSteps?.(steps),
    (done, total) => link.onPhoto?.(done, total)
  );
  let closed: { reason: unknown } | null = null;
  const check = () => {
    if (closed) throw closed.reason;
  };
  const link: TrainerLink = {
    onSteps: null,
    onPhoto: null,
    async call(call, args) {
      check();
      const result = await (engine[call] as (...args: unknown[]) => unknown).apply(engine, args);
      check();
      return result as never;
    },
    close(reason = disposed()) {
      if (closed) return;
      closed = { reason };
      engine.dispose();
    },
  };
  await link.call("load", []);
  return link;
}

/** Off once a worker turned out to have no WebGPU. */
let useWorkers = typeof Worker !== "undefined";

async function connect(): Promise<TrainerLink> {
  if (useWorkers) {
    let link: WorkerLink | null = null;
    try {
      link = new WorkerLink();
      if (await link.call("load", [])) return link;
    } catch (err) {
      link?.close();
      if (link && !(err instanceof NoWorkerError)) throw err;
    }
    link?.close();
    useWorkers = false;
  }
  return pageLink();
}

/** A link made ahead of its use; the next trainer takes it over. */
let spare: Promise<TrainerLink> | null = null;

/** Get a trainer ready to be filled with photos. */
export function prepareLink(): Promise<TrainerLink> {
  if (!spare) {
    const link = connect();
    spare = link;
    link.catch(() => {
      if (spare === link) spare = null;
    });
  }
  return spare;
}

/** A link of the caller's own, to close in the end. */
export function takeLink(): Promise<TrainerLink> {
  const link = prepareLink();
  spare = null;
  return link;
}

/** Use a link for a moment and keep it for the next trainer. */
export async function borrowLink<T>(work: (link: TrainerLink) => Promise<T>): Promise<T> {
  const link = await takeLink();
  try {
    const result = await work(link);
    if (spare) link.close();
    else spare = Promise.resolve(link);
    return result;
  } catch (err) {
    link.close();
    throw err;
  }
}

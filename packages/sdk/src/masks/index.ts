// SPDX-License-Identifier: Apache-2.0
/** Finds people, vehicles, animals and the sky in photos, so that cameras and model leave them out. */
import { workerName } from "../resources/names";
import { WorkerPool, photoWorkers } from "../resources/pool";
import type { MaskRequest, MaskResponse } from "./mask.worker";
import { clean, pixelsOf, type CleanAnswer, type CleanRequest, type MaskedPhoto, type NetworkInput, type OpenPhoto } from "./photo";
import { MaskUnsupportedError, type Findings, type MaskTargets } from "./types";

export { decodeMask, encodeMask, featuresOutsideMask, maskToPixels, pixelsToMask, resizeMask } from "./apply";
export type { MaskedPhoto } from "./photo";
export { KEEP_THRESHOLD, MASK_IGNORE, MASK_KEEP, MASK_SKY, MaskUnsupportedError } from "./types";
export type { MaskStats, MaskTargets, PhotoMask } from "./types";

export interface MaskOptions {
  /** Folder that serves `manifest.json` and the model file it names (tools/masks/convert.py). */
  modelUrl: string;
  targets: MaskTargets;
  /** Folder that serves onnxruntime-web's .wasm file; by default the bundler's copy is used. */
  wasmUrl?: string;
  /** Longest side of a mask in pixels (default 1920). Larger photos get a smaller mask. */
  maxDim?: number;
  signal?: AbortSignal;
  /** Bytes of the model download; a cached file counts at once. */
  onProgress?: (loadedBytes: number, totalBytes: number) => void;
}

interface Look {
  found: Findings;
  networkMs: number;
}

interface Waiting {
  resolve(result: Look): void;
  reject(reason: unknown): void;
}

/**
 * Makes masks. The network runs in a worker of its own. What the processor has to do for a photo
 * takes longer than that, so several others share it. `dispose` ends them all and frees their memory.
 */
export class MaskMaker {
  /**
   * How many calls of `mask` should overlap: then every worker has a photo, the graphics card has
   * one, and the next is ready for it. More would only take memory, about 17 MB each.
   */
  readonly overlap: number;
  private readonly network: Worker;
  private readonly targets: MaskTargets;
  private readonly maxDim: number;
  private readonly waiting = new Map<number, Waiting>();
  private next = 0;
  private readonly cleaners: WorkerPool<CleanRequest, CleanAnswer>;
  /** Fails when this maker ends. */
  private readonly ended: Promise<never>;
  private fail!: (reason: unknown) => void;

  private constructor(network: Worker, targets: MaskTargets, maxDim: number, photos: number) {
    this.network = network;
    this.targets = targets;
    this.maxDim = maxDim;
    const count = photoWorkers(photos);
    this.overlap = count + 2;
    this.cleaners = new WorkerPool(count, () => new Worker(new URL("./clean.worker.ts", import.meta.url), { type: "module", name: workerName("masks") }));
    this.ended = new Promise((_, reject) => (this.fail = reject));
    this.ended.catch(() => undefined);
  }

  /**
   * Throws `MaskUnsupportedError` when this browser or graphics card cannot run the network.
   * `photos` is how many there will be: for a few it starts fewer workers.
   */
  static create({ modelUrl, targets, wasmUrl, maxDim = 1920, signal, onProgress }: MaskOptions, photos = Infinity): Promise<MaskMaker> {
    return new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const network = new Worker(new URL("./mask.worker.ts", import.meta.url), { type: "module", name: workerName("masks") });
      const maker = new MaskMaker(network, targets, maxDim, photos);
      const fail = (reason: unknown) => {
        maker.end(reason);
        reject(reason);
      };
      signal?.addEventListener("abort", () => fail(signal.reason), { once: true });
      network.onerror = (event) => fail(new Error(event.message || "The mask worker stopped"));
      network.onmessage = ({ data }: MessageEvent<MaskResponse>) => {
        if (data.type === "progress") return onProgress?.(data.loadedBytes, data.totalBytes);
        if (data.type === "ready") return resolve(maker);
        const error = data.type === "error" ? new (data.unsupported ? MaskUnsupportedError : Error)(data.message) : null;
        if (data.id === undefined) return fail(error);
        const waiting = maker.waiting.get(data.id);
        maker.waiting.delete(data.id);
        if (data.type === "found") waiting?.resolve(data);
        else waiting?.reject(error);
      };
      network.postMessage({ start: { modelUrl: new URL(modelUrl, globalThis.location?.href).href, wasmUrl } } satisfies MaskRequest);
    });
  }

  /** The mask of one photo. `overlap` is how many to ask for at once. */
  mask(photo: Blob): Promise<MaskedPhoto> {
    return Promise.race([this.make(photo), this.ended]);
  }

  private async make(file: Blob): Promise<MaskedPhoto> {
    const { targets, maxDim } = this;
    // Where the workers do not start, this thread does their work.
    const open = async () => {
      const request = { file, maxDim };
      return this.checked((await this.cleaners.ask(request)) ?? (await clean(request)), "open");
    };
    const { open: photo, input } = await open();
    const { found, networkMs } = await this.look(input);
    const finish = (photo: OpenPhoto) => ({ open: photo, found, targets, networkMs });
    // A worker that crashed took the photo with it.
    const answer = (await this.cleaners.ask(finish(photo), pixelsOf(photo))) ?? (await clean(finish((await open()).open)));
    return this.checked(answer, "masked").masked;
  }

  private checked<K extends "open" | "masked">(answer: CleanAnswer, kind: K): Extract<CleanAnswer, Record<K, unknown>> {
    if ("error" in answer) throw answer.error;
    if (!(kind in answer)) throw new Error("A mask worker gave the wrong answer.");
    return answer as Extract<CleanAnswer, Record<K, unknown>>;
  }

  private look(input: NetworkInput): Promise<Look> {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.network.postMessage({ look: { id, input } } satisfies MaskRequest, [input.planes.buffer]);
    });
  }

  dispose(): void {
    this.end(new Error("The mask maker was disposed."));
  }

  private end(reason: unknown): void {
    this.fail(reason);
    this.network.terminate();
    this.cleaners.dispose();
    this.waiting.clear();
  }
}

/**
 * The masks of all photos, in their order. Frees the graphics card again when it is done, has
 * failed or was stopped, so that the features can be found next.
 */
export async function makeMasks(
  photos: readonly Blob[],
  options: MaskOptions & { onPhoto?: (index: number, result: MaskedPhoto) => void }
): Promise<MaskedPhoto[]> {
  const maker = await MaskMaker.create(options, photos.length);
  try {
    const results: MaskedPhoto[] = new Array(photos.length);
    let next = 0;
    const work = async () => {
      while (next < photos.length) {
        const index = next++;
        results[index] = await maker.mask(photos[index]);
        options.onPhoto?.(index, results[index]);
      }
    };
    await Promise.all(Array.from({ length: maker.overlap }, work));
    return results;
  } finally {
    maker.dispose();
  }
}

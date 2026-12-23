// SPDX-License-Identifier: Apache-2.0
/** Finds people, vehicles, animals and the sky in photos, so that cameras and model leave them out. */
import { workerName } from "../resources/names";
import type { MaskedPhoto, MaskRequest, MaskResponse } from "./mask.worker";
import { MaskUnsupportedError, type MaskTargets } from "./types";

export { decodeMask, encodeMask, featuresOutsideMask, maskToPixels, pixelsToMask, resizeMask } from "./apply";
export type { MaskedPhoto } from "./mask.worker";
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

interface Waiting {
  resolve(result: MaskedPhoto): void;
  reject(reason: unknown): void;
}

/** Makes masks in a worker of its own, which `dispose` ends together with all its memory. */
export class MaskMaker {
  private readonly waiting = new Map<number, Waiting>();
  private next = 0;
  private ended: unknown = null;
  private readonly worker: Worker;

  private constructor(worker: Worker) {
    this.worker = worker;
  }

  /** Throws `MaskUnsupportedError` when this browser or graphics card cannot run the network. */
  static create({ modelUrl, targets, wasmUrl, maxDim = 1920, signal, onProgress }: MaskOptions): Promise<MaskMaker> {
    return new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const worker = new Worker(new URL("./mask.worker.ts", import.meta.url), { type: "module", name: workerName("masks") });
      const maker = new MaskMaker(worker);
      const fail = (reason: unknown) => {
        maker.end(reason);
        reject(reason);
      };
      signal?.addEventListener("abort", () => fail(signal.reason), { once: true });
      worker.onerror = (event) => fail(new Error(event.message || "The mask worker stopped"));
      worker.onmessage = ({ data }: MessageEvent<MaskResponse>) => {
        if (data.type === "progress") return onProgress?.(data.loadedBytes, data.totalBytes);
        if (data.type === "ready") return resolve(maker);
        const error = data.type === "error" ? new (data.unsupported ? MaskUnsupportedError : Error)(data.message) : null;
        if (data.id === undefined) return fail(error);
        const waiting = maker.waiting.get(data.id);
        maker.waiting.delete(data.id);
        if (data.type === "masked") waiting?.resolve(data.result);
        else waiting?.reject(error);
      };
      const start = { modelUrl: new URL(modelUrl, globalThis.location?.href).href, wasmUrl, targets, maxDim };
      worker.postMessage({ start } satisfies MaskRequest);
    });
  }

  /**
   * The mask of one photo. Let two calls overlap and no more: one photo is then prepared and
   * cleaned while the graphics card works on the other, and only two are in memory.
   */
  mask(photo: Blob): Promise<MaskedPhoto> {
    if (this.ended) return Promise.reject(this.ended);
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ photo: { id, file: photo } } satisfies MaskRequest);
    });
  }

  dispose(): void {
    this.end(new Error("The mask maker was disposed."));
  }

  private end(reason: unknown): void {
    this.ended ??= reason;
    this.worker.terminate();
    for (const { reject } of this.waiting.values()) reject(reason);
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
  const maker = await MaskMaker.create(options);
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
    await Promise.all([work(), work()]);
    return results;
  } finally {
    maker.dispose();
  }
}

// SPDX-License-Identifier: MIT
import type { PipelineListener } from "../pipeline";
import type { SfmReconstruction } from "../types";
import type { SfmOutput, SfmPhoto } from "./reconstruct";
import type { SfmRequest, SfmResponse } from "./sfm.worker";
import { workerName } from "../resources/names";

const PHOTO = /\.(jpe?g|png|webp)$/i;

export interface SfmOptions {
  /** Folder with the LoMa models (`manifest.json` and the files it names); without it SIFT is used. */
  lomaModelUrl?: string;
  /**
   * Features per photo for the points added after the cameras are placed (default 16384, as in the
   * desktop app; at most 32768). More points give a better model. 0 leaves the step out.
   */
  denseFeatures?: number;
  /** Long edge of the straightened photos the result holds (default 1920). */
  photoMaxDim?: number;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  /** What each step does. Nothing is prepared for it when it is left out. */
  onEvents?: PipelineListener;
}

function runWorker(request: SfmRequest, { signal, onProgress, onEvents }: SfmOptions): Promise<SfmOutput> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const worker = new Worker(new URL("./sfm.worker.ts", import.meta.url), { type: "module", name: workerName("mapper") });
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      worker.terminate();
      act();
    };
    const abort = () => settle(() => reject(signal?.reason));
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (err) => settle(() => reject(new Error(err.message || "The camera worker stopped")));
    worker.onmessage = ({ data }: MessageEvent<SfmResponse>) => {
      if (data.type === "progress") onProgress?.(data.stage, data.progress);
      else if (data.type === "events") onEvents?.(data.events);
      else if (data.type === "result") settle(() => resolve(data.output));
      else settle(() => reject(new Error(data.message)));
    };
    worker.postMessage(request);
  });
}

/**
 * Find where each photo (JPG, PNG or WebP) was taken from, in a worker of its own. The photos in
 * the result are straightened copies of those that found a place, ready for training.
 */
export async function reconstructFromPhotoFiles(
  files: FileList | File[],
  options: SfmOptions = {}
): Promise<SfmReconstruction> {
  const chosen = Array.from(files)
    .filter((f) => PHOTO.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const photos: SfmPhoto[] = chosen.map((file) => ({ name: file.name, file }));
  if (photos.length < 3) {
    throw new Error("Choose at least 3 photos (JPG, PNG or WebP) that overlap.");
  }
  options.signal?.throwIfAborted();
  options.onEvents?.([{ type: "photos", photos: chosen }]);
  const { photos: straight, ...model } = await runWorker(
    {
      photos,
      photoMaxDim: options.photoMaxDim ?? 1920,
      lomaModelUrl: options.lomaModelUrl,
      denseFeatures: options.denseFeatures ?? 16384,
      events: options.onEvents !== undefined,
    },
    options
  );
  const bytes = async (blob: Blob) => new Uint8Array(await blob.arrayBuffer());
  const masked = straight.filter((p) => p.mask);
  return {
    ...model,
    imageNames: straight.map((p) => p.name),
    imageBlobs: await Promise.all(straight.map((p) => bytes(p.file))),
    maskNames: masked.map((p) => p.name),
    maskBlobs: await Promise.all(masked.map((p) => bytes(p.mask!))),
  };
}

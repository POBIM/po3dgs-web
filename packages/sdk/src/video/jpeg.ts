// SPDX-License-Identifier: MIT
import { workerName } from "../resources/names";
import type { JpegRequest, JpegResponse } from "./jpeg.worker";

const MOST_WRITERS = 4;

/** Writes several JPEG files at a time, each in a thread of its own. */
export class JpegWriters {
  /** How many pictures are worth handing over at once: one for each thread, and one that waits. */
  readonly room: number;
  private readonly workers: Worker[];
  private readonly last: Promise<unknown>[];
  private turn = 0;

  constructor(cores = navigator.hardwareConcurrency || 4) {
    const count = Math.max(1, Math.min(MOST_WRITERS, Math.floor(cores / 2)));
    this.room = count + 1;
    this.workers = Array.from({ length: count }, () => new Worker(new URL("./jpeg.worker.ts", import.meta.url), { type: "module", name: workerName("jpeg") }));
    this.last = this.workers.map(() => Promise.resolve());
  }

  /** Takes the picture over. */
  write(picture: ImageBitmap, quality: number): Promise<Blob> {
    const at = this.turn++ % this.workers.length;
    const worker = this.workers[at];
    const file = this.last[at].then(
      () =>
        new Promise<Blob>((resolve, reject) => {
          worker.onerror = (err) => reject(new Error(err.message || "The JPEG worker stopped"));
          worker.onmessage = ({ data }: MessageEvent<JpegResponse>) => ("file" in data ? resolve(data.file) : reject(new Error(data.message)));
          worker.postMessage({ picture, quality } satisfies JpegRequest, [picture]);
        })
    );
    this.last[at] = file.catch(() => undefined);
    return file;
  }

  close(): void {
    for (const worker of this.workers) worker.terminate();
  }
}

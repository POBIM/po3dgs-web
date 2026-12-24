// SPDX-License-Identifier: MIT
/** Decodes the training photos on several cores: one core takes about a quarter of a second for each. */
import type { TrainingPhoto } from "../../pkg/splat_wasm.js";
import { workerName } from "../resources/names";
import { WorkerPool, photoWorkers } from "../resources/pool";
import type { PhotoRequest, PhotoResponse } from "./photos.worker";

export type PhotoFiles = Map<string, Blob | Uint8Array>;
/** Decodes one photo in this thread. */
export type DecodeHere = (request: PhotoRequest) => Promise<TrainingPhoto>;

/** The file by that name, or by the name without its folders. */
const find = (files: PhotoFiles, name: string) => files.get(name) ?? files.get(name.slice(name.lastIndexOf("/") + 1));

export class PhotoDecoder {
  private workers: WorkerPool<PhotoRequest, PhotoResponse> | null = null;
  private readonly photos: PhotoFiles;
  private readonly masks: PhotoFiles;
  private readonly maxDim: number;
  private readonly decodeHere: DecodeHere;
  private readonly onPhoto: (done: number, total: number) => void;

  constructor(photos: PhotoFiles, masks: PhotoFiles, maxDim: number, decodeHere: DecodeHere, onPhoto: (done: number, total: number) => void) {
    this.photos = photos;
    this.masks = masks;
    this.maxDim = maxDim;
    this.decodeHere = decodeHere;
    this.onPhoto = onPhoto;
  }

  /** What `WebTrainer.createFromColmap` takes as its decoder: gives the photos in the order of `names`. */
  readonly start = (names: string[]): (() => Promise<TrainingPhoto | undefined>) => {
    const count = photoWorkers(names.length);
    const make = () => new Worker(new URL("./photos.worker.ts", import.meta.url), { type: "module", name: workerName("photos") });
    const workers = (this.workers = new WorkerPool(count, make));
    // A few more than there are workers, so that none has to wait while the trainer stores a photo.
    const ahead: Promise<TrainingPhoto | undefined>[] = [];
    let asked = 0;
    let given = 0;
    const fill = () => {
      while (ahead.length < count + 2 && asked < names.length) {
        const task = this.decode(workers, names[asked++]);
        task.catch(() => undefined);
        ahead.push(task);
      }
    };
    fill();
    return async () => {
      const photo = await ahead.shift();
      fill();
      this.onPhoto(++given, names.length);
      return photo;
    };
  };

  private async decode(workers: WorkerPool<PhotoRequest, PhotoResponse>, name: string): Promise<TrainingPhoto | undefined> {
    const photo = find(this.photos, name);
    if (!photo) return undefined;
    const request: PhotoRequest = { name, photo, mask: find(this.masks, name), maxDim: this.maxDim };
    const answer = await workers.ask(request);
    if (!answer) return this.decodeHere(request);
    if ("error" in answer) throw answer.error;
    return answer.photo;
  }

  dispose(): void {
    this.workers?.dispose();
  }
}

// SPDX-License-Identifier: MIT
/** Decodes the training photos on several cores: one core takes about a quarter of a second for each. */
import type { TrainingPhoto } from "../../pkg/splat_wasm.js";
import { workerName } from "../resources/names";
import type { PhotoRequest, PhotoResponse } from "./photos.worker";

export type PhotoFiles = Map<string, Blob | Uint8Array>;
/** Decodes one photo in this thread. */
export type DecodeHere = (request: PhotoRequest) => Promise<TrainingPhoto>;

/** Each worker holds a photo in full size, and phones have little memory for that. */
function workerCount(photos: number): number {
  const { hardwareConcurrency = 2, deviceMemory = 4 } = navigator as Navigator & { deviceMemory?: number };
  return Math.max(1, Math.min(photos, hardwareConcurrency - 1, deviceMemory, 8));
}

/** The file by that name, or by the name without its folders. */
const find = (files: PhotoFiles, name: string) => files.get(name) ?? files.get(name.slice(name.lastIndexOf("/") + 1));

export class PhotoDecoder {
  private readonly idle: Worker[] = [];
  private readonly all: Worker[] = [];
  private readonly waiting: Array<(worker: Worker | null) => void> = [];
  private broken = typeof Worker === "undefined";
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
    const count = workerCount(names.length);
    for (let i = 0; i < count && !this.broken; i++) this.add();
    // A few more than there are workers, so that none has to wait while the trainer stores a photo.
    const ahead: Promise<TrainingPhoto | undefined>[] = [];
    let asked = 0;
    let given = 0;
    const fill = () => {
      while (ahead.length < count + 2 && asked < names.length) {
        const task = this.decode(names[asked++]);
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

  private add(): void {
    try {
      const worker = new Worker(new URL("./photos.worker.ts", import.meta.url), { type: "module", name: workerName("photos") });
      this.all.push(worker);
      this.idle.push(worker);
    } catch {
      this.broken = true;
    }
  }

  private async decode(name: string): Promise<TrainingPhoto | undefined> {
    const photo = find(this.photos, name);
    if (!photo) return undefined;
    const request: PhotoRequest = { name, photo, mask: find(this.masks, name), maxDim: this.maxDim };
    const worker = this.broken ? null : this.idle.pop() ?? (await new Promise<Worker | null>((resolve) => this.waiting.push(resolve)));
    const answer = worker && (await this.ask(worker, request));
    if (!answer) return this.decodeHere(request);
    if ("error" in answer) throw answer.error;
    return answer.photo;
  }

  /** Null when the worker did not start or crashed; from then on this thread does the work. */
  private ask(worker: Worker, request: PhotoRequest): Promise<PhotoResponse | null> {
    return new Promise((resolve) => {
      worker.onmessage = ({ data }: MessageEvent<PhotoResponse>) => {
        const next = this.waiting.shift();
        if (next) next(worker);
        else this.idle.push(worker);
        resolve(data);
      };
      worker.onerror = () => {
        this.broken = true;
        for (const next of this.waiting.splice(0)) next(null);
        resolve(null);
      };
      worker.postMessage(request);
    });
  }

  dispose(): void {
    for (const worker of this.all) worker.terminate();
  }
}

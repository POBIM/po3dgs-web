// SPDX-License-Identifier: MIT
import { HANDHELD } from "./device";

/** How many workers to have for photos: each holds one in full size, and phones have little memory for that. */
export function photoWorkers(photos: number): number {
  const { hardwareConcurrency = 2, deviceMemory = 4 } = navigator as Navigator & { deviceMemory?: number };
  return Math.max(1, Math.min(photos, hardwareConcurrency - 1, deviceMemory, HANDHELD ? 2 : 8));
}

/** A few workers that answer every message with one of their own. A request goes to the next one that is free. */
export class WorkerPool<Request, Answer> {
  private readonly idle: Worker[] = [];
  private readonly all: Worker[] = [];
  private readonly waiting: Array<(worker: Worker | null) => void> = [];
  private broken = typeof Worker === "undefined";

  constructor(count: number, make: () => Worker) {
    for (let i = 0; i < count && !this.broken; i++) {
      try {
        this.all.push(make());
      } catch {
        this.broken = true;
      }
    }
    this.idle.push(...this.all);
  }

  /**
   * Null when a worker did not start or crashed; from then on the caller has to do the work.
   * `transfer` goes to the worker, and with it when it crashes.
   */
  async ask(request: Request, transfer: Transferable[] = []): Promise<Answer | null> {
    const worker = this.broken ? null : this.idle.pop() ?? (await new Promise<Worker | null>((resolve) => this.waiting.push(resolve)));
    if (!worker) return null;
    return new Promise((resolve) => {
      worker.onmessage = ({ data }: MessageEvent<Answer>) => {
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
      worker.postMessage(request, transfer);
    });
  }

  dispose(): void {
    for (const worker of this.all) worker.terminate();
  }
}

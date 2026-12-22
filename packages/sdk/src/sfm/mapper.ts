// SPDX-License-Identifier: MIT
/**
 * The mapper, with threads where the page allows them. They need memory that workers share, which
 * browsers give to cross-origin isolated pages only. Both builds make the same cameras and points.
 */
import initSingle, * as single from "../../pkg-pomap/pomap_wasm.js";
import initThreaded, * as threaded from "../../pkg-pomap-threads/pomap_wasm.js";

type Mapper = typeof single;

/** What a thread needs to start. */
export interface ThreadStart {
  module: WebAssembly.Module;
  memory: WebAssembly.Memory;
  /** Name of the `BroadcastChannel` that hears of its end. */
  alarm: string;
}
export type ThreadAnswer = "ready" | { problem: string };

/** More of them take memory and hardly any time off: some steps only run on one. */
const MAX_THREADS = 8;

/** Threads that compute, besides the one that asks them and waits. */
function threadCount(): number {
  if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === "undefined") return 0;
  const count = Math.min(MAX_THREADS, (navigator.hardwareConcurrency || 1) - 1);
  return count > 1 ? count : 0;
}

let chosen: Mapper = single;

/** The build that `loadMapper` has set up. */
export const mapper = (): Mapper => chosen;

async function startThreads(count: number, alarm: string): Promise<void> {
  await initThreaded();
  const [module, memory] = threaded.threadSetup() as [WebAssembly.Module, WebAssembly.Memory];
  const workers: Worker[] = [];
  try {
    const ready = Array.from({ length: count }, () => {
      const worker = new Worker(new URL("./thread.worker.ts", import.meta.url), { type: "module" });
      workers.push(worker);
      return new Promise<void>((resolve, reject) => {
        worker.onerror = (err) => reject(new Error(err.message || "A thread did not start"));
        worker.onmessage = ({ data }: MessageEvent<ThreadAnswer>) => (data === "ready" ? resolve() : reject(new Error(data.problem)));
        worker.postMessage({ module, memory, alarm } satisfies ThreadStart);
      });
    });
    await Promise.all(ready);
    threaded.startThreads(count);
  } catch (err) {
    workers.forEach((worker) => worker.terminate());
    throw err;
  }
}

/** `alarm` names the `BroadcastChannel` that hears of a thread that failed; this one waits for it. */
export async function loadMapper(alarm: string): Promise<void> {
  const count = threadCount();
  if (count > 0) {
    try {
      await startThreads(count, alarm);
      chosen = threaded as unknown as Mapper;
      return;
    } catch (err) {
      console.warn("The mapper runs on one thread:", err);
    }
  }
  await initSingle();
  chosen = single;
}

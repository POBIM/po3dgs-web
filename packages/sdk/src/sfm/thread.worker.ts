// SPDX-License-Identifier: MIT
/** One of the threads of the mapper, see `mapper.ts`. */
import initThreaded, { runThread } from "../../pkg-pomap-threads/pomap_wasm.js";
import type { ThreadAnswer, ThreadStart } from "./mapper";

const answer = (message: ThreadAnswer) => self.postMessage(message);
const text = (err: unknown) => (err instanceof Error ? err.message : String(err));

self.onmessage = async ({ data }: MessageEvent<ThreadStart>) => {
  try {
    await initThreaded({ module_or_path: data.module, memory: data.memory });
  } catch (err) {
    answer({ problem: text(err) });
    return;
  }
  answer("ready");
  try {
    runThread();
  } catch (err) {
    // The worker that started this one waits for its part of the work and hears nothing, but the
    // page does.
    new BroadcastChannel(data.alarm).postMessage(text(err));
  }
};

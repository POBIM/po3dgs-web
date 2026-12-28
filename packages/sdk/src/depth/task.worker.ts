// SPDX-License-Identifier: Apache-2.0
/** Does the work for single photos and views, see `tasks.ts`. */
import "../resources/probe";
import { memoryOf, type Task, type TaskAnswer, work } from "./tasks";

self.onmessage = async ({ data }: MessageEvent<Task>) => {
  try {
    const done = await work(data);
    self.postMessage({ done } satisfies TaskAnswer, { transfer: memoryOf(done) });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) } satisfies TaskAnswer);
  }
};

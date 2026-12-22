// SPDX-License-Identifier: MIT
/** Trains in a thread of its own, so that the page stays smooth. */
import "../resources/probe";
import { TrainerEngine, type CallMessage, type TrainerMessage } from "./engine";

const post = (message: TrainerMessage, transfer: Transferable[] = []) => self.postMessage(message, { transfer });

const engine = new TrainerEngine(
  (steps) => post({ steps }),
  (done, total) => post({ photos: { done, total } })
);

/** Pictures, models and splats are arrays of their own, so they move to the page instead of being copied. */
function buffersOf(result: unknown): Transferable[] {
  const data = result instanceof Uint8Array ? result : (result as { data?: unknown } | null | undefined)?.data;
  return data instanceof Uint8Array ? [data.buffer] : [];
}

self.onmessage = async ({ data: { id, call, args } }: MessageEvent<CallMessage>) => {
  try {
    const result = await (engine[call] as (...args: unknown[]) => unknown).apply(engine, args);
    post({ id, result }, buffersOf(result));
  } catch (error) {
    try {
      post({ id, error });
    } catch {
      // Not every thrown value can be sent.
      post({ id, error: String(error) });
    }
  }
};

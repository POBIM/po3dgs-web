// SPDX-License-Identifier: MIT
/** Puts together what the app's threads say about themselves. */
import type { ResourceSample } from "./types";
import type { ThreadUsage } from "./usage";

/** A thread as the last samples saw it. */
export class Thread {
  usage: ThreadUsage;
  /** Samples in a row without an answer. */
  silent = 0;
  /** Busy share of one core; null until two readings are in. */
  share: number | null = null;
  private seen: ThreadUsage["taps"];

  constructor(usage: ThreadUsage) {
    this.usage = usage;
    // The clock has run since the thread started, so its first reading counts, too.
    this.seen = usage.taps && { all: 0, busy: 0 };
  }

  /** Work out the share since the last sample. */
  update(): void {
    const { taps } = this.usage;
    if (!taps || !this.seen) this.share = null;
    // A thread that has not come back to its messages for two samples was at work all the time.
    else if (this.silent > 1) this.share = 1;
    else if (taps.all > this.seen.all) {
      this.share = (taps.busy - this.seen.busy) / (taps.all - this.seen.all);
      this.seen = taps;
    }
  }
}

/** Total length of the spans within `from`..`to`, where they overlap counted once. */
export function covered(spans: Array<[number, number]>, from: number, to: number): number {
  let total = 0;
  let end = from;
  for (const [start, stop] of [...spans].sort((a, b) => a[0] - b[0])) {
    const until = Math.min(stop, to);
    if (until <= end) continue;
    total += until - Math.max(start, end);
    end = until;
  }
  return total;
}

export function makeSample(
  threads: Thread[],
  /** Time of the last sample and of this one; null when there was none. */
  span: [from: number, to: number] | null,
  machine: { cores: number | null; memory: number | null; pressure: ResourceSample["cpu"]["pressure"] }
): Omit<ResourceSample, "at"> {
  const shares = threads.map((t) => t.share).filter((share) => share !== null);
  const gpus = threads.map((t) => t.usage.gpu).filter((gpu) => gpu !== null);
  // What the GPU does for a thread is not known until that thread answers.
  const unknown = threads.some((t) => t.usage.video || (t.silent > 1 && t.usage.gpu && t.usage.gpu.bytes > 0));

  const sum = (bytes: (usage: ThreadUsage) => number) => threads.reduce((total, t) => total + bytes(t.usage), 0);
  const parts = [
    { part: "trainer" as const, bytes: sum((u) => u.wasm.trainer) },
    { part: "mapper" as const, bytes: sum((u) => u.wasm.mapper) },
    { part: "script" as const, bytes: sum((u) => u.script ?? 0) },
    { part: "photos" as const, bytes: sum((u) => u.photos) },
  ].filter(({ bytes }) => bytes > 0);

  return {
    cpu: {
      cores: shares.length > 0 ? shares.reduce((a, b) => a + b, 0) : null,
      total: machine.cores,
      pressure: machine.pressure,
    },
    gpu: {
      busy:
        gpus.length > 0 && span && span[1] > span[0] && !unknown
          ? covered(gpus.flatMap((gpu) => gpu.spans), ...span) / (span[1] - span[0])
          : null,
      bytes: gpus.length > 0 ? gpus.reduce((total, gpu) => total + gpu.bytes, 0) : null,
    },
    ram: { bytes: parts.reduce((total, { bytes }) => total + bytes, 0), total: machine.memory, parts },
  };
}

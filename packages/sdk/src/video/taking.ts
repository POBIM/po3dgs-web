// SPDX-License-Identifier: MIT
/** Tells what the step that takes photos from a video does; the step before the camera placement. */
import type { PipelineEvent, PipelineListener } from "../pipeline";

/** Least time between two pictures. */
const PICTURE_MS = 1000;

export interface Taking {
  /** `done` of `total` photos are taken; `picture` is the newest. */
  taken(done: number, total: number, picture: Blob): void;
  end(): void;
}

/** Starts the step. Until the first photo is there it has no total: the video is being read. */
export function reportTaking(onEvents: PipelineListener | undefined, now: () => number = () => performance.now()): Taking {
  let count = { done: 0, total: 0 };
  let shown = -Infinity;
  const step = (finished = false): PipelineEvent => ({ type: "step", step: "frames", ...count, finished });
  onEvents?.([step()]);
  return {
    taken(done, total, picture) {
      count = { done, total };
      const events = [step()];
      if (now() - shown >= PICTURE_MS) {
        shown = now();
        events.push({ type: "frame", picture });
      }
      onEvents?.(events);
    },
    end: () => onEvents?.([step(true)]),
  };
}

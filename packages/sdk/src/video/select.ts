// SPDX-License-Identifier: MIT
/**
 * Which video frames become photos. The clip is cut into equal slots at the wanted frame rate, and
 * each slot gives one frame: the one at its time, or, where several are compared as in the PO3DGS
 * desktop app, the sharpest of them.
 */
import type { Mp4Frame } from "./mp4";

/** Frames are scored at most this wide. */
export const ANALYSIS_WIDTH = 320;
/** Slot winners below this score are motion blur. */
export const MIN_SHARPNESS = 100;
/** Score of a frame that is taken for its time alone: scoring costs a copy from the GPU. */
export const NOT_SCORED = Infinity;

/** Variance of the 3x3 Laplacian of a picture's luma, with mirrored borders. */
export function laplacianVariance(rgba: Uint8ClampedArray, width: number, height: number): number {
  const n = width * height;
  if (n === 0) return 0;
  const gray = new Float32Array(n);
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    gray[i] = Math.round(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
  }
  const mirror = (i: number, size: number) => (size === 1 ? 0 : i < 0 ? -i : i >= size ? 2 * size - 2 - i : i);
  let sum = 0;
  let squares = 0;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const up = mirror(y - 1, height) * width;
    const down = mirror(y + 1, height) * width;
    for (let x = 0; x < width; x++) {
      const value =
        gray[row + mirror(x - 1, width)] + gray[row + mirror(x + 1, width)] + gray[up + x] + gray[down + x] -
        4 * gray[row + x];
      sum += value;
      squares += value * value;
    }
  }
  const mean = sum / n;
  return squares / n - mean * mean;
}

export interface SamplingPlan {
  /** Photos per second of video. */
  fps: number;
  /** Time between the frames that are scored. */
  poolStep: number;
  slots: number;
}

/** Photos at `fps`, spread wider when the clip would give more than `maxFrames`. */
export function planSampling(duration: number, fps: number, candidates: number, maxFrames: number): SamplingPlan {
  const wanted = Math.max(1, Math.ceil(duration * fps));
  const slots = Math.min(wanted, Math.max(2, maxFrames));
  const rate = slots < wanted ? slots / duration : fps;
  return { fps: rate, poolStep: 1 / (rate * Math.max(1, candidates)), slots };
}

/** How a video is turned into photos, told before the work starts. */
export interface Sampling {
  durationSec: number;
  /** Moments a second that were asked for, and those that are taken. */
  askedFps: number;
  fps: number;
  /** Photos that will be taken, before blurred ones are left out. */
  photos: number;
  /** Why there are fewer moments than asked for: the most photos allowed, or no room for more. */
  limit: "photos" | "room" | null;
}

/** `allowed` moments are within the limit set for photos, and `taken` of them have room too. */
export function samplingOf(durationSec: number, askedFps: number, allowed: number, taken: number, photosEach = 1): Sampling {
  const limit = taken < allowed ? "room" : allowed < Math.ceil(durationSec * askedFps) ? "photos" : null;
  return { durationSec, askedFps, fps: limit ? taken / durationSec : askedFps, photos: taken * photosEach, limit };
}

export interface Picked<T> {
  slot: number;
  time: number;
  score: number;
  item: T;
}

/**
 * Feed frames in display order; get each slot's winner when the slot is over.
 * `wants` says whether a frame is worth scoring, so most frames are never drawn.
 */
export class SlotPicker<T> {
  private readonly plan: SamplingPlan;
  private readonly drop: (item: T) => void;
  private best: Picked<T> | null = null;
  private nextPool = 0;

  constructor(plan: SamplingPlan, drop: (item: T) => void) {
    this.plan = plan;
    this.drop = drop;
  }

  private slotOf(time: number): number {
    return Math.min(this.plan.slots - 1, Math.max(0, Math.floor(time * this.plan.fps + 0.5 + 1e-6)));
  }

  wants(time: number): boolean {
    // Half a millisecond of slack: container times are rounded.
    if (time < this.nextPool - 0.0005) return false;
    this.nextPool = (Math.floor((time + 0.0005) / this.plan.poolStep) + 1) * this.plan.poolStep;
    return true;
  }

  /** Offer a scored frame. Returns the finished winner of the slot before it, if any. */
  offer(time: number, score: number, item: T): Picked<T> | null {
    const slot = this.slotOf(time);
    const current = this.best;
    if (current && current.slot === slot) {
      if (score > current.score) {
        this.drop(current.item);
        this.best = { slot, time, score, item };
      } else {
        this.drop(item);
      }
      return null;
    }
    this.best = { slot, time, score, item };
    return current;
  }

  finish(): Picked<T> | null {
    const last = this.best;
    this.best = null;
    return last;
  }
}

/** Emptying the decoder costs about as much time as decoding this many frames. */
const LEAST_SKIP = 8;

/**
 * The frames to decode, as positions in `frames`, so that every frame `SlotPicker.wants` comes out.
 * The rest of a group is left out after the last one wanted. Each run starts with a key frame and
 * needs nothing of the run before it.
 */
export function decodingRuns(frames: readonly Mp4Frame[], plan: SamplingPlan): number[][] {
  const keys = frames.flatMap(({ key }, i) => (key ? [i] : []));
  const needed = new Uint8Array(frames.length);
  const picker = new SlotPicker<never>(plan, () => undefined);
  // Decoded frames tell their time in whole microseconds.
  const shown = frames.map(({ time }, i) => ({ time: Math.round(time * 1e6) / 1e6, i })).sort((a, b) => a.time - b.time);
  const wanted = new Set(shown.filter(({ time }) => picker.wants(time)).map(({ i }) => i));
  keys.forEach((key, group) => {
    const next = keys[group + 1] ?? frames.length;
    for (let i = next - 1, use = false; i >= key; i--) {
      use ||= wanted.has(i);
      if (use) needed[i] = 1;
      // Shown before its key frame: it also builds on the group before.
      if (group > 0 && wanted.has(i) && frames[i].time < frames[key].time) needed.fill(1, keys[group - 1], key);
    }
  });

  const runs: number[][] = [];
  let end = 0;
  keys.forEach((key, group) => {
    if (!needed[key]) return;
    const next = keys[group + 1] ?? frames.length;
    let run = runs.at(-1);
    const fresh = !run || key - end >= LEAST_SKIP;
    if (!run || fresh) runs.push((run = []));
    else for (let i = end; i < key; i++) run.push(i);
    for (end = key; end < next && needed[end]; end++) {
      // Without the group before, frames that build on it cannot be decoded. Nothing builds on them.
      if (!fresh || group === 0 || frames[end].time >= frames[key].time) run.push(end);
    }
  });
  return runs;
}

/** Drop the blurred winners, unless that would leave too few photos to work with. */
export function keepSharp<T>(picked: Picked<T>[]): Picked<T>[] {
  const sharp = picked.filter((p) => p.score >= MIN_SHARPNESS);
  return sharp.length >= 3 ? sharp : picked;
}

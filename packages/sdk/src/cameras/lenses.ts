// SPDX-License-Identifier: Apache-2.0
// Adapted from PO3DGS src/engine/media/osv.rs, osv/selection.rs and src/engine/masks/combined.rs
// (f4d9086); see NOTICE.
/** The round picture that a fisheye lens of a 360 degree camera leaves in its square frame. */

import { resizeMask } from "../masks/apply";
import type { PhotoMask } from "../masks/types";
import { radiusAt, type LensModel } from "./insta360";

/** How far from the axis the picture is used, without the dark rim. */
const USED_DEG = 92;
/** Radius of that for the DJI Osmo 360, as a share of the frame. */
export const OSMO_RADIUS = 880 / 1920;

/** The radius of what is used of both lenses, round the middle of the frame, as a share of it. */
export const usedRadius = (models: readonly LensModel[] | null) =>
  models ? Math.min(...models.map((m) => radiusAt(m, USED_DEG) - Math.hypot(m.cx - 0.5, m.cy - 0.5))) : OSMO_RADIUS;

/** 255 inside the lens picture, 0 outside: the mask of every frame. */
export function lensDisc(size: number, share = OSMO_RADIUS): Uint8Array {
  const centre = Math.floor(size / 2);
  const radius = Math.round(share * size);
  const disc = new Uint8Array(size * size);
  for (let y = 0, i = 0; y < size; y++) {
    for (let x = 0; x < size; x++, i++) {
      if ((x - centre) ** 2 + (y - centre) ** 2 <= radius * radius) disc[i] = 255;
    }
  }
  return disc;
}

/** The disc together with what is to be left out of one frame: the lower value of every pixel. */
export function joinMasks(disc: PhotoMask, mask: PhotoMask): PhotoMask {
  const { data } = resizeMask(mask, disc.width, disc.height);
  return { ...disc, data: disc.data.map((value, i) => Math.min(value, data[i])) };
}

/** Variance of the 3x3 Laplacian of the luma inside the lens picture. The rim would look sharp. */
export function lensSharpness(rgba: Uint8ClampedArray, size: number, share = OSMO_RADIUS): number {
  const gray = new Float32Array(size * size);
  for (let i = 0, o = 0; i < gray.length; i++, o += 4) {
    gray[i] = Math.round(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
  }
  const centre = size / 2;
  const radius = share * size - 2;
  let [count, sum, squares] = [0, 0, 0];
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      if ((x - centre) ** 2 + (y - centre) ** 2 > radius * radius) continue;
      const i = y * size + x;
      const value = gray[i - 1] + gray[i + 1] + gray[i - size] + gray[i + size] - 4 * gray[i];
      count++;
      sum += value;
      squares += value * value;
    }
  }
  return count ? squares / count - (sum / count) ** 2 : 0;
}

/** Fewer moments than this leave gaps in most captures, so the frames get smaller before that. */
const ENOUGH_MOMENTS = 60;
/** Below this the frames lose more than further moments bring. */
const SMALLEST_FRAME = 1280;

export interface LensBudget {
  /** Longest edge the training allows. */
  maxSize: number;
  /** Room for the decoded frames: the trainer holds them all, four bytes a pixel. */
  bytes: number;
}

/**
 * The size of the frames and the number of moments that fit into memory together, for `wanted`
 * moments of two frames each from lenses `lens` pixels wide.
 */
export function planLenses(lens: number, wanted: number, { maxSize, bytes }: LensBudget): { size: number; moments: number } {
  const fitting = (moments: number) => Math.floor(Math.sqrt(bytes / (8 * moments)));
  const largest = Math.min(lens, maxSize);
  const size = Math.min(largest, Math.max(fitting(Math.min(wanted, ENOUGH_MOMENTS)), Math.min(SMALLEST_FRAME, largest)));
  return { size, moments: Math.min(wanted, Math.max(3, Math.floor(bytes / (8 * size * size)))) };
}

/** Moments that stay within the most photos allowed, which count those of both lenses. */
export const momentsOf = (photos: number) => Math.max(3, Math.floor(photos / 2));

/** Name of a frame in the model. `pomap-core` finds the two lenses of a moment by it. */
export const lensName = (lens: 0 | 1, moment: number) => `${lens ? "back" : "front"}_${String(moment + 1).padStart(6, "0")}.jpg`;

/** Pairs what two decoders give in order of time. Whatever the other one has no partner for is dropped. */
export class Pairing<T> {
  private readonly queues: [T[], T[]] = [[], []];
  private readonly ended = [false, false];
  private waiting: (() => void)[] = [];

  private readonly timeOf: (item: T) => number;
  private readonly onPair: (front: T, back: T) => void;
  private readonly drop: (item: T) => void;

  constructor(timeOf: (item: T) => number, onPair: (front: T, back: T) => void, drop: (item: T) => void) {
    this.timeOf = timeOf;
    this.onPair = onPair;
    this.drop = drop;
  }

  add(lens: 0 | 1, item: T): void {
    this.queues[lens].push(item);
    this.settle();
  }

  /** No more will come from this lens. */
  end(lens: 0 | 1): void {
    this.ended[lens] = true;
    this.settle();
  }

  /** Something to wait for while this lens is too far ahead of the other. */
  ahead(lens: 0 | 1): Promise<void> | null {
    return this.queues[lens].length > 1 ? new Promise((resolve) => this.waiting.push(resolve)) : null;
  }

  private settle(): void {
    const [front, back] = this.queues;
    while (front.length && back.length) {
      const [a, b] = [this.timeOf(front[0]), this.timeOf(back[0])];
      // Both tracks have the same clock; a millisecond is for rounding.
      if (Math.abs(a - b) <= 0.001) this.onPair(front.shift()!, back.shift()!);
      else this.drop((a < b ? front : back).shift()!);
    }
    for (const lens of [0, 1]) if (this.ended[1 - lens]) this.queues[lens].splice(0).forEach(this.drop);
    if (front.length > 1 || back.length > 1) return;
    this.waiting.splice(0).forEach((wake) => wake());
  }
}

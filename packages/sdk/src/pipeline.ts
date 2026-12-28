// SPDX-License-Identifier: MIT
/**
 * What the pipeline reports while it places the cameras. The steps are those of the desktop app,
 * which the processing page shows as a strip with their times.
 */
export const PIPELINE_STEPS = [
  /** Choosing photos from a video. */
  "frames",
  /** Finding people, vehicles, animals and the sky, when they are to be left out. */
  "masks",
  "features",
  "matching",
  "cameras",
  /** Pairs near each other once the cameras have a place. */
  "radius",
  "refine",
  /** More points, matched with the help of the finished cameras. */
  "completion",
  /** Straightening the photos for training. */
  "export",
  /** Points on plain surfaces, from what a network makes of the photos, when they are wanted. */
  "depth",
] as const;
export type PipelineStep = (typeof PIPELINE_STEPS)[number];

export type PairPass = "coarse" | "radius" | "completion";

/** One matched pair of photos; `a` and `b` count the photos of the `photos` event. */
export interface PairRecord {
  a: number;
  b: number;
  /** Matches found, and those that agree with one geometry. */
  matches: number;
  inliers: number;
  /** Whether the pair helps to place cameras. */
  valid: boolean;
  pass: PairPass;
}

/** The cameras and points placed so far. All arrays belong to the receiver. */
export interface MapSnapshot {
  /** The photo of each camera. */
  photos: Uint32Array;
  /** Seven numbers per camera: its centre, then its camera-to-world rotation as x, y, z, w. */
  poses: Float32Array;
  /** Two numbers per camera: tangent of half the horizontal and of half the vertical field of view. */
  fov: Float32Array;
  /**
   * One number per camera: the radial distortion of the photo as it was taken (COLMAP's
   * SIMPLE_RADIAL). 0 where there is none, and for fisheye lenses and panoramas, which need more than
   * this. Missing for saved projects, whose photos are straightened.
   */
  k?: Float32Array;
  /** Set where the photos are not flat pictures. They cannot be laid over the model as they are. */
  lens?: "fisheye" | "panorama";
  /** Three numbers per point. */
  points: Float32Array;
  /** Red, green and blue per point. */
  colors: Uint8Array;
  /** The scene's up direction, once it is known. */
  up: [number, number, number] | null;
}

export type PipelineEvent =
  /** The photos in the order every later event counts them, before any work on them. */
  | { type: "photos"; photos: File[] }
  /** Sent at the start of a step, while it goes on, and once with `finished` at its end. */
  | { type: "step"; step: PipelineStep; done: number; total: number; finished: boolean }
  /** The newest photo taken from a video, now and then: `photos` comes when all are taken. */
  | { type: "frame"; picture: Blob }
  /**
   * How far something is loaded that a step waits for, in bytes, or in photos for `photos`: the model
   * that finds people and sky, the one that matches photos, the one that adds points, and the photos on
   * their way to the training.
   */
  | { type: "loading"; what: "masks" | "matcher" | "depth" | "photos"; done: number; total: number }
  /** What is left out of a photo: `removed` and `sky` are shares of it, `mask` is null when nothing is. */
  | { type: "mask"; photo: number; mask: Blob | null; removed: number; sky: number }
  /** `kept` features place the cameras; all `count` of them may become points at the end. */
  | { type: "features"; photo: number; count: number; kept: number }
  | { type: "pair"; pair: PairRecord }
  /** Up to 48 verified matches of a pair as [xa, ya, xb, yb], each from 0 to 1 of its photo. */
  | { type: "sample"; pair: PairRecord; points: Float32Array }
  | { type: "map"; map: MapSnapshot };

/** Receives events in batches, a few times a second, so that a listener can draw once per batch. */
export type PipelineListener = (events: PipelineEvent[]) => void;

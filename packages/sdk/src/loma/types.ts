// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs).

/** Length of one LoMa-B descriptor. */
export const DESCRIPTOR_LENGTH = 256;

/** Features of one photo, best score first: a prefix is a valid smaller set. */
export interface LomaFeatures {
  /** Size of the original photo in pixels. */
  width: number;
  height: number;
  /** Number of features; at most the extraction cap. */
  count: number;
  /** `count` x 2: x0, y0, x1, y1, … in pixels of the original photo; pixel (i, j) has its centre at (i + 0.5, j + 0.5). */
  keypoints: Float32Array;
  scores: Float32Array;
  /** `count` x 256 (SIFT: 128), as the network returns them and the matcher needs them: not unit length. */
  descriptors: Float32Array;
  /** `count` x 3. */
  rgb: Uint8Array;
}

/** Mutual matches of one pair, in the order of the features of the first photo. */
export interface LomaMatches {
  /** i0, j0, i1, j1, …: feature i of the first photo matches feature j of the second. */
  matches: Uint32Array;
  /** One value in minScore..1 per match. */
  confidence: Float32Array;
}

/** RGBA pixels, row by row: what `ImageData` holds. */
export interface RgbaImage {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array;
}

/** This browser or GPU cannot run the LoMa networks; use another frontend (SIFT). */
export class LomaUnsupportedError extends Error {
  override name = "LomaUnsupportedError";
}

// SPDX-License-Identifier: Apache-2.0
/** RGBA pixels, row by row: what `ImageData` holds. */
export interface RgbaImage {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array;
}

/** What to take out of the photos. */
export interface MaskTargets {
  /** People, with the bags and umbrellas they carry. */
  people?: boolean;
  /** Bicycles, cars, motorcycles, buses, trucks, trains and boats. */
  vehicles?: boolean;
  animals?: boolean;
  sky?: boolean;
}

/** Values of a mask, as the trainer reads them (crates/splat-core/src/dataset/mask.rs). */
export const MASK_KEEP = 255;
/** Empty space: no features, and the trainer keeps it free of splats. */
export const MASK_SKY = 64;
/** Moving things and the rim of a straightened photo: no features, and the trainer learns nothing there. */
export const MASK_IGNORE = 0;
/** Pixels below this are no part of the scene. */
export const KEEP_THRESHOLD = 254;

/** One byte per pixel: `MASK_KEEP`, `MASK_SKY` or `MASK_IGNORE`. */
export interface PhotoMask {
  width: number;
  height: number;
  data: Uint8Array;
}

export type ObjectKind = "person" | "vehicle" | "animal" | "carried";

/** A map of values from 0 to 1 over a rectangle of the photo. */
export interface Probability {
  /** The rectangle as shares of the photo: left, top, right, bottom. */
  area: [number, number, number, number];
  width: number;
  height: number;
  data: Float32Array;
}

export interface FoundObject {
  kind: ObjectKind;
  score: number;
  shape: Probability;
}

/** What the network sees in one photo. */
export interface Findings {
  objects: FoundObject[];
  sky: Probability | null;
}

export interface MaskStats {
  /** People, vehicles and animals taken out; what people carry is not counted. */
  objects: number;
  /** Shares of the photo, 0 to 1. */
  removed: number;
  sky: number;
  /** Milliseconds for reading the photo, for the network, and for cleaning and writing the mask. */
  readMs: number;
  networkMs: number;
  maskMs: number;
}

/** This browser or graphics card cannot run the network. */
export class MaskUnsupportedError extends Error {
  override name = "MaskUnsupportedError";
}

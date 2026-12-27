// SPDX-License-Identifier: Apache-2.0
/** The work of the processor on a photo: getting it ready for the network, and cleaning what that found. */
import { halfPlanes } from "../loma/preprocess";
import { encodeMask } from "./apply";
import { buildMask, chooseObjects } from "./clean";
import { eomt } from "./models";
import { shrinkToPlanes, toBytes, type Planes } from "./pixels";
import type { Findings, MaskStats, MaskTargets, ObjectKind, RgbaImage } from "./types";

export interface MaskedPhoto {
  /** Grey PNG of `width` x `height`; null when the whole photo can be used. */
  mask: Blob | null;
  width: number;
  height: number;
  stats: MaskStats;
}

export interface NetworkInput {
  /** FP16, 3 x side x side: the photo in the upper left of a square. */
  planes: Uint16Array<ArrayBuffer>;
  /** The part of the square that shows the photo, as shares of its width and height. */
  used: [number, number];
}

/** A photo that waits for what the network finds in it. */
export interface OpenPhoto {
  photo: RgbaImage;
  /** The photo at the size the network sees, which the edge of the sky is looked for on as well. */
  small: Planes;
  readMs: number;
}

/** A photo goes to the caller and comes back, so that any worker can finish it. No pixel is copied. */
export type CleanRequest =
  | { file: Blob; maxDim: number }
  | { open: OpenPhoto; found: Findings; targets: MaskTargets; networkMs: number };

export type CleanAnswer = { open: OpenPhoto; input: NetworkInput } | { masked: MaskedPhoto } | { error: unknown };

/** The memory of a photo, to hand over with it. */
export const pixelsOf = ({ photo, small }: OpenPhoto) => [photo.data, ...small.colors].map(({ buffer }) => buffer as ArrayBuffer);

export async function clean(request: CleanRequest): Promise<CleanAnswer> {
  try {
    if ("file" in request) return await openPhoto(request.file, request.maxDim);
    return { masked: await finishPhoto(request.open, request.found, request.targets, request.networkMs) };
  } catch (error) {
    return { error };
  }
}

async function openPhoto(file: Blob, maxDim: number): Promise<{ open: OpenPhoto; input: NetworkInput }> {
  const started = performance.now();
  const photo = await readPhoto(file, maxDim);
  const { side } = eomt;
  const scale = side / Math.max(photo.width, photo.height);
  const [width, height] = [photo.width, photo.height].map((n) => Math.max(1, Math.round(n * scale)));
  const small = shrinkToPlanes(photo, width, height);
  const planes = halfPlanes({ width: side, height: side, data: toBytes(small, side) }, eomt) as Uint16Array<ArrayBuffer>;
  return { open: { photo, small, readMs: performance.now() - started }, input: { planes, used: [width / side, height / side] } };
}

async function finishPhoto({ photo, small, readMs }: OpenPhoto, found: Findings, targets: MaskTargets, networkMs: number): Promise<MaskedPhoto> {
  const started = performance.now();
  const { people, vehicles, animals } = targets;
  const kinds = new Set<ObjectKind>([...(people ? (["person"] as const) : []), ...(vehicles ? (["vehicle"] as const) : []), ...(animals ? (["animal"] as const) : [])]);
  const objects = chooseObjects(found.objects, photo.width, photo.height, kinds);
  const { mask, removed, sky } = buildMask(photo, { objects, sky: targets.sky ? found.sky : null }, small);
  const blob = await encodeMask(mask);
  return {
    mask: blob,
    width: mask.width,
    height: mask.height,
    stats: {
      objects: objects.filter((o) => o.kind !== "carried").length,
      removed,
      sky,
      readMs,
      networkMs,
      maskMs: performance.now() - started,
    },
  };
}

/** The photo, upright, with a long side of at most `maxDim`. */
async function readPhoto(file: Blob, maxDim: number): Promise<RgbaImage> {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const [width, height] = [Math.max(1, Math.round(bitmap.width * scale)), Math.max(1, Math.round(bitmap.height * scale))];
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("2D canvas context unavailable");
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return { width, height, data: context.getImageData(0, 0, width, height).data };
}

// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs: write_body; POMap/src/projection.rs: sample).
/** What the steps after the masks do with them: drop features, and straighten the mask with its photo. */
import { KEEP_THRESHOLD, MASK_IGNORE, MASK_KEEP, MASK_SKY, type PhotoMask } from "./types";

/**
 * The features that may be used, by their index and in their order. `keypoints` holds x and y of
 * each in pixels of a photo of `width` x `height`; the mask may have another size. As on the
 * desktop, the pixel under the feature decides, and both sky and ignored pixels drop it.
 */
export function featuresOutsideMask(mask: PhotoMask, width: number, height: number, keypoints: ArrayLike<number>): Uint32Array {
  const kept = new Uint32Array(keypoints.length >> 1);
  let count = 0;
  for (let i = 0; i < kept.length; i++) {
    const x = Math.floor((keypoints[2 * i] * mask.width) / width);
    const y = Math.floor((keypoints[2 * i + 1] * mask.height) / height);
    if (x < 0 || y < 0 || x >= mask.width || y >= mask.height) continue;
    if (mask.data[y * mask.width + x] >= KEEP_THRESHOLD) kept[count++] = i;
  }
  return kept.slice(0, count);
}

/** The mask at another size. The nearest pixel counts, since values in between mean nothing. */
export function resizeMask(mask: PhotoMask, width: number, height: number): PhotoMask {
  if (mask.width === width && mask.height === height) return mask;
  const data = new Uint8Array(width * height);
  for (let y = 0, o = 0; y < height; y++) {
    const row = Math.floor(((y + 0.5) * mask.height) / height) * mask.width;
    for (let x = 0; x < width; x++) data[o++] = mask.data[row + Math.floor(((x + 0.5) * mask.width) / width)];
  }
  return { width, height, data };
}

/**
 * The mask as a picture that can be straightened like its photo, with the same `undistort` call.
 * Red is what to keep and green is the sky, so that blending never turns one into the other.
 */
export function maskToPixels(mask: PhotoMask): Uint8Array {
  const pixels = new Uint8Array(mask.data.length * 4);
  for (let i = 0, o = 0; i < mask.data.length; i++, o += 4) {
    pixels[o] = mask.data[i] >= KEEP_THRESHOLD ? 255 : 0;
    pixels[o + 1] = mask.data[i] === MASK_SKY ? 255 : 0;
    pixels[o + 3] = 255;
  }
  return pixels;
}

/**
 * The mask from its straightened picture, joined with the rim: pixels without a source are
 * transparent there and become "ignore". The rest is kept, or sky, only where all pixels it was
 * blended from are: the rule of the desktop app.
 */
export function pixelsToMask(pixels: Uint8Array | Uint8ClampedArray, width: number, height: number): PhotoMask {
  const data = new Uint8Array(width * height);
  for (let i = 0, o = 0; i < data.length; i++, o += 4) {
    data[i] = pixels[o + 3] === 0 ? MASK_IGNORE : pixels[o] === 255 ? MASK_KEEP : pixels[o + 1] === 255 ? MASK_SKY : MASK_IGNORE;
  }
  return { width, height, data };
}

function canvasOf(width: number, height: number) {
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("2D canvas context unavailable");
  return { canvas, context };
}

/** The mask as a grey PNG, the form `SfmReconstruction.maskBlobs` holds; null when all is kept. */
export async function encodeMask(mask: PhotoMask): Promise<Blob | null> {
  if (mask.data.every((value) => value >= KEEP_THRESHOLD)) return null;
  const { canvas, context } = canvasOf(mask.width, mask.height);
  const image = context.createImageData(mask.width, mask.height);
  const pixels = new Uint32Array(image.data.buffer);
  for (let i = 0; i < pixels.length; i++) pixels[i] = 0xff000000 | (mask.data[i] * 0x010101);
  context.putImageData(image, 0, 0);
  return canvas.convertToBlob({ type: "image/png" });
}

/** Reads what `encodeMask` wrote. */
export async function decodeMask(blob: Blob): Promise<PhotoMask> {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const { width, height } = bitmap;
  const { context } = canvasOf(width, height);
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const pixels = context.getImageData(0, 0, width, height).data;
  const data = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i++) data[i] = pixels[4 * i];
  return { width, height, data };
}

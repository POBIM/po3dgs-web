// SPDX-License-Identifier: Apache-2.0
/** Reads what the network looks at from a photo and its mask. */
import type { Photo } from "./model";
import type { Picture } from "./tasks";
import { cutView, reduction, type View } from "./views";

export interface PhotoFile {
  file: Blob;
  mask: Blob | null;
}

/** Values of a mask from here on are kept. */
const KEPT = 254;

/** The picture at another size; a mask is not smoothed. */
async function draw(blob: Blob, width: number, height: number, smooth: boolean): Promise<ImageData> {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("The photo could not be read.");
  context.imageSmoothingEnabled = smooth;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return context.getImageData(0, 0, width, height);
}

/** The mask of a pixel is its red. */
const keepOf = (mask: ArrayLike<number>) => Uint8Array.from({ length: mask.length / 4 }, (_, i) => (mask[4 * i] >= KEPT ? 1 : 0));

/** Some views of one photo, which is decoded once for all of them. */
export async function readPictures(photo: Photo, views: View[], { file, mask }: PhotoFile): Promise<Picture[]> {
  const at = (width: number, height: number) => Promise.all([draw(file, width, height, true), mask ? draw(mask, width, height, false) : null]);
  const [first] = views;
  if (!first.turn) {
    const [picture, masked] = await at(first.width, first.height);
    return [{ rgba: new Uint8Array(picture.data.buffer), keep: masked && keepOf(masked.data) }];
  }
  const scale = reduction(photo, first);
  const [picture, masked] = await at(Math.round(photo.width * scale), Math.round(photo.height * scale));
  return views.map((view) => ({ rgba: cutView(picture, photo, view, 4), keep: masked && keepOf(cutView(masked, photo, view, 4, true)) }));
}

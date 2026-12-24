// SPDX-License-Identifier: MIT
/** Makes of the photos what the cameras of the finished model saw: upright and without lens distortion. */
import type { undistort } from "../../pkg-pomap/pomap_wasm.js";
import { decodeMask, encodeMask, maskToPixels, pixelsToMask, resizeMask } from "../masks/apply";
import type { PhotoMask } from "../masks/types";
import type { CameraPoseExport } from "../types";
import type { SfmPhoto } from "./reconstruct";

export interface StraightPhoto extends SfmPhoto {
  /** White where the photo has a picture; null when that is everywhere. */
  mask: Blob | null;
}

export interface StraightenRequest {
  photo: SfmPhoto;
  camera: CameraPoseExport;
  /** Longest edge of the result. */
  maxDim: number;
}

export type StraightenAnswer = { photo: StraightPhoto } | { error: unknown };

/** One thread's work. Its threads are started in `straighten-all.ts`, which they must not import. */
export class Straightener {
  private readonly undistort: typeof undistort;
  /** Masks made so far: photos of one lens without a mask of their own share theirs. */
  private readonly rims = new Map<string, Promise<Blob | null>>();

  constructor(bend: typeof undistort) {
    this.undistort = bend;
  }

  async straighten({ photo, camera, maxDim }: StraightenRequest): Promise<StraightPhoto> {
    const bitmap = await createImageBitmap(photo.file);
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const width = Math.round(bitmap.width * scale);
    const height = Math.round(bitmap.height * scale);
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("2D canvas context unavailable");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, width, height);
    bitmap.close();
    const s = width / camera.width;
    const bend = (rgba: Uint8Array) => (camera.k ? this.undistort(rgba, width, height, camera.fx * s, camera.cx * s, camera.cy * s, camera.k) : rgba);
    if (camera.k) {
      const pixels = ctx.getImageData(0, 0, width, height);
      pixels.data.set(bend(new Uint8Array(pixels.data.buffer)));
      ctx.putImageData(pixels, 0, 0);
    }
    const file = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 });

    // JPEG has no transparency, so the rim without a picture joins what else is not to be used.
    if (!camera.k && !photo.mask) return { name: photo.name, file, mask: null };
    const masked = (own: PhotoMask) => encodeMask(pixelsToMask(bend(maskToPixels(own)), width, height));
    if (photo.mask) return { name: photo.name, file, mask: await masked(resizeMask(await decodeMask(photo.mask), width, height)) };
    const lens = [width, height, camera.width, camera.fx, camera.cx, camera.cy, camera.k].join();
    const rim = this.rims.get(lens) ?? masked({ width, height, data: new Uint8Array(width * height).fill(255) });
    this.rims.set(lens, rim);
    return { name: photo.name, file, mask: await rim };
  }
}

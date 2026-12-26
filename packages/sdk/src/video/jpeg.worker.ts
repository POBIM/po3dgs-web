// SPDX-License-Identifier: MIT
/** Writes pictures as JPEG files. Browsers do that in the thread that asks, which stops meanwhile. */
import "../resources/probe";

export interface JpegRequest {
  picture: ImageBitmap;
  quality: number;
}

export type JpegResponse = { file: Blob } | { message: string };

self.onmessage = async ({ data: { picture, quality } }: MessageEvent<JpegRequest>) => {
  try {
    const canvas = new OffscreenCanvas(picture.width, picture.height);
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) throw new Error("2D canvas context unavailable");
    context.drawImage(picture, 0, 0);
    picture.close();
    self.postMessage({ file: await canvas.convertToBlob({ type: "image/jpeg", quality }) } satisfies JpegResponse);
  } catch (err) {
    self.postMessage({ message: err instanceof Error ? err.message : String(err) } satisfies JpegResponse);
  }
};

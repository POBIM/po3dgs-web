// SPDX-License-Identifier: MIT
/** Decodes photos for the trainer, with the trainer's own code so that every pixel is the same. */
import "../resources/probe";
import initSplatWasm, { decodePhoto, type TrainingPhoto } from "../../pkg/splat_wasm.js";

export interface PhotoRequest {
  name: string;
  photo: Blob | Uint8Array;
  mask?: Blob | Uint8Array;
  maxDim: number;
}

export type PhotoResponse = { photo: TrainingPhoto } | { error: unknown };

const ready = initSplatWasm();
const bytesOf = async (data: Blob | Uint8Array) => (data instanceof Uint8Array ? data : new Uint8Array(await data.arrayBuffer()));

self.onmessage = async ({ data: { name, photo, mask, maxDim } }: MessageEvent<PhotoRequest>) => {
  try {
    await ready;
    const decoded = decodePhoto(name, await bytesOf(photo), mask && (await bytesOf(mask)), maxDim);
    self.postMessage({ photo: decoded } satisfies PhotoResponse, { transfer: [decoded.pixels.buffer] });
  } catch (error) {
    self.postMessage({ error } satisfies PhotoResponse);
  }
};

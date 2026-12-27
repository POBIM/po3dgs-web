// SPDX-License-Identifier: Apache-2.0
/** Prepares photos for the network and cleans the masks, see `photo.ts`. */
import "../resources/probe";
import { clean, pixelsOf, type CleanRequest } from "./photo";

self.onmessage = async ({ data }: MessageEvent<CleanRequest>) => {
  const answer = await clean(data);
  self.postMessage(answer, { transfer: "open" in answer ? [...pixelsOf(answer.open), answer.input.planes.buffer] : [] });
};

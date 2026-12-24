// SPDX-License-Identifier: MIT
/** Straightens photos, see `straighten.ts`. */
import "../resources/probe";
import initMapper, { undistort } from "../../pkg-pomap/pomap_wasm.js";
import { Straightener, type StraightenAnswer, type StraightenRequest } from "./straighten";

const ready = initMapper();
const straightener = new Straightener(undistort);

self.onmessage = async ({ data }: MessageEvent<StraightenRequest>) => {
  try {
    await ready;
    self.postMessage({ photo: await straightener.straighten(data) } satisfies StraightenAnswer);
  } catch (error) {
    self.postMessage({ error } satisfies StraightenAnswer);
  }
};

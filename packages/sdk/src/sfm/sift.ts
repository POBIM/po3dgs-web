// SPDX-License-Identifier: MIT
import { extractSift, matchSift } from "../../pkg-pomap/pomap_wasm.js";
import type { LomaFeatures, LomaMatches } from "../loma";
import type { FeatureFrontend } from "./reconstruct";

/** Enough for plain walls; matching on one processor thread gets slow beyond it. */
const MAX_SIDE = 1280;
const MAX_FEATURES = 3000;
const RATIO = 0.8;

/** SIFT on the processor, for browsers that cannot run LoMa. Finds fewer and weaker matches. */
export class SiftFrontend implements FeatureFrontend {
  readonly mapperOptions = { max_features: MAX_FEATURES, feature_long_side: MAX_SIDE };

  async extract(photo: ImageBitmap): Promise<LomaFeatures> {
    const scale = Math.min(1, MAX_SIDE / Math.max(photo.width, photo.height));
    const w = Math.round(photo.width * scale);
    const h = Math.round(photo.height * scale);
    const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("2D canvas context unavailable");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(photo, 0, 0, w, h);
    const found = extractSift(new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer), w, h, MAX_FEATURES);
    try {
      const keypoints = found.keypoints();
      for (let i = 0; i < keypoints.length; i += 2) {
        keypoints[i] *= photo.width / w;
        keypoints[i + 1] *= photo.height / h;
      }
      const { width, height } = photo;
      const scores = found.scores();
      return { width, height, count: scores.length, keypoints, scores, descriptors: found.descriptors(), rgb: found.rgb() };
    } finally {
      found.free();
    }
  }

  async match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches> {
    const matches = matchSift(a.descriptors, b.descriptors, RATIO);
    return { matches, confidence: new Float32Array(matches.length / 2).fill(1) };
  }

  async releaseExtractor(): Promise<void> {}
  async dispose(): Promise<void> {}
}

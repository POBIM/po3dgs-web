// SPDX-License-Identifier: MIT
import type { LomaFeatures, LomaMatches } from "../loma";
import { mapper } from "./mapper";
import type { FeatureFrontend } from "./reconstruct";

/** Enough for plain walls; matching on one processor thread gets slow beyond it. */
const MAX_SIDE = 1280;
const MAX_FEATURES = 3000;
const RATIO = 0.8;

/** What {@link SiftFrontend} computes with. */
export interface SiftEngine {
  /** At most `limit` features of a photo; places in pixels of it, descriptors of 128 values. */
  extract(rgba: Uint8Array, width: number, height: number, limit: number): Pick<LomaFeatures, "keypoints" | "scores" | "descriptors" | "rgb">;
  /** The indices of matching features, as in {@link LomaMatches}. */
  match(a: Float32Array, b: Float32Array, ratio: number): Uint32Array;
}

/** The SIFT inside the mapper's module. */
export const mapperSift: SiftEngine = {
  extract(rgba, width, height, limit) {
    const found = mapper().extractSift(rgba, width, height, limit);
    try {
      return { keypoints: found.keypoints(), scores: found.scores(), descriptors: found.descriptors(), rgb: found.rgb() };
    } finally {
      found.free();
    }
  },
  match: (a, b, ratio) => mapper().matchSift(a, b, ratio),
};

/** SIFT on the processor, for browsers that cannot run LoMa. Finds fewer and weaker matches. */
export class SiftFrontend implements FeatureFrontend {
  readonly mapperOptions = { max_features: MAX_FEATURES, feature_long_side: MAX_SIDE };
  private readonly engine: SiftEngine;

  constructor(engine: SiftEngine = mapperSift) {
    this.engine = engine;
  }

  async extract(photo: ImageBitmap): Promise<LomaFeatures> {
    const scale = Math.min(1, MAX_SIDE / Math.max(photo.width, photo.height));
    const w = Math.round(photo.width * scale);
    const h = Math.round(photo.height * scale);
    const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("2D canvas context unavailable");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(photo, 0, 0, w, h);
    const { keypoints, scores, ...rest } = this.engine.extract(new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer), w, h, MAX_FEATURES);
    for (let i = 0; i < keypoints.length; i += 2) {
      keypoints[i] *= photo.width / w;
      keypoints[i + 1] *= photo.height / h;
    }
    const { width, height } = photo;
    return { width, height, count: scores.length, keypoints, scores, ...rest };
  }

  async match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches> {
    const matches = this.engine.match(a.descriptors, b.descriptors, RATIO);
    return { matches, confidence: new Float32Array(matches.length / 2).fill(1) };
  }

  async releaseExtractor(): Promise<void> {}
  async dispose(): Promise<void> {}
}

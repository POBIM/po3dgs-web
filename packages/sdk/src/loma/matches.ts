// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs: HostMatchInputs, unpack).
import type { LomaFeatures, LomaMatches } from "./types";

/** The network itself drops matches at or below this score. */
const NETWORK_THRESHOLD = Math.fround(0.1);

/** Keypoints in [-1, 1], as the matcher takes them, in FP32 arithmetic like desktop. */
export function normalizedKeypoints({ count, keypoints, width, height }: Pick<LomaFeatures, "count" | "keypoints" | "width" | "height">) {
  const out = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    out[2 * i] = Math.fround(Math.fround(2 * keypoints[2 * i]) / width) - 1;
    out[2 * i + 1] = Math.fround(Math.fround(2 * keypoints[2 * i + 1]) / height) - 1;
  }
  return out;
}

/**
 * Mutual matches from the network's output for one pair: the best partner of every feature on
 * both sides and the score of the first side's choice.
 */
export function mutualMatches(best0: Int32Array, best1: Int32Array, score0: Float32Array, minScore: number): LomaMatches {
  const matches: number[] = [];
  const confidence: number[] = [];
  const least = Math.fround(minScore);
  for (let i = 0; i < best0.length; i++) {
    const j = best0[i];
    if (!(j >= 0 && j < best1.length) || !(score0[i] >= -1e-3 && score0[i] <= 1.01)) {
      throw new Error("The LoMa matcher returned invalid values.");
    }
    if (best1[j] !== i || score0[i] <= NETWORK_THRESHOLD || score0[i] < least) continue;
    matches.push(i, j);
    confidence.push(Math.min(score0[i], 1));
  }
  return { matches: Uint32Array.from(matches), confidence: Float32Array.from(confidence) };
}

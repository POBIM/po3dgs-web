// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma/coreml_program.rs: extract_keypoints_from_logits).

/** Keypoints in [-1, 1] (x, y per point) and their probabilities, best first. */
export interface Detections {
  count: number;
  points: Float32Array;
  scores: Float32Array;
}

/**
 * Local maxima of the detector's logit map: 3x3 non-maximum suppression, the best `cap` by logit,
 * each refined by the soft-max of its 3x3 patch. The score is the soft-max over the whole map.
 *
 * Desktop extracts 16,384 points with a spatial quota and maps the first 2,048. The quota never
 * displaces one of the best 2,048, so the plain best `cap` are the same points.
 */
export function decodeKeypoints(logits: Float32Array, width: number, height: number, cap: number): Detections {
  let best = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > best) best = logits[i];
  if (!Number.isFinite(best)) throw new Error("The LoMa detector returned invalid values.");
  let total = 0;
  for (let i = 0; i < logits.length; i++) total += Math.exp(logits[i] - best);

  const peaks: number[] = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (isPeak(logits, width, height, x, y, logits[i])) peaks.push(i);
    }
  }
  let kept = peaks;
  if (peaks.length > cap) {
    const ranked = Float32Array.from(peaks, (i) => logits[i]).sort();
    const least = ranked[ranked.length - cap];
    kept = peaks.filter((i) => logits[i] >= least);
  }
  kept.sort((a, b) => logits[b] - logits[a] || a - b);

  const count = Math.min(cap, kept.length);
  const points = new Float32Array(count * 2);
  const scores = new Float32Array(count);
  for (let k = 0; k < count; k++) {
    const i = kept[k];
    const x = i % width;
    const y = (i - x) / width;
    const [dx, dy] = refine(logits, width, height, x, y);
    points[2 * k] = clamp((2 * x + 1) / width - 1 + (2 / width) * dx, -1, 1);
    points[2 * k + 1] = clamp((2 * y + 1) / height - 1 + (2 / height) * dy, -1, 1);
    scores[k] = clamp(Math.exp(logits[i] - best) / total, 0, 1);
  }
  return { count, points, scores };
}

const clamp = (v: number, low: number, high: number) => Math.min(Math.max(v, low), high);

/** No neighbour is larger; cells of a flat top all count, as with a 3x3 max-pool. */
function isPeak(logits: Float32Array, width: number, height: number, x: number, y: number, value: number): boolean {
  const i = y * width + x;
  const left = x > 0;
  const right = x < width - 1;
  if ((left && logits[i - 1] > value) || (right && logits[i + 1] > value)) return false;
  for (const row of [y > 0 ? i - width : -1, y < height - 1 ? i + width : -1]) {
    if (row < 0) continue;
    if (logits[row] > value || (left && logits[row - 1] > value) || (right && logits[row + 1] > value)) return false;
  }
  return true;
}

/** Mean offset of the 3x3 patch under its soft-max at temperature 0.5; cells outside the map are 0. */
function refine(logits: Float32Array, width: number, height: number, x: number, y: number): [number, number] {
  const at = (dx: number, dy: number) => {
    const [px, py] = [x + dx, y + dy];
    return px >= 0 && px < width && py >= 0 && py < height ? logits[py * width + px] * 2 : 0;
  };
  let top = -Infinity;
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) top = Math.max(top, at(dx, dy));
  let [sum, sx, sy] = [0, 0, 0];
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const weight = Math.exp(at(dx, dy) - top);
      sum += weight;
      sx += weight * dx;
      sy += weight * dy;
    }
  }
  return [sx / sum, sy / sum];
}

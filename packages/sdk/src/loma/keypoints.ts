// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma/coreml_program.rs: extract_keypoints_from_logits).

/** Cells of the spatial quota along each side. */
const GRID = 16;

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
 * With a cap of 512 or more, 35% of it is shared out over a 16 x 16 grid first, so that plain walls
 * and floors get points too. The best points still come first, so a prefix of a large set holds the
 * strongest ones.
 */
export function decodeKeypoints(logits: Float32Array, width: number, height: number, cap: number): Detections {
  let best = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > best) best = logits[i];
  if (!Number.isFinite(best)) throw new Error("The LoMa detector returned invalid values.");
  let total = 0;
  for (let i = 0; i < logits.length; i++) total += Math.exp(logits[i] - best);

  const peaks = bestFirst(logits, findPeaks(logits, width, height));
  const kept = peaks.length > cap && cap >= 512 && width >= 64 && height >= 64
    ? bestFirst(logits, spread(logits, width, height, peaks, cap))
    : peaks;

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

/**
 * `cells` by falling logits, equal ones by their place. Sorting plain numbers takes a tenth of the
 * time of sorting with a function, so logit and place become one number of 64 bits.
 */
function bestFirst(logits: Float32Array, cells: number[]): Uint32Array {
  const keys = new BigUint64Array(cells.length);
  const words = new Uint32Array(keys.buffer);
  const floats = new Float32Array(keys.buffer);
  cells.forEach((cell, k) => {
    floats[2 * k + 1] = logits[cell] + 0; // no negative zero
    const bits = words[2 * k + 1];
    words[2 * k + 1] = bits & 0x80000000 ? bits : ~bits & 0x7fffffff;
    words[2 * k] = cell;
  });
  keys.sort();
  return Uint32Array.from(cells, (_, k) => words[2 * k]);
}

/** `cap` of the sorted peaks: first the best of every grid cell, then the best of the rest. */
function spread(logits: Float32Array, width: number, height: number, peaks: Uint32Array, cap: number): number[] {
  const perCell = Math.max(1, Math.floor(Math.floor((cap * 35) / 100) / (GRID * GRID)));
  // Cells without structure give their share back: a peak has to stand out from the median.
  const step = Math.max(1, Math.floor(logits.length / 4096));
  const sample = Float32Array.from({ length: Math.ceil(logits.length / step) }, (_, k) => logits[k * step]).sort();
  const floor = sample[sample.length >> 1] + 0.45;
  const used = new Uint16Array(GRID * GRID);
  const chosen: number[] = [];
  const rest: number[] = [];
  for (const i of peaks) {
    const x = i % width;
    const cell = Math.floor((((i - x) / width) * GRID) / height) * GRID + Math.floor((x * GRID) / width);
    if (logits[i] >= floor && used[cell] < perCell) {
      used[cell]++;
      chosen.push(i);
    } else rest.push(i);
  }
  return chosen.concat(rest.slice(0, Math.max(0, cap - chosen.length))).slice(0, cap);
}

const clamp = (v: number, low: number, high: number) => Math.min(Math.max(v, low), high);

/** Cells without a larger neighbour; those of a flat top all count, as with a 3x3 max-pool. */
function findPeaks(logits: Float32Array, width: number, height: number): number[] {
  const peaks: number[] = [];
  for (let y = 0; y < height; y++) {
    // At the edges the cell stands in for the neighbours it does not have.
    const up = y > 0 ? -width : 0;
    const down = y < height - 1 ? width : 0;
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const value = logits[i];
      const left = x > 0 ? -1 : 0;
      const right = x < width - 1 ? 1 : 0;
      if (logits[i + left] > value || logits[i + right] > value || logits[i + up] > value || logits[i + down] > value) continue;
      if (logits[i + up + left] > value || logits[i + up + right] > value || logits[i + down + left] > value || logits[i + down + right] > value) continue;
      peaks.push(i);
    }
  }
  return peaks;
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

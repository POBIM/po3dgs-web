// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py: axis_taps, build_descriptor).

/** Input side of the descriptor network; it also has maps of half and of a quarter of that side. */
export const DESCRIPTOR_SIDE = 784;

/** Which cells of one map every keypoint samples, and their weights. */
export interface Taps {
  index: Int32Array;
  weight: Float32Array;
}

export interface DescriptorTaps {
  /** 4 cells of the 784 x 784 map per keypoint. */
  fine: Taps;
  /** 9 cells of the 392 x 392 map per keypoint. */
  middle: Taps;
  /** 9 cells of the 196 x 196 map per keypoint. */
  coarse: Taps;
  /** Summed weights per keypoint: 1, less where cells lie outside the map. */
  inside: Float32Array;
}

/**
 * `GridSample` (bilinear, zeros outside, align_corners = 0) of the fine map, and of the others
 * enlarged to its size in steps of two by half-pixel bilinear `Resize`, for points in [-1, 1].
 */
export function descriptorTaps(points: Float32Array): DescriptorTaps {
  const count = points.length / 2;
  const taps = (perPoint: number): Taps => ({ index: new Int32Array(count * perPoint), weight: new Float32Array(count * perPoint) });
  const result: DescriptorTaps = { fine: taps(4), middle: taps(9), coarse: taps(9), inside: new Float32Array(count) };
  const levels = [result.fine, result.middle, result.coarse];
  for (let k = 0; k < count; k++) {
    const xs = axisTaps(points[2 * k]);
    const ys = axisTaps(points[2 * k + 1]);
    levels.forEach(({ index, weight }, level) => {
      const [x, y] = [xs[level], ys[level]];
      const side = DESCRIPTOR_SIDE >> level;
      let at = k * x.weights.length ** 2;
      y.weights.forEach((wy, v) =>
        x.weights.forEach((wx, u) => {
          index[at] = (y.first + v) * side + x.first + u;
          weight[at++] = wy * wx;
        })
      );
    });
    const sum = (weights: number[]) => weights.reduce((a, b) => a + b, 0);
    result.inside[k] = sum(xs[0].weights) * sum(ys[0].weights);
  }
  return result;
}

/** Neighbouring cells of one axis of a map, from `first` on. */
interface AxisTaps {
  first: number;
  weights: number[];
}

/** The cells along one axis for a coordinate in [-1, 1]: two of the fine map, three of each other. */
function axisTaps(coordinate: number): [AxisTaps, AxisTaps, AxisTaps] {
  const at = ((coordinate + 1) * DESCRIPTOR_SIDE - 1) / 2;
  const low = Math.floor(at);
  const first = Math.min(Math.max(low, 0), DESCRIPTOR_SIDE - 2);
  const weights = [0, 0];
  for (const [cell, weight] of [[low, 1 - (at - low)], [low + 1, at - low]]) {
    if (cell >= 0 && cell < DESCRIPTOR_SIDE) weights[cell - first] += weight;
  }
  const fine = { first, weights };
  const middle = halved(fine, DESCRIPTOR_SIDE / 2);
  return [fine, middle, halved(middle, DESCRIPTOR_SIDE / 4)];
}

/** The same sample from the map of half the size, `side`: every cell blends two of its cells. */
function halved(taps: AxisTaps, side: number): AxisTaps {
  const source = (cell: number) => Math.min(Math.max((cell + 0.5) / 2 - 0.5, 0), side - 1);
  const first = Math.min(Math.floor(source(taps.first)), side - 3);
  const weights = [0, 0, 0];
  taps.weights.forEach((weight, k) => {
    const at = source(taps.first + k);
    const cell = Math.floor(at);
    weights[cell - first] += weight * (1 - (at - cell));
    if (at > cell) weights[cell + 1 - first] += weight * (at - cell);
  });
  return { first, weights };
}

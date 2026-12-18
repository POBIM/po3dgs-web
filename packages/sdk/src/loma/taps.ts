// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py: axis_taps, build_descriptor).

/** Input side of the descriptor network, and the side of its coarse descriptor map. */
export const DESCRIPTOR_SIDE = 784;
const COARSE_SIDE = DESCRIPTOR_SIDE / 2;

/** Which cells of the two maps every keypoint samples, and their weights. */
export interface DescriptorTaps {
  /** 4 cells of the 784 x 784 map per keypoint. */
  fineIndex: Int32Array;
  fineWeight: Float32Array;
  /** 16 cells of the 392 x 392 map per keypoint. */
  coarseIndex: Int32Array;
  coarseWeight: Float32Array;
  /** Summed fine weights per keypoint: 1, less where cells lie outside the map. */
  inside: Float32Array;
}

/**
 * `GridSample` (bilinear, zeros outside, align_corners = 0) of the fine map, and of the coarse map
 * enlarged twice by a half-pixel bilinear `Resize`, for points in [-1, 1].
 */
export function descriptorTaps(points: Float32Array): DescriptorTaps {
  const count = points.length / 2;
  const taps: DescriptorTaps = {
    fineIndex: new Int32Array(count * 4),
    fineWeight: new Float32Array(count * 4),
    coarseIndex: new Int32Array(count * 16),
    coarseWeight: new Float32Array(count * 16),
    inside: new Float32Array(count),
  };
  let [fine, coarse] = [0, 0];
  for (let k = 0; k < count; k++) {
    const xs = corners(points[2 * k]);
    const ys = corners(points[2 * k + 1]);
    let inside = 0;
    for (const y of ys) {
      for (const x of xs) {
        const weight = y.weight * x.weight;
        inside += weight;
        taps.fineIndex[fine] = y.cell * DESCRIPTOR_SIDE + x.cell;
        taps.fineWeight[fine++] = weight;
        for (const v of y.coarse) {
          for (const u of x.coarse) {
            taps.coarseIndex[coarse] = v.cell * COARSE_SIDE + u.cell;
            taps.coarseWeight[coarse++] = weight * v.weight * u.weight;
          }
        }
      }
    }
    taps.inside[k] = inside;
  }
  return taps;
}

/** The two fine cells around a coordinate in [-1, 1], each with the two coarse cells it blends. */
function corners(coordinate: number) {
  const at = ((coordinate + 1) * DESCRIPTOR_SIDE - 1) / 2;
  const low = Math.floor(at);
  return [
    { corner: low, weight: 1 - (at - low) },
    { corner: low + 1, weight: at - low },
  ].map(({ corner, weight }) => {
    const cell = Math.min(Math.max(corner, 0), DESCRIPTOR_SIDE - 1);
    const source = Math.min(Math.max((cell + 0.5) / 2 - 0.5, 0), COARSE_SIDE - 1);
    const first = Math.floor(source);
    return {
      cell,
      weight: corner === cell ? weight : 0,
      coarse: [
        { cell: first, weight: 1 - (source - first) },
        { cell: Math.min(first + 1, COARSE_SIDE - 1), weight: source - first },
      ],
    };
  });
}

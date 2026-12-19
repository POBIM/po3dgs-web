// SPDX-License-Identifier: Apache-2.0
// Thresholds and classes adapted from the PO3DGS desktop app (PO3DGS/src/engine/masks/{mod,yolo}.rs).
/**
 * How a photo goes into the network, and what its numbers mean. Nothing else knows which network
 * runs: another one needs a `MaskModel` of its own and the files it was converted to.
 */
import type { Findings, FoundObject, ObjectKind, Probability } from "./types";

/** Lowest score of an object that is taken out. */
export const OBJECT_SCORE = 0.45;
/** Bags and umbrellas count from this score, when they touch a person. */
export const CARRIED_SCORE = 0.3;

/** Numbers the network returned, read back from the graphics card. It takes FP16 and returns FP32. */
export interface Output {
  dims: readonly number[];
  data: Float32Array;
}

export interface MaskModel {
  /** Side of the square the network takes, in pixels. The photo keeps its shape; the rest is black. */
  side: number;
  mean: readonly number[];
  std: readonly number[];
  /** `used` is the part of the square that shows the photo, as shares of its width and height. */
  read(outputs: Record<string, Output>, used: readonly [number, number]): Findings;
}

const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

/**
 * The part of a map that shows the photo, as probabilities. With `box` (shares of the photo) only
 * the cells around it, so that a small object costs little later.
 */
function cut(
  value: (cell: number) => number,
  width: number,
  height: number,
  used: readonly [number, number],
  box: readonly number[] = [0, 0, 1, 1]
): Probability | null {
  const [w, h] = [used[0] * width, used[1] * height];
  const x0 = Math.max(Math.floor(box[0] * w) - 1, 0);
  const y0 = Math.max(Math.floor(box[1] * h) - 1, 0);
  const x1 = Math.min(Math.ceil(box[2] * w) + 1, Math.ceil(w));
  const y1 = Math.min(Math.ceil(box[3] * h) + 1, Math.ceil(h));
  if (x1 <= x0 || y1 <= y0) return null;
  const data = new Float32Array((x1 - x0) * (y1 - y0));
  for (let y = y0, o = 0; y < y1; y++) for (let x = x0; x < x1; x++) data[o++] = value(y * width + x);
  return { area: [x0 / w, y0 / h, x1 / w, y1 / h], width: x1 - x0, height: y1 - y0, data };
}

/** The kinds of the classes in COCO's list of 80, with which its panoptic classes begin. */
const KINDS: Record<number, ObjectKind> = { 0: "person", 24: "carried", 25: "carried", 26: "carried", 28: "carried" };
for (const id of [1, 2, 3, 5, 6, 7, 8]) KINDS[id] = "vehicle"; // bicycle, car, motorcycle, bus, train, truck, boat
for (let id = 14; id <= 23; id++) KINDS[id] = "animal"; // bird to giraffe
/** "sky-other-merged" in COCO's panoptic classes. */
const SKY = 119;

/**
 * EoMT trained on COCO panoptic: 200 queries, each a class and a mask. People, vehicles, animals
 * and the sky come from one run. The small, base and large versions differ only in their files.
 */
export const eomt: MaskModel = {
  side: 640,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  read({ classes, masks }, used) {
    const [queries, kinds] = classes.dims;
    const [height, width] = masks.dims.slice(-2);
    const cells = width * height;
    const objects: FoundObject[] = [];
    const sky: { weight: number; at: number }[] = [];
    for (let q = 0; q < queries; q++) {
      const scores = classes.data.subarray(q * kinds, (q + 1) * kinds);
      if (scores[SKY] > 0.05) sky.push({ weight: scores[SKY], at: q * cells });
      let best = 0;
      for (let c = 1; c < kinds; c++) if (scores[c] > scores[best]) best = c;
      const kind = KINDS[best];
      if (!kind || scores[best] < (kind === "carried" ? CARRIED_SCORE : OBJECT_SCORE)) continue;
      // The network gives no box: it is where the mask is.
      const at = q * cells;
      let [x0, y0, x1, y1] = [width, height, 0, 0];
      for (let y = 0; y < Math.ceil(used[1] * height); y++) {
        for (let x = 0; x < Math.ceil(used[0] * width); x++) {
          if (masks.data[at + y * width + x] <= 0) continue;
          [x0, y0, x1, y1] = [Math.min(x0, x), Math.min(y0, y), Math.max(x1, x + 1), Math.max(y1, y + 1)];
        }
      }
      const box = [x0 / (used[0] * width), y0 / (used[1] * height), x1 / (used[0] * width), y1 / (used[1] * height)];
      const shape = x1 > x0 ? cut((i) => sigmoid(masks.data[at + i]), width, height, used, box) : null;
      if (shape) objects.push({ kind, score: scores[best], shape });
    }
    const probability = (i: number) => {
      let sum = 0;
      for (const { weight, at } of sky) sum += weight * sigmoid(masks.data[at + i]);
      return Math.min(sum, 1);
    };
    return { objects, sky: sky.length > 0 ? cut(probability, width, height, used) : null };
  },
};

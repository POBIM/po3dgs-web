// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs: detector_size, planes_into).
import type { RgbaImage } from "./types";

/** RGB pixels, row by row. */
export interface RgbImage {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Image size the detector runs at: the long side is at most `maxImageSize`, never enlarged. */
export function detectorSize(width: number, height: number, maxImageSize: number): [number, number] {
  const ratio = Math.min(maxImageSize / Math.max(width, height), 1);
  return [Math.round(width * ratio), Math.round(height * ratio)];
}

/** For every output pixel of one axis: the two source cells and the weight of the second. */
function axis(from: number, to: number) {
  const first = new Int32Array(to);
  const second = new Int32Array(to);
  const weight = new Float64Array(to);
  for (let i = 0; i < to; i++) {
    const at = Math.max(((i + 0.5) * from) / to - 0.5, 0);
    const cell = Math.floor(at);
    first[i] = Math.min(cell, from - 1);
    second[i] = Math.min(cell + 1, from - 1);
    weight[i] = at - cell;
  }
  return { first, second, weight };
}

/** Bilinear resize at pixel centres, rounded to bytes. `channels` is 4 for RGBA input, 3 for RGB. */
export function resizeRgb(image: RgbaImage, channels: 3 | 4, width: number, height: number): RgbImage {
  const { data } = image;
  const out = new Uint8Array(width * height * 3);
  const xs = axis(image.width, width);
  const ys = axis(image.height, height);
  const stride = image.width * channels;
  for (let y = 0, o = 0; y < height; y++) {
    const top = ys.first[y] * stride;
    const bottom = ys.second[y] * stride;
    const fy = ys.weight[y];
    for (let x = 0; x < width; x++) {
      const left = xs.first[x] * channels;
      const right = xs.second[x] * channels;
      const fx = xs.weight[x];
      const w00 = (1 - fx) * (1 - fy);
      const w01 = fx * (1 - fy);
      const w10 = (1 - fx) * fy;
      const w11 = fx * fy;
      for (let c = 0; c < 3; c++) {
        const value =
          w00 * data[top + left + c] + w01 * data[top + right + c] + w10 * data[bottom + left + c] + w11 * data[bottom + right + c];
        out[o++] = Math.floor(value + 0.5);
      }
    }
  }
  return { width, height, data: out };
}

const scratch = new DataView(new ArrayBuffer(4));

/** The bits of the FP16 number nearest to `value` (ties to even). */
export function halfBits(value: number): number {
  scratch.setFloat32(0, value);
  const bits = scratch.getUint32(0);
  const sign = (bits >>> 16) & 0x8000;
  const magnitude = Math.abs(Math.fround(value));
  if (Number.isNaN(magnitude)) return 0x7e00;
  if (magnitude >= 65520) return sign | 0x7c00;
  const exponent = Math.max(((bits >>> 23) & 0xff) - 127, -14);
  const scaled = magnitude * 2 ** (10 - exponent);
  const whole = Math.floor(scaled);
  const rest = scaled - whole;
  const mantissa = whole + (rest > 0.5 || (rest === 0.5 && whole % 2 === 1) ? 1 : 0);
  // A mantissa of 1024 or more carries the implicit bit into the exponent field.
  return sign | (((exponent + 14) << 10) + mantissa);
}

export interface Normalization {
  mean: readonly number[];
  std: readonly number[];
}
/** The detector graph starts after its ImageNet normalization. */
export const DETECTOR_NORMALIZATION: Normalization = { mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] };
export const DESCRIPTOR_NORMALIZATION: Normalization = { mean: [0, 0, 0], std: [1, 1, 1] };

/** FP16 planes (3 x height x width) of (byte / 255 - mean) / std. */
export function halfPlanes(image: RgbImage, { mean, std }: Normalization): Uint16Array {
  const cells = image.width * image.height;
  const out = new Uint16Array(cells * 3);
  for (let c = 0; c < 3; c++) {
    const table = Uint16Array.from({ length: 256 }, (_, v) => halfBits((v / 255 - mean[c]) / std[c]));
    for (let i = 0, o = c * cells, p = c; i < cells; i++, p += 3) out[o + i] = table[image.data[p]];
  }
  return out;
}

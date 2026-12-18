// SPDX-License-Identifier: MIT
/** Orders splats so that neighbours in the file are neighbours in the scene, which packs better. */
import type { SplatTable } from "./ply";

/** Squeezes far values together and keeps the sign; positions are stored this way. */
export const squeeze = (x: number) => Math.sign(x) * Math.log(Math.abs(x) + 1);

/** Smallest and largest squeezed position along each axis. */
export function squeezedBounds(table: SplatTable, rows: Uint32Array): { mins: number[]; maxs: number[] } {
  const mins = [Infinity, Infinity, Infinity];
  const maxs = [-Infinity, -Infinity, -Infinity];
  const { data, stride, position } = table;
  for (let a = 0; a < 3; a++) {
    for (let i = 0; i < rows.length; i++) {
      const v = data[rows[i] * stride + position[a]];
      if (v < mins[a]) mins[a] = v;
      if (v > maxs[a]) maxs[a] = v;
    }
  }
  return { mins: mins.map(squeeze), maxs: maxs.map(squeeze) };
}

/** Puts two zero bits between the lowest 8 bits. */
function spread(x: number): number {
  x = (x | (x << 8)) & 0x00f00f;
  x = (x | (x << 4)) & 0x0c30c3;
  return (x | (x << 2)) & 0x249249;
}

/** Sorts `rows` along a Morton (Z-order) curve through the scene, 16 bits an axis. */
export function sortAlongCurve(table: SplatTable, rows: Uint32Array<ArrayBuffer>, mins: number[], maxs: number[]): Uint32Array<ArrayBuffer> {
  const { data, stride, position } = table;
  const n = rows.length;
  const scale = mins.map((min, a) => (maxs[a] > min ? 65535 / (maxs[a] - min) : 0));
  let from = rows;
  let to: Uint32Array<ArrayBuffer> = new Uint32Array(n);
  const keys = new Uint32Array(n);
  let sorted = new Uint32Array(n);
  let current = keys;
  // The low half of the key first, then the high half; each in two passes of 12 bits.
  for (const shift of [0, 8]) {
    for (let i = 0; i < n; i++) {
      const row = from[i] * stride;
      let key = 0;
      for (let a = 0; a < 3; a++) {
        const q = Math.round((squeeze(data[row + position[a]]) - mins[a]) * scale[a]);
        key |= spread((q >> shift) & 255) << a;
      }
      current[i] = key;
    }
    for (const digit of [0, 12]) {
      const starts = new Uint32Array(4097);
      for (let i = 0; i < n; i++) starts[((current[i] >>> digit) & 4095) + 1]++;
      for (let d = 0; d < 4096; d++) starts[d + 1] += starts[d];
      for (let i = 0; i < n; i++) {
        const at = starts[(current[i] >>> digit) & 4095]++;
        to[at] = from[i];
        sorted[at] = current[i];
      }
      [from, to] = [to, from];
      [current, sorted] = [sorted, current];
    }
  }
  return from;
}

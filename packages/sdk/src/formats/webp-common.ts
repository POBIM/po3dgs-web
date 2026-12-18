// SPDX-License-Identifier: MIT
/** What the WebP lossless reader and writer share, from RFC 9649, section 3. */

/** The order in which the lengths of the code-length code are stored. */
export const CODE_LENGTH_ORDER = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/** Distances 1 to 120 mean a pixel nearby: so many to the left, so many rows up. */
export const NEAR_DISTANCES: readonly (readonly [number, number])[] = [
  [0, 1], [1, 0], [1, 1], [-1, 1], [0, 2], [2, 0], [1, 2], [-1, 2], [2, 1], [-2, 1], [2, 2], [-2, 2], [0, 3], [3, 0],
  [1, 3], [-1, 3], [3, 1], [-3, 1], [2, 3], [-2, 3], [3, 2], [-3, 2], [0, 4], [4, 0], [1, 4], [-1, 4], [4, 1],
  [-4, 1], [3, 3], [-3, 3], [2, 4], [-2, 4], [4, 2], [-4, 2], [0, 5], [3, 4], [-3, 4], [4, 3], [-4, 3], [5, 0],
  [1, 5], [-1, 5], [5, 1], [-5, 1], [2, 5], [-2, 5], [5, 2], [-5, 2], [4, 4], [-4, 4], [3, 5], [-3, 5], [5, 3],
  [-5, 3], [0, 6], [6, 0], [1, 6], [-1, 6], [6, 1], [-6, 1], [2, 6], [-2, 6], [6, 2], [-6, 2], [4, 5], [-4, 5],
  [5, 4], [-5, 4], [3, 6], [-3, 6], [6, 3], [-6, 3], [0, 7], [7, 0], [1, 7], [-1, 7], [5, 5], [-5, 5], [7, 1],
  [-7, 1], [4, 6], [-4, 6], [6, 4], [-6, 4], [2, 7], [-2, 7], [7, 2], [-7, 2], [3, 7], [-3, 7], [7, 3], [-7, 3],
  [5, 6], [-5, 6], [6, 5], [-6, 5], [8, 0], [4, 7], [-4, 7], [7, 4], [-7, 4], [8, 1], [8, 2], [6, 6], [-6, 6],
  [8, 3], [5, 7], [-5, 7], [7, 5], [-7, 5], [8, 4], [6, 7], [-6, 7], [7, 6], [-7, 6], [8, 5], [7, 7], [-7, 7],
  [8, 6], [8, 7],
];

// Pixels are 0xAARRGGBB; these work on all four bytes of two pixels at once.

const average = (a: number, b: number) => (((a ^ b) & 0xfefefefe) >>> 1) + (a & b);

const clamp = (x: number) => (x < 0 ? 0 : x > 255 ? 255 : x);

/** L + T - TL, byte by byte. */
function clampedSum(a: number, b: number, c: number): number {
  return (clamp((a >>> 24) + (b >>> 24) - (c >>> 24)) << 24)
    | (clamp(((a >> 16) & 255) + ((b >> 16) & 255) - ((c >> 16) & 255)) << 16)
    | (clamp(((a >> 8) & 255) + ((b >> 8) & 255) - ((c >> 8) & 255)) << 8)
    | clamp((a & 255) + (b & 255) - (c & 255));
}

/** a + (a - b) / 2, byte by byte. */
function clampedHalf(a: number, b: number): number {
  let out = 0;
  for (let shift = 0; shift < 32; shift += 8) {
    const x = (a >>> shift) & 255;
    out |= clamp(x + Math.trunc((x - ((b >>> shift) & 255)) / 2)) << shift;
  }
  return out;
}

/** L or T, whichever is nearer to L + T - TL over all bytes. */
function select(left: number, top: number, corner: number): number {
  let toLeft = 0;
  let toTop = 0;
  for (let shift = 0; shift < 32; shift += 8) {
    const c = (corner >>> shift) & 255;
    toLeft += Math.abs(((top >>> shift) & 255) - c);
    toTop += Math.abs(((left >>> shift) & 255) - c);
  }
  return toLeft < toTop ? left : top;
}

/** What a pixel is expected to be, from those to the left, above, and above left and right. */
export function predict(mode: number, L: number, T: number, TL: number, TR: number): number {
  switch (mode) {
    case 1: return L;
    case 2: return T;
    case 3: return TR;
    case 4: return TL;
    case 5: return average(average(L, TR), T);
    case 6: return average(L, TL);
    case 7: return average(L, T);
    case 8: return average(TL, T);
    case 9: return average(T, TR);
    case 10: return average(average(L, TL), average(T, TR));
    case 11: return select(L, T, TL);
    case 12: return clampedSum(L, T, TL);
    case 13: return clampedHalf(average(L, T), TL);
    default: return 0xff000000;
  }
}

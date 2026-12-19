// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app (PO3DGS/src/engine/masks/{pixels,morph,guided}.rs).
/**
 * The image operations the desktop app cleans its masks with. Masks hold 0 for "no" and anything
 * else for "yes"; planes of numbers hold one value per pixel, row by row.
 */
import type { RgbaImage } from "./types";

interface Taps {
  first: Int32Array;
  second: Int32Array;
  /** Weight of the second cell. */
  weight: Float32Array;
}

/** For every output pixel of one axis: the two source cells around its centre. */
function linearTaps(from: number, to: number): Taps {
  const taps = { first: new Int32Array(to), second: new Int32Array(to), weight: new Float32Array(to) };
  for (let i = 0; i < to; i++) {
    const at = Math.min(Math.max(((i + 0.5) * from) / to - 0.5, 0), from - 1);
    const cell = Math.floor(at);
    taps.first[i] = cell;
    taps.second[i] = Math.min(cell + 1, from - 1);
    taps.weight[i] = at - cell;
  }
  return taps;
}

/** A rectangle in pixels; `x1` and `y1` are just outside it. */
export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Share of every source pixel in each output pixel of one axis. */
function areaTaps(from: number, to: number) {
  const start = new Int32Array(to + 1);
  const cells: number[] = [];
  const weights: number[] = [];
  const scale = from / to;
  for (let i = 0; i < to; i++) {
    const [a, b] = [i * scale, Math.min((i + 1) * scale, from)];
    for (let cell = Math.floor(a); cell < b; cell++) {
      const share = Math.min(cell + 1, b) - Math.max(cell, a);
      if (share < 1e-6) continue;
      cells.push(cell);
      weights.push(share / (b - a));
    }
    start[i + 1] = cells.length;
  }
  return { start, cells: Int32Array.from(cells), weights: Float32Array.from(weights) };
}

/** Red, green and blue of a part of the photo from 0 to 1, shrunk by averaging. */
function shrinkToPlanes(photo: RgbaImage, box: Box, width: number, height: number): [Float32Array, Float32Array, Float32Array] {
  const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
  const xs = areaTaps(w, width);
  const ys = areaTaps(h, height);
  const planes: [Float32Array, Float32Array, Float32Array] = [
    new Float32Array(width * height),
    new Float32Array(width * height),
    new Float32Array(width * height),
  ];
  const row = new Float32Array(width * 3);
  for (let y = 0; y < height; y++) {
    for (let t = ys.start[y]; t < ys.start[y + 1]; t++) {
      const line = ((box.y0 + ys.cells[t]) * photo.width + box.x0) * 4;
      row.fill(0);
      for (let x = 0; x < width; x++) {
        for (let s = xs.start[x]; s < xs.start[x + 1]; s++) {
          const at = line + xs.cells[s] * 4;
          const weight = xs.weights[s];
          row[3 * x] += photo.data[at] * weight;
          row[3 * x + 1] += photo.data[at + 1] * weight;
          row[3 * x + 2] += photo.data[at + 2] * weight;
        }
      }
      const share = ys.weights[t] / 255;
      for (let x = 0, o = y * width; x < width; x++, o++) {
        planes[0][o] += row[3 * x] * share;
        planes[1][o] += row[3 * x + 1] * share;
        planes[2][o] += row[3 * x + 2] * share;
      }
    }
  }
  return planes;
}

/** The photo as RGB bytes, shrunk by averaging. */
export function shrink(photo: RgbaImage, width: number, height: number): Uint8Array {
  const planes = shrinkToPlanes(photo, { x0: 0, y0: 0, x1: photo.width, y1: photo.height }, width, height);
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) for (let c = 0; c < 3; c++) out[3 * i + c] = Math.round(planes[c][i] * 255);
  return out;
}

/** Mean of the window of `2 * radius + 1` around every pixel, clipped at the edges. */
function boxMean(plane: Float32Array, width: number, height: number, radius: number): Float32Array {
  const across = new Float32Array(width * height);
  const sums = new Float64Array(width + 1);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) sums[x + 1] = sums[x] + plane[row + x];
    for (let x = 0; x < width; x++) {
      const [a, b] = [Math.max(x - radius, 0), Math.min(x + radius + 1, width)];
      across[row + x] = (sums[b] - sums[a]) / (b - a);
    }
  }
  // Down the columns with one running sum per column, so that memory is read row by row.
  const out = new Float32Array(width * height);
  const column = new Float64Array(width);
  let [from, to] = [0, 0];
  for (let y = 0; y < height; y++) {
    for (const end = Math.min(y + radius + 1, height); to < end; to++) {
      for (let x = 0, i = to * width; x < width; x++, i++) column[x] += across[i];
    }
    for (const start = Math.max(y - radius, 0); from < start; from++) {
      for (let x = 0, i = from * width; x < width; x++, i++) column[x] -= across[i];
    }
    for (let x = 0, o = y * width; x < width; x++, o++) out[o] = column[x] / (to - from);
  }
  return out;
}

const times = (a: Float32Array, b: Float32Array) => {
  const out = new Float32Array(a.length);
  for (let i = 0; i < out.length; i++) out[i] = a[i] * b[i];
  return out;
};

export interface GuidedOptions {
  radius: number;
  /** How much contrast counts as an edge: smaller follows fainter ones. */
  eps: number;
  /** Long side at which the filter is solved; the result has the size of `box` all the same. */
  workSize: number;
}

/**
 * Moves the soft edge of a coarse probability map onto the edges in the photo (the fast guided
 * filter of He and Sun, 2015, with the colours of the photo as the guide). `probability` gives the
 * map over `box` at the size the filter works at; the result has one value per pixel of `box`.
 */
export function guidedFilter(
  photo: RgbaImage,
  box: Box,
  probability: (width: number, height: number) => Float32Array,
  { radius, eps, workSize }: GuidedOptions
): Float32Array {
  const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
  const scale = Math.min(1, workSize / Math.max(w, h));
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  const mean = (plane: Float32Array) => boxMean(plane, width, height, radius);

  const [r, g, b] = shrinkToPlanes(photo, box, width, height);
  const p = probability(width, height);
  const [mr, mg, mb, mp] = [mean(r), mean(g), mean(b), mean(p)];
  const [rp, gp, bp] = [mean(times(r, p)), mean(times(g, p)), mean(times(b, p))];
  const [rr, rg, rb] = [mean(times(r, r)), mean(times(r, g)), mean(times(r, b))];
  const [gg, gb, bb] = [mean(times(g, g)), mean(times(g, b)), mean(times(b, b))];

  // In every window the mask is a linear function of the colour: solve for its four numbers.
  const n = width * height;
  const [ar, ag, ab, offset] = [new Float32Array(n), new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    const covR = rp[i] - mr[i] * mp[i];
    const covG = gp[i] - mg[i] * mp[i];
    const covB = bp[i] - mb[i] * mp[i];
    const vrr = rr[i] - mr[i] * mr[i] + eps;
    const vrg = rg[i] - mr[i] * mg[i];
    const vrb = rb[i] - mr[i] * mb[i];
    const vgg = gg[i] - mg[i] * mg[i] + eps;
    const vgb = gb[i] - mg[i] * mb[i];
    const vbb = bb[i] - mb[i] * mb[i] + eps;
    const c00 = vgg * vbb - vgb * vgb;
    const c01 = vrb * vgb - vrg * vbb;
    const c02 = vrg * vgb - vrb * vgg;
    const c11 = vrr * vbb - vrb * vrb;
    const c12 = vrb * vrg - vrr * vgb;
    const c22 = vrr * vgg - vrg * vrg;
    const inverse = 1 / Math.max(vrr * c00 + vrg * c01 + vrb * c02, 1e-12);
    ar[i] = (c00 * covR + c01 * covG + c02 * covB) * inverse;
    ag[i] = (c01 * covR + c11 * covG + c12 * covB) * inverse;
    ab[i] = (c02 * covR + c12 * covG + c22 * covB) * inverse;
    offset[i] = mp[i] - (ar[i] * mr[i] + ag[i] * mg[i] + ab[i] * mb[i]);
  }
  const [kr, kg, kb, k0] = [mean(ar), mean(ag), mean(ab), mean(offset)];

  // The four numbers change slowly, so they are read between cells for every pixel of the photo.
  const xs = linearTaps(width, w);
  const ys = linearTaps(height, h);
  const out = new Float32Array(w * h);
  for (let y = 0, o = 0; y < h; y++) {
    const top = ys.first[y] * width;
    const bottom = ys.second[y] * width;
    const fy = ys.weight[y];
    let at = ((box.y0 + y) * photo.width + box.x0) * 4;
    for (let x = 0; x < w; x++, o++, at += 4) {
      const fx = xs.weight[x];
      const [i00, i01] = [top + xs.first[x], top + xs.second[x]];
      const [i10, i11] = [bottom + xs.first[x], bottom + xs.second[x]];
      const w00 = (1 - fx) * (1 - fy);
      const w01 = fx * (1 - fy);
      const w10 = (1 - fx) * fy;
      const w11 = fx * fy;
      out[o] =
        k0[i00] * w00 + k0[i01] * w01 + k0[i10] * w10 + k0[i11] * w11 +
        ((kr[i00] * w00 + kr[i01] * w01 + kr[i10] * w10 + kr[i11] * w11) * photo.data[at] +
          (kg[i00] * w00 + kg[i01] * w01 + kg[i10] * w10 + kg[i11] * w11) * photo.data[at + 1] +
          (kb[i00] * w00 + kb[i01] * w01 + kb[i10] * w10 + kb[i11] * w11) * photo.data[at + 2]) / 255;
    }
  }
  return out;
}

/** The highest (or lowest) value of the 3 x 3 pixels around each. */
function extreme3(plane: Float32Array, width: number, height: number, sign: 1 | -1): Float32Array {
  const out = new Float32Array(plane.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let best = -Infinity;
      for (let yy = Math.max(y - 1, 0); yy < Math.min(y + 2, height); yy++) {
        for (let xx = Math.max(x - 1, 0); xx < Math.min(x + 2, width); xx++) best = Math.max(best, sign * plane[yy * width + xx]);
      }
      out[y * width + x] = sign * best;
    }
  }
  return out;
}

/** Closes gaps one pixel wide. */
export function close3(plane: Float32Array, width: number, height: number): Float32Array {
  return extreme3(extreme3(plane, width, height, 1), width, height, -1);
}

/** Grows a mask in place by a disc of `radius` pixels. */
export function dilateDisc(mask: Uint8Array, width: number, height: number, radius: number): void {
  if (radius < 1) return;
  // For every pixel the distance to the next marked one in its row, then a look at the rows around.
  const far = radius + 1;
  const distance = new Uint8Array(mask.length).fill(far);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0, d = far; x < width; x++) {
      d = mask[row + x] ? 0 : Math.min(d + 1, far);
      distance[row + x] = d;
    }
    for (let x = width - 1, d = far; x >= 0; x--) {
      d = mask[row + x] ? 0 : Math.min(d + 1, far);
      if (d < distance[row + x]) distance[row + x] = d;
    }
  }
  for (let dy = -radius; dy <= radius; dy++) {
    const reach = Math.floor(Math.sqrt(radius * radius - dy * dy));
    for (let y = Math.max(0, -dy); y < Math.min(height, height - dy); y++) {
      for (let x = 0, o = y * width, i = (y + dy) * width; x < width; x++, o++, i++) if (distance[i] <= reach) mask[o] = 255;
    }
  }
}

/** Clears connected areas (also across corners) of fewer than `minArea` pixels. */
export function keepLargeAreas(mask: Uint8Array, width: number, height: number, minArea: number): void {
  const seen = new Uint8Array(mask.length);
  const area = new Int32Array(mask.length);
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue;
    seen[start] = 1;
    area[0] = start;
    let count = 1;
    for (let k = 0; k < count; k++) {
      const x = area[k] % width;
      const y = (area[k] - x) / width;
      for (let yy = Math.max(y - 1, 0); yy < Math.min(y + 2, height); yy++) {
        for (let xx = Math.max(x - 1, 0); xx < Math.min(x + 2, width); xx++) {
          const j = yy * width + xx;
          if (!mask[j] || seen[j]) continue;
          seen[j] = 1;
          area[count++] = j;
        }
      }
    }
    if (count < minArea) for (let k = 0; k < count; k++) mask[area[k]] = 0;
  }
}

/** Fills gaps of at most `maxArea` pixels that the mask encloses, such as a dark strap across a coat. */
export function fillHoles(mask: Uint8Array, width: number, height: number, maxArea: number): void {
  const seen = new Uint8Array(mask.length);
  const area = new Int32Array(mask.length);
  for (let start = 0; start < mask.length; start++) {
    if (mask[start] || seen[start]) continue;
    seen[start] = 1;
    area[0] = start;
    let count = 1;
    let open = false;
    const visit = (j: number) => {
      if (mask[j] || seen[j]) return;
      seen[j] = 1;
      area[count++] = j;
    };
    for (let k = 0; k < count; k++) {
      const i = area[k];
      const x = i % width;
      const y = (i - x) / width;
      if (x === 0 || y === 0 || x === width - 1 || y === height - 1) open = true;
      if (x > 0) visit(i - 1);
      if (x < width - 1) visit(i + 1);
      if (y > 0) visit(i - width);
      if (y < height - 1) visit(i + width);
    }
    if (!open && count <= maxArea) for (let k = 0; k < count; k++) mask[area[k]] = 255;
  }
}

// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app (PO3DGS/src/engine/masks/{pixels,morph,guided}.rs).
/**
 * The image operations the desktop app cleans its masks with. Masks hold 0 for "no" and 255 for
 * "yes"; planes of numbers hold one value per pixel, row by row.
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

/** Red, green and blue of a part of a photo from 0 to 1, at a smaller size. */
export interface Planes {
  width: number;
  height: number;
  colors: [Float32Array, Float32Array, Float32Array];
}

const whole = ({ width, height }: { width: number; height: number }): Box => ({ x0: 0, y0: 0, x1: width, y1: height });

/** A part of the photo, shrunk by averaging. */
export function shrinkToPlanes(photo: RgbaImage, width: number, height: number, box = whole(photo)): Planes {
  const { data } = photo;
  const xs = areaTaps(box.x1 - box.x0, width);
  const ys = areaTaps(box.y1 - box.y0, height);
  const colors: Planes["colors"] = [new Float32Array(width * height), new Float32Array(width * height), new Float32Array(width * height)];
  const [red, green, blue] = colors;
  for (let y = 0; y < height; y++) {
    for (let t = ys.start[y]; t < ys.start[y + 1]; t++) {
      const line = ((box.y0 + ys.cells[t]) * photo.width + box.x0) * 4;
      const share = ys.weights[t] / 255;
      for (let x = 0, s = 0, o = y * width; x < width; x++, o++) {
        let [r, g, b] = [0, 0, 0];
        for (const end = xs.start[x + 1]; s < end; s++) {
          const at = line + xs.cells[s] * 4;
          const weight = xs.weights[s];
          r += data[at] * weight;
          g += data[at + 1] * weight;
          b += data[at + 2] * weight;
        }
        red[o] += r * share;
        green[o] += g * share;
        blue[o] += b * share;
      }
    }
  }
  return { width, height, colors };
}

/** The colours as RGB bytes, in the upper left of a black picture of `side` x `side`. */
export function toBytes({ width, height, colors }: Planes, side: number): Uint8Array {
  const out = new Uint8Array(side * side * 3);
  for (let c = 0; c < 3; c++) {
    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0, o = y * side * 3 + c; x < width; x++, i++, o += 3) out[o] = Math.round(colors[c][i] * 255);
    }
  }
  return out;
}

/**
 * Mean of the window of `2 * radius + 1` around every pixel, clipped at the edges; with `factor` that
 * of the products of both. Most of the time a mask takes is spent here, so what is the same for all
 * pixels away from the edges stays out of the loops. `across` is memory to work in.
 */
function boxMean(width: number, height: number, radius: number, across: Float32Array, plane: Float32Array, factor?: Float32Array): Float32Array {
  const sums = new Float64Array(width + 1);
  // The pixels whose window is whole.
  const from = Math.min(radius, width);
  const to = Math.max(width - radius, from);
  const share = 1 / (2 * radius + 1);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    if (factor) for (let x = 0; x < width; x++) sums[x + 1] = sum += plane[row + x] * factor[row + x];
    else for (let x = 0; x < width; x++) sums[x + 1] = sum += plane[row + x];
    const clipped = (x: number) => {
      const [a, b] = [Math.max(x - radius, 0), Math.min(x + radius + 1, width)];
      across[row + x] = (sums[b] - sums[a]) / (b - a);
    };
    for (let x = 0; x < from; x++) clipped(x);
    for (let x = from, a = from - radius, b = from + radius + 1; x < to; x++, a++, b++) across[row + x] = (sums[b] - sums[a]) * share;
    for (let x = to; x < width; x++) clipped(x);
  }
  // Down the columns with one running sum per column, so that memory is read row by row.
  const out = new Float32Array(width * height);
  const column = new Float64Array(width);
  const add = (y: number, sign: 1 | -1) => {
    for (let x = 0, i = y * width; x < width; x++, i++) column[x] += sign * across[i];
  };
  for (let y = 0; y < Math.min(radius, height); y++) add(y, 1);
  for (let y = 0; y < height; y++) {
    const [enter, leave] = [y + radius, y - radius - 1];
    const o = y * width;
    if (enter < height && leave >= 0) {
      for (let x = 0, i = enter * width, j = leave * width; x < width; x++) {
        const sum = column[x] + across[i + x] - across[j + x];
        column[x] = sum;
        out[o + x] = sum * share;
      }
      continue;
    }
    if (enter < height) add(enter, 1);
    if (leave >= 0) add(leave, -1);
    const count = Math.min(enter + 1, height) - Math.max(leave + 1, 0);
    for (let x = 0; x < width; x++) out[o + x] = column[x] / count;
  }
  return out;
}

export interface GuidedOptions {
  radius: number;
  /** How much contrast counts as an edge: smaller follows fainter ones. */
  eps: number;
  /** Long side at which the filter is solved; the edge is as fine as the photo all the same. */
  workSize: number;
}

/** The size at which the filter is solved for a part of the photo of `w` x `h`. */
export function workingSize(w: number, h: number, workSize: number): [number, number] {
  const scale = Math.min(1, workSize / Math.max(w, h));
  return [Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))];
}

/**
 * Moves the soft edge of a coarse probability map onto the edges in the photo (the fast guided
 * filter of He and Sun, 2015, with the colours of the photo as the guide). `probability` gives the
 * map over `box` at the size the filter works at. Marks the pixels of `box` that come out above a
 * half in `mask`, which has the size of the photo. `guide` is `box` at the working size, where the
 * caller has that already.
 */
export function guidedFilter(
  photo: RgbaImage,
  box: Box,
  probability: (width: number, height: number) => Float32Array,
  { radius, eps, workSize }: GuidedOptions,
  mask = new Uint8Array(photo.width * photo.height),
  guide?: Planes
): Uint8Array {
  const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
  const [width, height] = workingSize(w, h, workSize);
  const across = new Float32Array(width * height);
  const mean = (plane: Float32Array, factor?: Float32Array) => boxMean(width, height, radius, across, plane, factor);

  const fits = guide?.width === width && guide.height === height;
  const [r, g, b] = (fits ? guide : shrinkToPlanes(photo, width, height, box)).colors;
  const p = probability(width, height);
  const [mr, mg, mb, mp] = [mean(r), mean(g), mean(b), mean(p)];
  const [rp, gp, bp] = [mean(r, p), mean(g, p), mean(b, p)];
  const [rr, rg, rb] = [mean(r, r), mean(r, g), mean(r, b)];
  const [gg, gb, bb] = [mean(g, g), mean(g, b), mean(b, b)];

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

  markAboveHalf(photo, box, { width, height, factors: [kr, kg, kb, k0] }, mask);
  return mask;
}

/** For every cell the numbers that red, green and blue are multiplied with, and what is added. */
interface Factors {
  width: number;
  height: number;
  factors: [Float32Array, Float32Array, Float32Array, Float32Array];
}

/** Far more than rounding can change a result by. */
const ROUNDING = 1e-3;

/**
 * Marks the pixels of `box` for which the sum of colours times factors is above a half. The factors
 * change slowly, so they are read between the cells. What a pixel comes to then lies between the
 * least and the most its four cells give for any colour, which settles most of the photo at once:
 * only near an edge every pixel is worked out.
 */
function markAboveHalf(photo: RgbaImage, box: Box, { width, height, factors: [kr, kg, kb, k0] }: Factors, mask: Uint8Array): void {
  const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
  const xs = linearTaps(width, w);
  const ys = linearTaps(height, h);
  const cells = width * height;
  const [least, most] = [new Float32Array(cells), new Float32Array(cells)];
  for (let i = 0; i < cells; i++) {
    least[i] = k0[i] + Math.min(kr[i], 0) + Math.min(kg[i], 0) + Math.min(kb[i], 0);
    most[i] = k0[i] + Math.max(kr[i], 0) + Math.max(kg[i], 0) + Math.max(kb[i], 0);
  }
  // Pixels next to each other that lie between the same cells: where they start, and which cells.
  const starts: number[] = [];
  for (let x = 0; x < w; x++) if (x === 0 || xs.first[x] !== xs.first[x - 1] || xs.second[x] !== xs.second[x - 1]) starts.push(x);
  starts.push(w);

  for (let y = 0; y < h; ) {
    const [top, bottom] = [ys.first[y] * width, ys.second[y] * width];
    let rows = y + 1;
    while (rows < h && ys.first[rows] * width === top && ys.second[rows] * width === bottom) rows++;
    for (let k = 0; k + 1 < starts.length; ) {
      const verdict = (at: number) => {
        const [a, b] = [xs.first[starts[at]], xs.second[starts[at]]];
        const [i00, i01, i10, i11] = [top + a, top + b, bottom + a, bottom + b];
        if (Math.max(most[i00], most[i01], most[i10], most[i11]) < 0.5 - ROUNDING) return "none";
        return Math.min(least[i00], least[i01], least[i10], least[i11]) > 0.5 + ROUNDING ? "all" : "some";
      };
      const kind = verdict(k);
      const from = starts[k++];
      while (k + 1 < starts.length && verdict(k) === kind) k++;
      const to = starts[k];
      if (kind === "none") continue;
      for (let yy = y; yy < rows; yy++) {
        const row = (box.y0 + yy) * photo.width + box.x0;
        if (kind === "all") {
          mask.fill(255, row + from, row + to);
          continue;
        }
        const fy = ys.weight[yy];
        for (let x = from, o = row + from; x < to; x++, o++) {
          const fx = xs.weight[x];
          const [i00, i01] = [top + xs.first[x], top + xs.second[x]];
          const [i10, i11] = [bottom + xs.first[x], bottom + xs.second[x]];
          const w00 = (1 - fx) * (1 - fy);
          const w01 = fx * (1 - fy);
          const w10 = (1 - fx) * fy;
          const w11 = fx * fy;
          const value =
            k0[i00] * w00 + k0[i01] * w01 + k0[i10] * w10 + k0[i11] * w11 +
            ((kr[i00] * w00 + kr[i01] * w01 + kr[i10] * w10 + kr[i11] * w11) * photo.data[o * 4] +
              (kg[i00] * w00 + kg[i01] * w01 + kg[i10] * w10 + kg[i11] * w11) * photo.data[o * 4 + 1] +
              (kb[i00] * w00 + kb[i01] * w01 + kb[i10] * w10 + kb[i11] * w11) * photo.data[o * 4 + 2]) / 255;
          if (value > 0.5) mask[o] = 255;
        }
      }
    }
    y = rows;
  }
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

/** Pixels of one value next to each other in a row: `from[i]` to just before `to[i]`, as places in the mask. */
export interface Runs {
  from: number[];
  to: number[];
  /** The first run of every row, and behind them the number of all runs. */
  rows: Int32Array;
}

/** What is marked in a mask, or what is not. Large areas of one value cost next to nothing. */
export function runsOf(mask: Uint8Array, width: number, height: number, value: 0 | 255): Runs {
  const [from, to]: [number[], number[]] = [[], []];
  const rows = new Int32Array(height + 1);
  let row = 0;
  for (let start = mask.indexOf(value); start >= 0; ) {
    const found = mask.indexOf(255 - value, start);
    const end = found < 0 ? mask.length : found;
    while (start < end) {
      const y = Math.floor(start / width);
      while (row < y) rows[++row] = from.length;
      from.push(start);
      start = Math.min(end, (y + 1) * width);
      to.push(start);
    }
    start = found < 0 ? -1 : mask.indexOf(value, end);
  }
  while (row < height) rows[++row] = from.length;
  return { from, to, rows };
}

/**
 * Joins the runs that touch: for each run the first of its area, and for that one the number of
 * pixels. With `corners` areas are also connected across the corners of pixels.
 */
function areasOf({ from, to, rows }: Runs, width: number, corners: boolean): { area: Int32Array; pixels: Int32Array } {
  const area = Int32Array.from(from, (_, i) => i);
  const first = (i: number) => {
    while (area[i] !== i) i = area[i] = area[area[i]];
    return i;
  };
  const reach = corners ? 1 : 0;
  for (let y = 1; y + 1 < rows.length; y++) {
    for (let above = rows[y - 1], i = rows[y]; above < rows[y] && i < rows[y + 1]; ) {
      const [aboveFrom, aboveTo] = [from[above] + width, to[above] + width];
      if (aboveFrom < to[i] + reach && from[i] < aboveTo + reach) {
        const [a, b] = [first(above), first(i)];
        area[Math.max(a, b)] = Math.min(a, b);
      }
      if (aboveTo < to[i]) above++;
      else i++;
    }
  }
  const pixels = new Int32Array(area.length);
  for (let i = 0; i < area.length; i++) pixels[(area[i] = first(i))] += to[i] - from[i];
  return { area, pixels };
}

/** Grows a mask in place by a disc of `radius` pixels. */
export function dilateDisc(mask: Uint8Array, width: number, height: number, radius: number): void {
  if (radius < 1) return;
  const { from, to, rows } = runsOf(mask, width, height, 255);
  for (let dy = -radius; dy <= radius; dy++) {
    const reach = Math.floor(Math.sqrt(radius * radius - dy * dy));
    for (let y = Math.max(0, -dy); y < Math.min(height, height - dy); y++) {
      const [left, right] = [(y + dy) * width, (y + dy + 1) * width];
      for (let i = rows[y]; i < rows[y + 1]; i++) {
        mask.fill(255, Math.max(from[i] + dy * width - reach, left), Math.min(to[i] + dy * width + reach, right));
      }
    }
  }
}

/** Clears connected areas (also across corners) of fewer than `minArea` pixels. */
export function keepLargeAreas(mask: Uint8Array, width: number, height: number, minArea: number): void {
  const runs = runsOf(mask, width, height, 255);
  const { area, pixels } = areasOf(runs, width, true);
  for (let i = 0; i < area.length; i++) if (pixels[area[i]] < minArea) mask.fill(0, runs.from[i], runs.to[i]);
}

/** Fills gaps of at most `maxArea` pixels that the mask encloses, such as a dark strap across a coat. */
export function fillHoles(mask: Uint8Array, width: number, height: number, maxArea: number): void {
  const runs = runsOf(mask, width, height, 0);
  const { area, pixels } = areasOf(runs, width, false);
  // What reaches the edge of the photo is no gap.
  const open = new Uint8Array(area.length);
  const { from, to, rows } = runs;
  for (let i = 0; i < area.length; i++) {
    if (i < rows[1] || i >= rows[height - 1] || from[i] % width === 0 || to[i] % width === 0) open[area[i]] = 1;
  }
  for (let i = 0; i < area.length; i++) if (!open[area[i]] && pixels[area[i]] <= maxArea) mask.fill(255, from[i], to[i]);
}

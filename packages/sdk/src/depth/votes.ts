// SPDX-License-Identifier: Apache-2.0
/** Keeps what several photos agree on: the depth of one photo alone may be wrong, and is where they see past it. */
import type { View } from "./views";

/** Pixels between those that may become points. */
export const GRID = 2;
/** Neighbours that differ by more than this share of the depth lie on an edge, where the depth is a mixture. */
const EDGE = 0.03;
/** By how much the depths of two photos may differ where they see the same surface, as a share. */
const SAME = 0.015;
/** From so many degrees apart two photos measure a surface; from one place they only repeat each other. */
export const APART = 0.3;

/** The depth of a view after it was fitted, in little memory. */
export interface Surface {
  /** `unit` divided by the depth; 0 where nothing is known. This changes evenly along a flat surface. */
  inverse: Uint16Array;
  unit: number;
}

export interface Sheet extends Surface {
  /** For every `GRID`th pixel of every `GRID`th row: its colour as red, green, blue, and 255 if it may become a point. */
  colors: Uint8Array;
}

const { abs, floor, max, min } = Math;

/** The value that so large a share of `values` lies below. */
export function quantile(values: ArrayLike<number>, share: number): number {
  const step = Math.ceil(values.length / 100_000);
  const some = Float32Array.from({ length: floor(values.length / step) }, (_, i) => values[i * step]).sort();
  return some[Math.min(some.length - 1, floor(share * some.length))];
}

export interface Limits {
  /** Pixels that the network is less sure of become no points. */
  confidence: number;
  /** Depth past which nothing was measured. */
  far: number;
}

/** `keep`: a byte for every pixel, 0 for those to leave out; all are kept, if not given. */
export function sheetOf(depth: Float32Array, confidence: Float32Array, rgba: Uint8Array, keep: Uint8Array | null, { width, height }: View, limits: Limits): Sheet {
  const nearest = quantile(depth, 0.001) / 2;
  const unit = nearest * 65535;
  const bytes = 2 * depth.length;
  // So that the threads that compare it with others need no copy, where the page may share memory.
  const inverse = new Uint16Array(globalThis.crossOriginIsolated ? new SharedArrayBuffer(bytes) : new ArrayBuffer(bytes));
  for (let i = 0; i < depth.length; i++) if (depth[i] > nearest && (!keep || keep[i])) inverse[i] = Math.round(unit / depth[i]);
  const [w, h] = [floor(width / GRID), floor(height / GRID)];
  const colors = new Uint8Array(4 * w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * width + x) * GRID;
      const d = depth[i];
      const flat = (!y || abs(d - depth[i - width]) < EDGE * d) && (!x || abs(d - depth[i - 1]) < EDGE * d);
      if (!(flat && inverse[i] && confidence[i] >= limits.confidence && d < limits.far)) continue;
      const to = 4 * (y * w + x);
      for (let c = 0; c < 3; c++) colors[to + c] = rgba[4 * i + c];
      colors[to + 3] = 255;
    }
  }
  return { inverse, unit, colors };
}

/** Points with a colour, and how many photos agree on each. */
export interface Cloud {
  points: Float32Array<ArrayBuffer>;
  colors: Uint8Array<ArrayBuffer>;
  /** How wide a pixel of the grid is at each point. */
  widths: Float32Array<ArrayBuffer>;
  votes: Uint8Array<ArrayBuffer>;
}

const room = (count: number): Cloud => ({ points: new Float32Array(3 * count), colors: new Uint8Array(3 * count), widths: new Float32Array(count), votes: new Uint8Array(count) });

/** All points of some clouds, in their order. */
export function join(clouds: Cloud[]): Cloud {
  const all = room(clouds.reduce((sum, { votes }) => sum + votes.length, 0));
  let count = 0;
  for (const { points, colors, widths, votes } of clouds) {
    all.points.set(points, 3 * count);
    all.colors.set(colors, 3 * count);
    all.widths.set(widths, count);
    all.votes.set(votes, count);
    count += votes.length;
  }
  return all;
}

/** A view and what is known of its depth. */
export interface Seen<S extends Surface = Surface> {
  view: View;
  sheet: S;
}

/**
 * The points of a view that another photo confirms, unless more photos see past them. Each is put
 * where those that agree see it on average.
 */
export function vote({ view: mine, sheet }: Seen<Sheet>, others: Seen[]): Cloud {
  const { width, height, fx, fy, cx, cy, rotation: r, center } = mine;
  const [w, h] = [floor(width / GRID), floor(height / GRID)];
  const most = Math.cos((APART * Math.PI) / 180) ** 2;
  const count = w * h;
  /** Where each pixel lies, seen from the camera; what the others add to it; and how they vote. */
  const ways = new Float64Array(3 * count);
  const moved = new Float64Array(3 * count);
  const [agree, apart, through] = [new Uint8Array(count), new Uint8Array(count), new Uint8Array(count)];
  const list = new Uint32Array(count);
  let pixels = 0;
  for (let y = 0, k = 0; y < h; y++) {
    for (let x = 0; x < w; x++, k++) {
      if (!sheet.colors[4 * k + 3]) continue;
      const d = sheet.unit / sheet.inverse[(y * width + x) * GRID];
      const a = ((x * GRID + 0.5 - cx) / fx) * d;
      const b = ((y * GRID + 0.5 - cy) / fy) * d;
      for (let c = 0; c < 3; c++) ways[3 * k + c] = r[c] * a + r[3 + c] * b + r[6 + c] * d;
      list[pixels++] = k;
    }
  }
  for (const { view: other, sheet: theirs } of others) {
    const { rotation: q, center: from, ...view } = other;
    const { inverse, unit } = theirs;
    const [ox, oy, oz] = [center[0] - from[0], center[1] - from[1], center[2] - from[2]];
    for (let n = 0; n < pixels; n++) {
      const k = list[n];
      const [px, py, pz] = [ways[3 * k], ways[3 * k + 1], ways[3 * k + 2]];
      const [x, y, z] = [px + ox, py + oy, pz + oz];
      const d = q[6] * x + q[7] * y + q[8] * z;
      if (!(d > 1e-9)) continue;
      const u = (view.fx * (q[0] * x + q[1] * y + q[2] * z)) / d + view.cx - 0.5;
      const v = (view.fy * (q[3] * x + q[4] * y + q[5] * z)) / d + view.cy - 0.5;
      if (!(u >= 0 && v >= 0 && u < view.width - 1 && v < view.height - 1)) continue;
      const [u0, v0] = [floor(u), floor(v)];
      const at = v0 * view.width + u0;
      const [a, b, c, e] = [inverse[at], inverse[at + 1], inverse[at + view.width], inverse[at + view.width + 1]];
      if (!(a && b && c && e)) continue;
      const [fu, fv] = [u - u0, v - v0];
      const far = unit / ((1 - fv) * ((1 - fu) * a + fu * b) + fv * ((1 - fu) * c + fu * e)) / d - 1;
      if (abs(far) < SAME) {
        agree[k]++;
        moved[3 * k] += far * x;
        moved[3 * k + 1] += far * y;
        moved[3 * k + 2] += far * z;
        const along = px * x + py * y + pz * z;
        if (along < 0 || along * along < most * (px * px + py * py + pz * pz) * (x * x + y * y + z * z)) apart[k]++;
      } else if (far > 3 * SAME) through[k]++;
    }
  }
  const kept = list.subarray(0, pixels).filter((k) => apart[k] && through[k] <= agree[k]);
  const cloud = room(kept.length);
  kept.forEach((k, i) => {
    const all = agree[k] + 1;
    for (let c = 0; c < 3; c++) {
      cloud.points[3 * i + c] = center[c] + ways[3 * k + c] + moved[3 * k + c] / all;
      cloud.colors[3 * i + c] = sheet.colors[4 * k + c];
    }
    const d = r[6] * ways[3 * k] + r[7] * ways[3 * k + 1] + r[8] * ways[3 * k + 2];
    cloud.widths[i] = (GRID * d) / max(fx, fy);
    cloud.votes[i] = min(all, 255);
  });
  return cloud;
}

/** A table of small cubes, each known by the numbers of its place. */
export class Cubes {
  private readonly keys: Int32Array;
  readonly values: Int32Array;
  private readonly mask: number;
  private readonly side: number;

  constructor(most: number, side: number) {
    this.side = side;
    const size = 2 ** Math.ceil(Math.log2(2 * most + 16));
    this.keys = new Int32Array(3 * size);
    this.values = new Int32Array(size).fill(-1);
    this.mask = size - 1;
  }

  /** The place of the cube around a point: where its value is, or -1 stands. */
  find(points: ArrayLike<number>, at: number): number {
    const [x, y, z] = [floor(points[at] / this.side), floor(points[at + 1] / this.side), floor(points[at + 2] / this.side)];
    let place = (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & this.mask;
    for (; this.values[place] >= 0; place = (place + 1) & this.mask) {
      if (this.keys[3 * place] === x && this.keys[3 * place + 1] === y && this.keys[3 * place + 2] === z) return place;
    }
    this.keys[3 * place] = x;
    this.keys[3 * place + 1] = y;
    this.keys[3 * place + 2] = z;
    return place;
  }
}

/**
 * One point for each cube, the one that most photos agree on, and none where the mapper has a point
 * of its own. The cubes are as wide as the pixels were, or wider, so that at most `most` points are left.
 */
export function thin({ points, votes, widths }: Cloud, known: ArrayLike<number>, most: number): number[] {
  const count = votes.length;
  if (count === 0) return [];
  let side = quantile(widths, 0.5);
  for (;;) {
    const cubes = new Cubes(count + known.length / 3, side);
    const measured = count; // as a value: a point of the mapper
    for (let i = 0; i < known.length; i += 3) cubes.values[cubes.find(known, i)] = measured;
    for (let i = 0; i < count; i++) {
      const place = cubes.find(points, 3 * i);
      const other = cubes.values[place];
      if (other < 0 || (other !== measured && votes[i] > votes[other])) cubes.values[place] = i;
    }
    const kept = Array.from(cubes.values).filter((i) => i >= 0 && i !== measured);
    if (kept.length <= most) return kept.sort((a, b) => a - b);
    side *= Math.max(1.05, Math.sqrt(kept.length / most));
  }
}

// SPDX-License-Identifier: Apache-2.0
/**
 * Slides points along the ray of their photo to where the photos themselves agree. The network looks
 * at small pictures and is off by a percent or so; where a surface has a pattern, small patches of
 * the large photos tell its depth much closer. Plain surfaces show nothing to go by, but the network
 * is off by about the same all along a surface, so the points around tell where to go.
 */
import { Cubes, quantile, type Seen, type Sheet } from "./votes";
import type { View } from "./views";

/** The brightness of a picture. */
export interface Grey {
  width: number;
  height: number;
  data: Uint8Array;
}

/** A view at the size to compare it at, and at half of that. */
export interface Fine {
  half: Grey;
  full: Grey;
}

/** A view with its depth and its large picture. */
export interface Shown<S extends Seen["sheet"] = Seen["sheet"]> extends Seen<S> {
  fine: Fine;
}

export interface Slid {
  /** How far each point has to go away from its camera, as a share of its distance; 0 where the photos do not tell. */
  shifts: Float32Array<ArrayBuffer>;
  /** The direction that the surface at each point faces, towards or away from the camera; 0, 0, 0 where that is not known. */
  normals: Float32Array<ArrayBuffer>;
}

/** Pixels from the middle of a patch to its sides. */
const REACH = 5;
const SIDE = 2 * REACH + 1;
const PIXELS = SIDE * SIDE;
/** Other photos that a patch is compared with at most. */
const OTHERS = 4;
/** Degrees between the two directions a point is seen from: from less the depth does not show, from more the patch looks different. */
const [NARROW, WIDE, BEST] = [3, 50, 15];
/** A surface that is seen flatter than this (as a cosine) is squeezed too much. */
const FLAT = 0.3;
/** By how much the depths of two photos may differ where they see the same surface. */
const SAME = 0.03;
/** How far to look on both sides, as a share of the depth: with the half pictures, then with the full ones. */
const RANGES = [0.02, 0.005];
/** Pixels that a patch moves in the other photo from one try to the next, about, and the most tries on a side. */
const [STRIDE, TRIES] = [0.4, 16];
/** How alike the patches have to be, from -1 to 1, and how much more than at other depths. */
const ALIKE = 0.6;
const PEAK = 0.02;
/** Brightness that differs less than this within a patch is noise. */
const PLAIN = 0.7;

const { abs, floor, hypot, max, min, sqrt } = Math;

/** The brightness of a picture given as red, green, blue and anything, at full and at half size. */
export function fineOf(rgba: Uint8Array, width: number, height: number): Fine {
  const room = (bytes: number) => new Uint8Array(globalThis.crossOriginIsolated ? new SharedArrayBuffer(bytes) : new ArrayBuffer(bytes));
  const full = room(width * height);
  for (let i = 0; i < full.length; i++) full[i] = (77 * rgba[4 * i] + 150 * rgba[4 * i + 1] + 29 * rgba[4 * i + 2] + 128) >> 8;
  const [w, h] = [width >> 1, height >> 1];
  const half = room(w * h);
  for (let y = 0, k = 0; y < h; y++) {
    for (let x = 0; x < w; x++, k++) {
      const i = 2 * (y * width + x);
      half[k] = (full[i] + full[i + 1] + full[i + width] + full[i + width + 1] + 2) >> 2;
    }
  }
  return { full: { width, height, data: full }, half: { width: w, height: h, data: half } };
}

/**
 * The plane around a pixel of a view, as the three numbers that give 1 with every point of it, seen
 * from the camera: 1 / depth changes evenly along a plane. Null at edges and where depth is missing.
 */
function planeAt({ view, sheet }: Seen, u: number, v: number, out: Float64Array): boolean {
  const { width, height, fx, fy, cx, cy } = view;
  const [x, y] = [floor(u), floor(v)];
  if (!(x >= 3 && y >= 3 && x < width - 3 && y < height - 3)) return false;
  let [sum, across, down, low, high] = [0, 0, 0, 65535, 0];
  for (let j = -3; j <= 3; j++) {
    for (let i = -3; i <= 3; i++) {
      const value = sheet.inverse[(y + j) * width + x + i];
      sum += value;
      across += i * value;
      down += j * value;
      low = min(low, value);
      high = max(high, value);
    }
  }
  // Seven by seven pixels; the squares of -3 … 3 add up to 28.
  const [middle, du, dv] = [sum / 49, across / 196, down / 196];
  if (!low || high - low > 7 * (abs(du) + abs(dv)) + 0.02 * middle) return false;
  out[0] = du * fx;
  out[1] = dv * fy;
  out[2] = middle + du * (cx - x - 0.5) + dv * (cy - y - 0.5);
  return true;
}

/** Reads a patch and brings it to mean 0 and length 1; false if it leaves the picture or shows nothing. `p` turns pixels of the patch, seen from its middle, into the picture. */
function patch({ width, height, data }: Grey, p: Float64Array, out: Float32Array): boolean {
  let sum = 0;
  let squares = 0;
  // Most of the time goes by in here.
  const [xi, xj, x0, yi, yj, y0, zi, zj, z0] = p;
  for (let j = -REACH, k = 0; j <= REACH; j++) {
    for (let i = -REACH; i <= REACH; i++, k++) {
      const z = 1 / (zi * i + zj * j + z0);
      const x = (xi * i + xj * j + x0) * z - 0.5;
      const y = (yi * i + yj * j + y0) * z - 0.5;
      if (!(z > 0 && x >= 0 && y >= 0 && x < width - 1 && y < height - 1)) return false;
      const left = x | 0;
      const up = y | 0;
      const f = x - left;
      const g = y - up;
      const at = up * width + left;
      const a = data[at];
      const b = data[at + width];
      const top = a + f * (data[at + 1] - a);
      const value = top + g * (b + f * (data[at + width + 1] - b) - top);
      out[k] = value;
      sum += value;
      squares += value * value;
    }
  }
  const mean = sum / PIXELS;
  const spread = sqrt(max(0, squares - sum * mean));
  if (spread < PLAIN * SIDE) return false;
  for (let k = 0; k < PIXELS; k++) out[k] = (out[k] - mean) / spread;
  return true;
}

/** One photo that a patch is looked for in: how to get there from the own camera. */
interface Way {
  other: Shown;
  turn: Float64Array;
  shift: Float64Array;
}

/** Finds how far the points of a view, given in the world, are off. `others` are looked through for the best ones for each point. */
export function slide(me: Shown<Sheet>, others: Shown[], points: Float32Array): Slid {
  const { view } = me;
  const { rotation: r, center } = view;
  const ways: Way[] = others.map((other) => {
    const { rotation: q, center: from } = other.view;
    const [x, y, z] = [center[0] - from[0], center[1] - from[1], center[2] - from[2]];
    return {
      other,
      turn: Float64Array.from({ length: 9 }, (_, i) => q[i - (i % 3)] * r[3 * (i % 3)] + q[i - (i % 3) + 1] * r[3 * (i % 3) + 1] + q[i - (i % 3) + 2] * r[3 * (i % 3) + 2]),
      shift: Float64Array.of(q[0] * x + q[1] * y + q[2] * z, q[3] * x + q[4] * y + q[5] * z, q[6] * x + q[7] * y + q[8] * z),
    };
  });
  const count = points.length / 3;
  const out: Slid = { shifts: new Float32Array(count), normals: new Float32Array(3 * count) };
  const plane = new Float64Array(3);
  const p = new Float64Array(9);
  const mine = new Float32Array(PIXELS);
  const theirs = new Float32Array(PIXELS);
  const scores = new Float64Array(2 * TRIES + 1);
  const alike = new Float64Array(OTHERS);

  /** The pixel in `way`'s picture of a point of the own camera, at `far` times its distance. */
  const pixelIn = ({ other: { view: o }, turn: q, shift: t }: Way, x: number, y: number, z: number, far: number): [number, number, number] => {
    const c = (q[6] * x + q[7] * y + q[8] * z) * far + t[2];
    return [(o.fx * ((q[0] * x + q[1] * y + q[2] * z) * far + t[0])) / c + o.cx, (o.fy * ((q[3] * x + q[4] * y + q[5] * z) * far + t[1])) / c + o.cy, c];
  };

  /** Looks `range` to both sides of `far` times the distance; returns the best place, or 0 if none is clear. */
  const search = (x: number, y: number, z: number, some: Way[], size: "half" | "full", far: number, range: number): number => {
    const grey = me.fine[size];
    const [sx, sy] = [grey.width / view.width, grey.height / view.height];
    const [fx, fy] = [view.fx * sx, view.fy * sy];
    const [u, v] = [fx * (x / z) + view.cx * sx, fy * (y / z) + view.cy * sy];
    p.set([1, 0, u, 0, 1, v, 0, 0, 1]);
    if (!patch(grey, p, mine)) return 0;
    let farthest = 0;
    for (const way of some) {
      const [a, b] = [pixelIn(way, x, y, z, far * (1 - range)), pixelIn(way, x, y, z, far * (1 + range))];
      const scale = way.other.fine[size].width / way.other.view.width;
      farthest = max(farthest, hypot(b[0] - a[0], b[1] - a[1]) * scale);
    }
    const tries = min(TRIES, max(4, Math.ceil(farthest / 2 / STRIDE)));
    let best = -1;
    for (let n = 0; n <= 2 * tries; n++) {
      const at = far * (1 + (range * (n - tries)) / tries);
      let found = 0;
      for (const { other, turn: q, shift: t } of some) {
        const { view: o, fine } = other;
        const picture = fine[size];
        const [ox, oy] = [picture.width / o.width, picture.height / o.height];
        // Where the ray of a pixel meets the plane, seen from the other camera, is linear in the pixel.
        for (let c = 0; c < 3; c++) {
          const [n0, n1, n2] = [plane[0] / at, plane[1] / at, plane[2] / at];
          const a = (q[3 * c] + t[c] * n0) / fx;
          const b = (q[3 * c + 1] + t[c] * n1) / fy;
          p[3 * c] = a;
          p[3 * c + 1] = b;
          p[3 * c + 2] = (a * fx * x + b * fy * y) / z + q[3 * c + 2] + t[c] * n2;
        }
        for (let c = 0; c < 3; c++) {
          p[c] = o.fx * ox * p[c] + o.cx * ox * p[6 + c];
          p[3 + c] = o.fy * oy * p[3 + c] + o.cy * oy * p[6 + c];
        }
        let same = -2;
        if (patch(picture, p, theirs)) {
          same = 0;
          for (let k = 0; k < PIXELS; k++) same += mine[k] * theirs[k];
        }
        // The best ones first.
        let place = found++;
        for (; place > 0 && alike[place - 1] < same; place--) alike[place] = alike[place - 1];
        alike[place] = same;
      }
      // Something may stand in the way of some of the photos: the better half counts.
      const half = (found + 1) >> 1;
      let sum = 0;
      for (let k = 0; k < half; k++) sum += alike[k];
      scores[n] = sum / half;
      if (best < 0 || scores[n] > scores[best]) best = n;
    }
    if (best === 0 || best === 2 * tries || scores[best] < ALIKE) return 0;
    const sorted = scores.slice(0, 2 * tries + 1).sort();
    if (size === "full" && scores[best] - sorted[tries] < PEAK) return 0;
    const [before, top, after] = [scores[best - 1], scores[best], scores[best + 1]];
    const bend = 2 * top - before - after;
    const beside = bend > 1e-9 ? max(-0.5, min(0.5, (after - before) / (2 * bend))) : 0;
    return far * (1 + (range * (best + beside - tries)) / tries);
  };

  for (let i = 0; i < count; i++) {
    const [wx, wy, wz] = [points[3 * i] - center[0], points[3 * i + 1] - center[1], points[3 * i + 2] - center[2]];
    const x = r[0] * wx + r[1] * wy + r[2] * wz;
    const y = r[3] * wx + r[4] * wy + r[5] * wz;
    const z = r[6] * wx + r[7] * wy + r[8] * wz;
    if (!(z > 0 && planeAt(me, (view.fx * x) / z + view.cx, (view.fy * y) / z + view.cy, plane))) continue;
    // Through the point itself, which others have moved a little.
    const off = plane[0] * x + plane[1] * y + plane[2] * z;
    const length = hypot(x, y, z);
    const steep = hypot(plane[0], plane[1], plane[2]);
    for (let c = 0; c < 3; c++) out.normals[3 * i + c] = (r[c] * plane[0] + r[3 + c] * plane[1] + r[6 + c] * plane[2]) / steep;
    if (!(off / length / steep > FLAT)) continue;
    for (let c = 0; c < 3; c++) plane[c] /= off;

    const some = ways
      .flatMap((way) => {
        const { view: o, sheet } = way.other;
        const [u, v, d] = pixelIn(way, x, y, z, 1);
        if (!(d > 0 && u >= 1 && v >= 1 && u < o.width - 1 && v < o.height - 1)) return [];
        const inverse = sheet.inverse[floor(v) * o.width + floor(u)];
        if (!inverse || abs(sheet.unit / inverse / d - 1) > SAME) return [];
        const [ax, ay, az] = [points[3 * i] - o.center[0], points[3 * i + 1] - o.center[1], points[3 * i + 2] - o.center[2]];
        const angle = (Math.acos(min(1, max(-1, (wx * ax + wy * ay + wz * az) / length / hypot(ax, ay, az)))) * 180) / Math.PI;
        return angle > NARROW && angle < WIDE ? [{ way, off: abs(angle - BEST) }] : [];
      })
      .sort((a, b) => a.off - b.off)
      .slice(0, OTHERS)
      .map(({ way }) => way);
    if (!some.length) continue;
    const rough = search(x, y, z, some, "half", 1, RANGES[0]);
    const far = rough && search(x, y, z, some, "full", rough, RANGES[1]);
    if (far) out.shifts[i] = far - 1;
  }
  return out;
}

/** How far along the surface to look for points that the photos placed, as shares of the distance from the camera: first close by. */
const AROUND = [0.04, 0.16];
/** Of the points that the photos placed, one is taken for each cube of so small a part of that. */
const SPACED = 1 / 6;
/** Points that are asked at most, and how many it takes. */
const [ASKED, NEEDED] = [24, 5];
/** Shares of the distance: how far the points asked may lie off the surface, and how much they may disagree on the way to go. */
const [OFF, DISAGREE] = [0.015, 0.004];
/** The cosine of the turn between two pieces of one surface at most. */
const ALONG = 0.9;

/** Some points by the cube they are in. */
class Grid {
  readonly side: number;
  private readonly points: Float32Array;
  private readonly some: Uint32Array;
  private readonly heads: Int32Array;
  private readonly next: Int32Array;

  constructor(points: Float32Array, some: Uint32Array, side: number) {
    this.points = points;
    this.some = some;
    this.side = side;
    this.heads = new Int32Array(2 ** Math.ceil(Math.log2(2 * some.length + 16))).fill(-1);
    this.next = new Int32Array(some.length);
    some.forEach((i, n) => {
      const place = this.place(this.cube(i, 0), this.cube(i, 1), this.cube(i, 2));
      this.next[n] = this.heads[place];
      this.heads[place] = n;
    });
  }

  private place(x: number, y: number, z: number): number {
    return (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & (this.heads.length - 1);
  }

  private cube(i: number, axis: number): number {
    return floor(this.points[3 * i + axis] / this.side);
  }

  /** Calls `take` with every one that may be within a side of point `i`. */
  around(i: number, take: (other: number) => void) {
    const [x, y, z] = [this.cube(i, 0), this.cube(i, 1), this.cube(i, 2)];
    for (let a = x - 1; a <= x + 1; a++) {
      for (let b = y - 1; b <= y + 1; b++) {
        for (let c = z - 1; c <= z + 1; c++) {
          for (let n = this.heads[this.place(a, b, c)]; n >= 0; n = this.next[n]) {
            const other = this.some[n];
            // Cubes elsewhere may have the same place in the table.
            if (this.cube(other, 0) === a && this.cube(other, 1) === b && this.cube(other, 2) === c) take(other);
          }
        }
      }
    }
  }
}

/**
 * Moves the points: those that the photos placed along their rays, and those beside them on the same
 * surface as far and in the same direction as most of these. `rays` lead from the camera to each point.
 * Returns how many have moved.
 */
export function settle(points: Float32Array, rays: Float32Array, { shifts, normals }: Slid): number {
  const count = shifts.length;
  const placed = Uint32Array.from(shifts.keys()).filter((i) => shifts[i] !== 0);
  if (!placed.length) return 0;
  const lengths = Float32Array.from({ length: count }, (_, i) => hypot(rays[3 * i], rays[3 * i + 1], rays[3 * i + 2]));
  /** How far a point goes towards where its surface faces. */
  const steps = new Float32Array(count);
  for (const i of placed) steps[i] = shifts[i] * (rays[3 * i] * normals[3 * i] + rays[3 * i + 1] * normals[3 * i + 1] + rays[3 * i + 2] * normals[3 * i + 2]);
  const usual = quantile(lengths, 0.75);
  const from = points.slice();
  const grids = AROUND.map((share) => {
    const side = share * usual;
    const cubes = new Cubes(placed.length, side * SPACED);
    const spaced = placed.filter((i) => {
      const place = cubes.find(from, 3 * i);
      const free = cubes.values[place] < 0;
      if (free) cubes.values[place] = i;
      return free;
    });
    return new Grid(from, spaced, side);
  });
  const near = new Float64Array(ASKED);
  const says = new Float64Array(ASKED);
  let moved = placed.length;
  for (let i = 0; i < count; i++) {
    if (shifts[i]) {
      for (let c = 0; c < 3; c++) points[3 * i + c] += rays[3 * i + c] * shifts[i];
      continue;
    }
    const [nx, ny, nz] = [normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]];
    if (!(nx || ny || nz)) continue;
    let found = 0;
    for (const [k, grid] of grids.entries()) {
      found = 0;
      const reach = min(grid.side, AROUND[k] * lengths[i]) ** 2;
      grid.around(i, (j) => {
        const [x, y, z] = [from[3 * j] - from[3 * i], from[3 * j + 1] - from[3 * i + 1], from[3 * j + 2] - from[3 * i + 2]];
        const d = x * x + y * y + z * z;
        if (d > reach || (found === ASKED && d >= near[ASKED - 1]) || abs(x * nx + y * ny + z * nz) > OFF * lengths[i]) return;
        const turn = nx * normals[3 * j] + ny * normals[3 * j + 1] + nz * normals[3 * j + 2];
        if (abs(turn) < ALONG) return;
        // The closest ones first.
        let place = found < ASKED ? found++ : ASKED - 1;
        for (; place > 0 && near[place - 1] > d; place--) [near[place], says[place]] = [near[place - 1], says[place - 1]];
        [near[place], says[place]] = [d, turn > 0 ? steps[j] : -steps[j]];
      });
      if (found === ASKED) break;
    }
    if (found < NEEDED) continue;
    const middle = says.slice(0, found).sort()[found >> 1];
    if (says.slice(0, found).map((step) => abs(step - middle)).sort()[found >> 1] > DISAGREE * lengths[i]) continue;
    points[3 * i] += nx * middle;
    points[3 * i + 1] += ny * middle;
    points[3 * i + 2] += nz * middle;
    moved++;
  }
  return moved;
}

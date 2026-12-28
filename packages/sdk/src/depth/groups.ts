// SPDX-License-Identifier: Apache-2.0
/** Which photos the network looks at together, and which ones check each other. */
import type { Model } from "./model";
import type { View } from "./views";

/** Photos that should see a point before others are looked for. */
const ENOUGH = 3;

/**
 * At most `most` photos that show all there is as often as possible: one after the other, the photo
 * that shows the most points which are not in enough of those chosen before.
 */
export function choosePhotos({ photos, first, seen }: Model, most: number): number[] {
  if (photos.length <= most) return photos.map((_, i) => i);
  const of: number[][] = photos.map(() => []);
  for (let i = 0; i + 1 < first.length; i++) for (let k = first[i]; k < first[i + 1]; k++) of[seen[k]].push(i);
  const times = new Uint16Array(first.length - 1);
  const worth = (photo: number) => of[photo].reduce((sum, point) => sum + 1 / (1 + (times[point] / ENOUGH) ** 2), 0);
  // What a photo is worth only falls, so most need not be counted again every time.
  const worths = photos.map((_, i) => worth(i));
  const chosen: number[] = [];
  while (chosen.length < most) {
    let best = 0;
    for (;;) {
      best = worths.reduce((a, value, i) => (value > worths[a] ? i : a), 0);
      const now = worth(best);
      if (now >= worths[best] * 0.999) break;
      worths[best] = now;
    }
    if (!(worths[best] > 0)) break;
    chosen.push(best);
    for (const point of of[best]) times[point]++;
    worths[best] = -1;
  }
  return chosen.sort((a, b) => a - b);
}

/** The points of each view, where they lie in it. */
export interface Seen {
  /** Numbers of points. */
  points: Uint32Array;
  /** Pixels, and how far along the axis. */
  u: Float32Array;
  v: Float32Array;
  z: Float32Array;
}

/** Finds the points that each view's photo was matched at. A point is in several cuts of a round picture. */
export function seenBy({ points, first, seen, photos }: Model, views: View[]): Seen[] {
  const of: number[][] = photos.map(() => []);
  for (let i = 0; i + 1 < first.length; i++) for (let k = first[i]; k < first[i + 1]; k++) of[seen[k]].push(i);
  return views.map(({ photo, width, height, fx, fy, cx, cy, rotation: r, shift: t }) => {
    const found: number[][] = [[], [], [], []];
    for (const i of of[photo]) {
      const [x, y, z] = points.subarray(3 * i, 3 * i + 3);
      const c = r[6] * x + r[7] * y + r[8] * z + t[2];
      if (!(c > 0)) continue;
      const u = (fx * (r[0] * x + r[1] * y + r[2] * z + t[0])) / c + cx;
      const v = (fy * (r[3] * x + r[4] * y + r[5] * z + t[1])) / c + cy;
      if (!(u >= 0 && v >= 0 && u < width && v < height)) continue;
      [i, u, v, c].forEach((value, k) => found[k].push(value));
    }
    return { points: Uint32Array.from(found[0]), u: Float32Array.from(found[1]), v: Float32Array.from(found[2]), z: Float32Array.from(found[3]) };
  });
}

/** Views of a point that are compared with each other at most. */
const COMPARED = 24;

/**
 * For every two views, how much they see of the same: the points both see, as a share of what each
 * sees. `apart`: only points that they see from directions at least so many degrees apart.
 */
export function overlaps({ points }: Model, views: View[], seen: Seen[], apart = 0): Float32Array {
  const n = views.length;
  const out = new Float32Array(n * n);
  const of: number[][] = Array.from({ length: points.length / 3 }, () => []);
  seen.forEach((s, view) => s.points.forEach((point) => of[point].push(view)));
  const most = Math.cos((apart * Math.PI) / 180);
  of.forEach((all, point) => {
    // A point that hundreds of photos see is compared in some of them, spread evenly.
    const step = Math.max(1, all.length / COMPARED);
    const some = all.length > COMPARED ? Array.from({ length: COMPARED }, (_, i) => all[Math.floor((i + (point % 7) / 7) * step)]) : all;
    const weight = (all.length / some.length) ** 2;
    const ways = some.map((view) => {
      const way = views[view].center.map((c, k) => points[3 * point + k] - c);
      const length = Math.hypot(...way);
      return way.map((x) => x / length);
    });
    for (let a = 0; a < some.length; a++) {
      for (let b = a + 1; b < some.length; b++) {
        if (apart && ways[a][0] * ways[b][0] + ways[a][1] * ways[b][1] + ways[a][2] * ways[b][2] > most) continue;
        out[some[a] * n + some[b]] += weight;
        out[some[b] * n + some[a]] += weight;
      }
    }
  });
  const root = seen.map((s) => Math.sqrt(Math.max(1, s.points.length)));
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) out[a * n + b] /= root[a] * root[b];
  return out;
}

/** Times the photos are divided anew from another start; the best is taken. */
const STARTS = 12;
/** Comparisons of two photos that all starts may take together. */
const PATIENCE = 2e8;

/**
 * Divides the views `among` into groups that see as much of the same as possible, and gives every
 * group `size` views: those that are missing are guests from other groups, named after its own.
 * The first of a group sees the most of what the others see, because the network measures from there.
 */
export function groupViews(overlap: Float32Array, among: number[], size: number): { views: number[]; own: number }[] {
  const n = Math.sqrt(overlap.length);
  const total = among.length;
  const shared = (a: number, b: number) => overlap[among[a] * n + among[b]];
  const count = Math.ceil(total / size);
  let best: { score: number; group: Uint16Array } | null = null;
  let patience = PATIENCE;
  let state = 1;
  const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
  for (let start = 0; start < STARTS && patience > 0 && (count > 1 || start === 0); start++) {
    // Neighbours in the list are mostly neighbours in the scene, so the first start keeps them together.
    const order = among.map((_, i) => i);
    if (start) for (let i = total - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const group = new Uint16Array(total);
    order.forEach((view, i) => (group[view] = Math.floor((i * count) / total)));
    /** What each view shares with all of each group. */
    const sums = new Float32Array(total * count);
    for (let a = 0; a < total; a++) for (let b = 0; b < total; b++) if (a !== b) sums[a * count + group[b]] += shared(a, b);
    for (let better = count > 1; better && patience > 0; ) {
      better = false;
      patience -= (total * total) / 2;
      for (let a = 0; a < total; a++) {
        for (let b = a + 1; b < total; b++) {
          const [g, h] = [group[a], group[b]];
          if (g === h) continue;
          const gain = sums[a * count + h] - sums[a * count + g] + sums[b * count + g] - sums[b * count + h] - 2 * shared(a, b);
          if (!(gain > 1e-5)) continue;
          [group[a], group[b]] = [h, g];
          for (let c = 0; c < total; c++) {
            const change = (c === b ? 0 : shared(c, b)) - (c === a ? 0 : shared(c, a));
            sums[c * count + g] += change;
            sums[c * count + h] -= change;
          }
          better = true;
        }
      }
    }
    let score = 0;
    for (let a = 0; a < total; a++) score += sums[a * count + group[a]];
    if (!best || score > best.score) best = { score, group };
  }
  return Array.from({ length: count }, (_, g) => {
    const own = among.map((_, i) => i).filter((i) => best!.group[i] === g);
    const share = (i: number) => own.reduce((sum, j) => sum + (i === j ? 0 : shared(i, j)), 0);
    const ranked = (views: number[]) => views.map((i) => ({ i, share: share(i) })).sort((a, b) => b.share - a.share).map(({ i }) => i);
    const first = ranked(own)[0];
    const rest = own.filter((i) => i !== first);
    const guests = ranked(among.map((_, i) => i).filter((i) => best!.group[i] !== g)).slice(0, Math.min(size, total) - own.length);
    return { views: [first, ...rest, ...guests].map((i) => among[i]), own: own.length };
  });
}

/** For every view the `most` others that see the most of the same from elsewhere. */
export function witnesses(overlap: Float32Array, most: number): number[][] {
  const n = Math.sqrt(overlap.length);
  return Array.from({ length: n }, (_, a) => {
    const row = overlap.subarray(a * n, a * n + n);
    return Array.from(row.keys()).filter((b) => row[b] > 0).sort((b, c) => row[c] - row[b]).slice(0, most);
  });
}

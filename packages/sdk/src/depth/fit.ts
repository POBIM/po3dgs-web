// SPDX-License-Identifier: Apache-2.0
/**
 * Bends the depth that the network gives a photo onto the points that the mapper measured. The network
 * knows the shape of a surface but not how far it is; the points know that, but only where there are any.
 */

export interface Anchors {
  u: Float32Array;
  v: Float32Array;
  z: Float32Array;
}

/** Pixels between the numbers that the correction is made of. */
const STEP = 4;
/** How stiff the sheet is, and by how much two neighbours may differ in depth before it tears between them. */
const STIFF = 30;
const TEAR = 0.015;
/** Errors of the points that count as small, as a share of the depth. */
const FINE = 0.01;
const ROUNDS = 4;
/** Share of what the factors of the solver leave out that their diagonal makes up for; near 1 it needs the fewest rounds. */
const LEFT_OUT = 0.99;
const { abs, exp, log, max, min, sqrt } = Math;

export function median(values: ArrayLike<number>): number {
  const sorted = Float64Array.from(values).sort();
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** Points that lie behind another one within so many pixels may be hidden by it. */
const NEAR = 4;

/** The nearest of the points that lie close to each other in the photo. */
export function nearest({ u, v, z }: Anchors, width: number): Anchors {
  const best = new Map<number, number>();
  const across = Math.ceil(width / NEAR);
  for (let i = 0; i < z.length; i++) {
    const cell = Math.floor(v[i] / NEAR) * across + Math.floor(u[i] / NEAR);
    const other = best.get(cell);
    if (other === undefined || z[i] < z[other]) best.set(cell, i);
  }
  const kept = [...best.values()];
  const some = (from: Float32Array) => Float32Array.from(kept, (i) => from[i]);
  return { u: some(u), v: some(v), z: some(z) };
}

/** Scale and shift that suit most of the points; only a scale where a shift would put things behind the camera. */
function affine(depth: Float32Array, at: Float64Array, z: Float32Array): (d: number) => number {
  const scale = exp(median(at.map((x, i) => log(z[i] / x))));
  let [a, b] = [scale, 0];
  for (let round = 0; round < 12; round++) {
    const error = at.map((x, i) => (a * x + b) / z[i] - 1);
    const spread = max(1.5 * median(error.map(abs)), 0.005);
    let [xx, x1, ones, xz, z1] = [0, 0, 0, 0, 0];
    for (let i = 0; i < z.length; i++) {
      const weight = 1 / (1 + (error[i] / spread) ** 2) / z[i] ** 2;
      xx += weight * at[i] ** 2;
      x1 += weight * at[i];
      ones += weight;
      xz += weight * at[i] * z[i];
      z1 += weight * z[i];
    }
    ones *= 1.001;
    const det = xx * ones - x1 * x1;
    [a, b] = [(xz * ones - x1 * z1) / det, (xx * z1 - x1 * xz) / det];
  }
  const least = 0.05 * median(z);
  let low = 0;
  for (const d of depth) if (!(a * d + b > least)) low++;
  return a > 0 && low < depth.length / 1000 ? (d) => a * d + b : (d) => scale * d;
}

/**
 * The depth of the photo, changed in place. The correction is a smooth sheet that may only tear where
 * the depth itself jumps, and points that do not fit in with the others are let go. Returns how far
 * the points are from it in the middle, as a share of the depth.
 */
export function fitDepth(depth: Float32Array, width: number, height: number, { u, v, z }: Anchors): number {
  const count = z.length;
  const pixel = (i: number) => Math.floor(v[i]) * width + Math.floor(u[i]);
  const linear = affine(depth, Float64Array.from({ length: count }, (_, i) => depth[pixel(i)]), z);
  for (let i = 0; i < depth.length; i++) depth[i] = linear(depth[i]);

  const [w, h] = [Math.floor(width / STEP), Math.floor(height / STEP)];
  const n = w * h;
  const logs = new Float64Array(n);
  for (let y = 0; y < h * STEP; y++) for (let x = 0; x < w * STEP; x++) logs[Math.floor(y / STEP) * w + Math.floor(x / STEP)] += log(max(depth[y * width + x], 1e-6)) / STEP ** 2;

  // Each point pulls at the four numbers around it.
  const cell = new Uint32Array(count);
  const pull = new Float64Array(4 * count);
  const wanted = new Float64Array(count);
  const held = (value: number, most: number) => min(max(value, 0), most);
  for (let i = 0; i < count; i++) {
    const [gx, gy] = [held(u[i] / STEP - 0.5, w - 1.001), held(v[i] / STEP - 0.5, h - 1.001)];
    const [x, y] = [Math.floor(gx), Math.floor(gy)];
    const [fx, fy] = [gx - x, gy - y];
    cell[i] = y * w + x;
    pull.set([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], 4 * i);
    wanted[i] = log(z[i] / depth[pixel(i)]);
  }

  // An edge is where neighbours differ by more than a slanted plane would. `right[i]` holds number i to the one beside it.
  const right = new Float64Array(n);
  const down = new Float64Array(n);
  const hold = (into: Float64Array, step: number, length: number, at: (line: number, i: number) => number, lines: number) => {
    for (let line = 0; line < lines; line++) {
      const jump = (i: number) => abs(logs[at(line, i) + step] - logs[at(line, i)]);
      for (let i = 0; i < length - 1; i++) {
        const around = min(jump(i ? i - 1 : length - 2), jump(i < length - 2 ? i + 1 : 0));
        into[at(line, i)] = STIFF * (exp(-((max(jump(i) - around, 0) / TEAR) ** 2)) + 1e-4);
      }
    }
  };
  hold(right, 1, w, (y, x) => y * w + x, h);
  hold(down, w, h, (x, y) => y * w + x, w);

  const sheet = new Float64Array(n);
  const weight = new Float64Array(count);
  const read = (i: number, from: Float64Array) => {
    const c = cell[i];
    return pull[4 * i] * from[c] + pull[4 * i + 1] * from[c + 1] + pull[4 * i + 2] * from[c + w] + pull[4 * i + 3] * from[c + w + 1];
  };
  const add = (i: number, value: number, to: Float64Array) => {
    const c = cell[i];
    to[c] += pull[4 * i] * value;
    to[c + 1] += pull[4 * i + 1] * value;
    to[c + w] += pull[4 * i + 2] * value;
    to[c + w + 1] += pull[4 * i + 3] * value;
  };
  /** How the sheet and the points pull back when it is bent like `x`. */
  const apply = (x: Float64Array, to: Float64Array) => {
    for (let i = 0; i < n; i++) to[i] = 1e-3 * x[i];
    for (let i = 0; i < n - 1; i++) {
      if (right[i] === 0) continue;
      const force = right[i] * (x[i] - x[i + 1]);
      to[i] += force;
      to[i + 1] -= force;
    }
    for (let i = 0; i < n - w; i++) {
      const force = down[i] * (x[i] - x[i + w]);
      to[i] += force;
      to[i + w] -= force;
    }
    for (let i = 0; i < count; i++) add(i, weight[i] * read(i, x), to);
  };
  const diagonal = new Float64Array(n);
  const [residual, way, moved, pivots, eased] = Array.from({ length: 5 }, () => new Float64Array(n));
  /** Nearly the bend that would take the residual away, and how far that goes along with it. */
  const ease = () => {
    for (let i = 0; i < n; i++) {
      let force = residual[i];
      if (i > 0) force += right[i - 1] * eased[i - 1];
      if (i >= w) force += down[i - w] * eased[i - w];
      eased[i] = force * pivots[i];
    }
    let along = 0;
    for (let i = n - 1; i >= 0; i--) {
      let force = 0;
      if (i < n - 1) force += right[i] * eased[i + 1];
      if (i < n - w) force += down[i] * eased[i + w];
      eased[i] += force * pivots[i];
      along += residual[i] * eased[i];
    }
    return along;
  };
  const solve = () => {
    diagonal.fill(1e-3);
    for (let i = 0; i < n; i++) {
      diagonal[i] += right[i] + down[i];
      if (i % w) diagonal[i] += right[i - 1];
      if (i >= w) diagonal[i] += down[i - w];
    }
    residual.fill(0);
    for (let i = 0; i < count; i++) {
      add(i, weight[i] * wanted[i], residual);
      const c = cell[i];
      [c, c + 1, c + w, c + w + 1].forEach((k, j) => (diagonal[k] += weight[i] * pull[4 * i + j] ** 2));
    }
    let goal = 0;
    for (const x of residual) goal += x * x;
    apply(sheet, moved);
    for (let i = 0; i < n; i++) residual[i] -= moved[i];
    // Factors that nearly give the sheet back from its pull; what they leave out is taken off the diagonal.
    for (let i = 0; i < n; i++) {
      let pivot = diagonal[i];
      if (i > 0) pivot -= right[i - 1] * pivots[i - 1] * (right[i - 1] + LEFT_OUT * down[i - 1]);
      if (i >= w) pivot -= down[i - w] * pivots[i - w] * (down[i - w] + LEFT_OUT * right[i - w]);
      pivots[i] = 1 / max(pivot, 0.1 * diagonal[i]);
    }
    let rho = ease();
    way.set(eased);
    for (let round = 0; round < 1000; round++) {
      let size = 0;
      for (const x of residual) size += x * x;
      if (!(size > 1e-6 * goal)) return;
      apply(way, moved);
      let along = 0;
      for (let i = 0; i < n; i++) along += way[i] * moved[i];
      const step = rho / along;
      for (let i = 0; i < n; i++) {
        sheet[i] += step * way[i];
        residual[i] -= step * moved[i];
      }
      const next = ease();
      for (let i = 0; i < n; i++) way[i] = eased[i] + (next / rho) * way[i];
      rho = next;
    }
  };
  const errors = () => Float64Array.from({ length: count }, (_, i) => read(i, sheet) - wanted[i]);
  let error = errors();
  let spread = max(1.5 * median(error.map(abs)), FINE);
  for (let round = 0; round < ROUNDS; round++) {
    for (let i = 0; i < count; i++) weight[i] = 1 / (1 + (error[i] / spread) ** 2) ** 2;
    solve();
    error = errors();
    spread = max(1.5 * median(error.map(abs)), FINE);
  }

  for (let y = 0; y < height; y++) {
    const gy = held((y + 0.5) / STEP - 0.5, h - 1);
    const y0 = min(Math.floor(gy), h - 2);
    const fy = gy - y0;
    for (let x = 0; x < width; x++) {
      const gx = held((x + 0.5) / STEP - 0.5, w - 1);
      const x0 = min(Math.floor(gx), w - 2);
      const fx = gx - x0;
      const c = y0 * w + x0;
      depth[y * width + x] *= exp((1 - fy) * ((1 - fx) * sheet[c] + fx * sheet[c + 1]) + fy * ((1 - fx) * sheet[c + w] + fx * sheet[c + w + 1]));
    }
  }
  return median(error.map(abs));
}

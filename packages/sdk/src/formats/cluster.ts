// SPDX-License-Identifier: MIT
/**
 * Finds the few values that stand for many, for a SOG model: 256 numbers for sizes and colours,
 * and up to 65,536 sets of colour bands.
 */
import type { SplatTable } from "./ply";

const BINS = 65536;
const LEVELS = 256;

export interface Codebook {
  /** 256 numbers, smallest first. */
  values: Float32Array;
  /** The number nearest to a value. */
  index(value: number): number;
}

/** Share of the numbers that are spread evenly, so that rare values are not far from one either. */
const EVEN = 0.3;

/**
 * 256 numbers that serve the given columns together. They lie closer where there are more values:
 * by the cube root of the density, which gives the least error overall (Panter and Dite), on top
 * of an even spacing. On a trained model this is as close as k-means is, and the worst error is
 * a tenth: k-means gives up the few very large splats.
 */
export function buildCodebook(data: Float32Array, stride: number, columns: number[], rows: Uint32Array | null, count = rows!.length): Codebook {
  let min = Infinity;
  let max = -Infinity;
  for (const column of columns) {
    for (let i = 0; i < count; i++) {
      const v = data[(rows ? rows[i] : i) * stride + column];
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  const scale = max > min ? (BINS - 1) / (max - min) : 0;
  const bin = (v: number) => Math.round((v - min) * scale);
  const counts = new Float64Array(BINS);
  const sums = new Float64Array(BINS);
  for (const column of columns) {
    for (let i = 0; i < count; i++) {
      const v = data[(rows ? rows[i] : i) * stride + column];
      const b = bin(v);
      counts[b]++;
      sums[b] += v;
    }
  }

  const values = new Float32Array(LEVELS);
  const filled: number[] = [];
  for (let b = 0; b < BINS && filled.length <= LEVELS; b++) if (counts[b]) filled.push(b);
  if (filled.length <= LEVELS) {
    for (let k = 0; k < LEVELS; k++) {
      const b = filled[Math.min(k, filled.length - 1)];
      values[k] = sums[b] / counts[b];
    }
  } else {
    let total = 0;
    for (let b = 0; b < BINS; b++) total += Math.cbrt(counts[b]);
    let reached = 0;
    let held = 0;
    let sum = 0;
    for (let b = 0, k = 0; k < LEVELS; b++) {
      reached += ((1 - EVEN) * Math.cbrt(counts[b])) / total + EVEN / BINS;
      held += counts[b];
      sum += sums[b];
      if (reached * LEVELS < k + 1 && b < BINS - 1) continue;
      // The mean of the values since the last number.
      values[k++] = held ? sum / held : min + b / scale;
      held = sum = 0;
      if (b === BINS - 1) {
        values.fill(max, k);
        break;
      }
    }
    values.sort();
  }

  const nearest = new Uint8Array(BINS);
  for (let b = 0, k = 0; b < BINS; b++) {
    const v = scale ? min + b / scale : min;
    while (k < LEVELS - 1 && Math.abs(values[k + 1] - v) < Math.abs(values[k] - v)) k++;
    nearest[b] = k;
  }
  return { values, index: (value) => nearest[bin(value)] };
}

export interface Palette {
  size: number;
  /** `size` rows of as many numbers as a splat has colour band values. */
  entries: Float32Array;
  /** The row for each of the splats asked for. */
  labels: Uint16Array;
}

const BRANCHES = 16;
/** Splats a branch is first fitted to. */
const FIT = 48;
const FIT_ROUNDS = 4;
/** Entries each splat is compared with when the palette is refined. */
const NEIGHBORS = 16;
const REFINE_ROUNDS = 3;

/**
 * Groups the colour bands of all splats into `size` sets. A tree of 16-way splits gets close,
 * at a few dozen comparisons a splat; then every splat looks for a better set among those near
 * its own. Comparing every splat with every set would take hours.
 */
export function buildPalette(table: SplatTable, rows: Uint32Array, size: number, progress?: (done: number) => void): Palette {
  const { data, stride, rest } = table;
  const dims = rest.length;
  const n = rows.length;
  const first = rest[0];
  const point = (i: number) => rows[i] * stride + first;

  /** Squared distance, or anything over `limit` once it is past that. */
  const distance = (a: number, set: Float32Array, b: number, limit: number) => {
    let sum = 0;
    for (let d = 0; d < dims; ) {
      for (const stop = d + 3; d < stop; d += 3) {
        const x = data[a + d] - set[b + d];
        const y = data[a + d + 1] - set[b + d + 1];
        const z = data[a + d + 2] - set[b + d + 2];
        sum += x * x + y * y + z * z;
      }
      if (sum > limit) return sum;
    }
    return sum;
  };

  const entries = new Float32Array(size * dims);
  const labels = new Uint16Array(n);
  const order = Uint32Array.from({ length: n }, (_, i) => i);
  const moved = new Uint32Array(n);
  const branch = new Uint8Array(n);
  /** Entries below each of the nodes two levels down, to find neighbours quickly. */
  const families: { from: number; to: number }[] = [];
  let made = 0;
  let settled = 0;

  const centers = new Float32Array(BRANCHES * dims);
  const sums = new Float64Array(BRANCHES * dims);
  const counts = new Uint32Array(BRANCHES);

  const split = (from: number, to: number, budget: number, depth: number): void => {
    const count = to - from;
    const family = depth === 2 || (depth < 2 && budget === 1) ? { from: made, to: 0 } : null;
    if (budget <= 1) {
      const entry = made++;
      const mean = new Float64Array(dims);
      for (let i = from; i < to; i++) {
        const p = point(order[i]);
        for (let d = 0; d < dims; d++) mean[d] += data[p + d];
        labels[order[i]] = entry;
      }
      for (let d = 0; d < dims; d++) entries[entry * dims + d] = mean[d] / count;
      settled += count;
      if (made % 512 === 0) progress?.((settled / n) * 0.6);
    } else {
      const k = Math.min(BRANCHES, budget);
      for (let c = 0; c < k; c++) {
        const p = point(order[from + Math.floor(((c + 0.5) * count) / k)]);
        for (let d = 0; d < dims; d++) centers[c * dims + d] = data[p + d];
      }
      const nearest = (i: number) => {
        const p = point(order[i]);
        let best = 0;
        let least = Infinity;
        for (let c = 0; c < k; c++) {
          const far = distance(p, centers, c * dims, least);
          if (far < least) {
            least = far;
            best = c;
          }
        }
        return [best, least, p] as const;
      };
      const step = Math.max(1, Math.floor(count / (FIT * k)));
      for (let round = 0; round < FIT_ROUNDS; round++) {
        sums.fill(0);
        counts.fill(0);
        let worst = 0;
        let worstAt = from;
        for (let i = from; i < to; i += step) {
          const [c, far, p] = nearest(i);
          counts[c]++;
          for (let d = 0; d < dims; d++) sums[c * dims + d] += data[p + d];
          if (far > worst) {
            worst = far;
            worstAt = i;
          }
        }
        for (let c = 0; c < k; c++) {
          if (counts[c]) for (let d = 0; d < dims; d++) centers[c * dims + d] = sums[c * dims + d] / counts[c];
          else {
            // An unused centre goes to the splat that is served worst.
            const p = point(order[worstAt]);
            for (let d = 0; d < dims; d++) centers[c * dims + d] = data[p + d];
          }
        }
      }
      const held = new Uint32Array(k);
      const spread = new Float64Array(k);
      for (let i = from; i < to; i++) {
        const [c, far] = nearest(i);
        branch[i] = c;
        held[c]++;
        spread[c] += far;
      }
      const starts = new Uint32Array(k + 1);
      for (let c = 0; c < k; c++) starts[c + 1] = starts[c] + held[c];
      const at = starts.slice();
      for (let i = from; i < to; i++) moved[at[branch[i]]++] = order[i];
      order.set(moved.subarray(0, count), from);

      const budgets = share(budget, held, spread);
      for (let c = 0; c < k; c++) {
        // Splats that cannot be told apart need no more than one entry.
        if (held[c]) split(from + starts[c], from + starts[c + 1], held[c] === count ? 1 : budgets[c], depth + 1);
      }
    }
    if (family) {
      family.to = made;
      families.push(family);
    }
  };
  split(0, n, Math.min(size, n), 0);

  refine(made);
  return { size: made, entries: entries.subarray(0, made * dims), labels };

  function refine(size: number): void {
    if (size < 2 || size === n) return;
    const near = Math.min(NEIGHBORS, size - 1);
    const neighbors = new Uint16Array(size * near);
    const middle = new Float32Array(families.length * dims);
    families.forEach(({ from, to }, f) => {
      for (let e = from; e < to; e++) for (let d = 0; d < dims; d++) middle[f * dims + d] += entries[e * dims + d] / (to - from);
    });
    const apart = (a: number, set: Float32Array, b: number, limit: number) => {
      let sum = 0;
      for (let d = 0; d < dims && sum <= limit; d += 3) {
        const x = entries[a + d] - set[b + d];
        const y = entries[a + d + 1] - set[b + d + 1];
        const z = entries[a + d + 2] - set[b + d + 2];
        sum += x * x + y * y + z * z;
      }
      return sum;
    };
    const bestAt = new Uint32Array(near);
    const bestFar = new Float64Array(near);
    const familyFar = new Float64Array(families.length);
    for (let e = 0; e < size; e++) {
      for (let f = 0; f < families.length; f++) familyFar[f] = apart(e * dims, middle, f * dims, Infinity);
      bestFar.fill(Infinity);
      for (let visit = 0; visit < Math.min(2, families.length); visit++) {
        let f = 0;
        for (let k = 1; k < families.length; k++) if (familyFar[k] < familyFar[f]) f = k;
        familyFar[f] = Infinity;
        for (let other = families[f].from; other < families[f].to; other++) {
          if (other === e) continue;
          const far = apart(e * dims, entries, other * dims, bestFar[near - 1]);
          if (far >= bestFar[near - 1]) continue;
          let k = near - 1;
          for (; k > 0 && bestFar[k - 1] > far; k--) {
            bestFar[k] = bestFar[k - 1];
            bestAt[k] = bestAt[k - 1];
          }
          bestFar[k] = far;
          bestAt[k] = other;
        }
      }
      for (let k = 0; k < near; k++) neighbors[e * near + k] = bestFar[k] < Infinity ? bestAt[k] : e;
      if (e % 4096 === 0) progress?.(0.6 + (e / size) * 0.15);
    }

    const total = new Float64Array(size * dims);
    const held = new Uint32Array(size);
    for (let round = 0; round < REFINE_ROUNDS; round++) {
      total.fill(0);
      held.fill(0);
      for (let i = 0; i < n; i++) {
        const p = point(i);
        const own = labels[i];
        let best = own;
        let least = distance(p, entries, own * dims, Infinity);
        for (let k = own * near, end = k + near; k < end; k++) {
          const far = distance(p, entries, neighbors[k] * dims, least);
          if (far < least) {
            least = far;
            best = neighbors[k];
          }
        }
        labels[i] = best;
        held[best]++;
        for (let d = 0; d < dims; d++) total[best * dims + d] += data[p + d];
      }
      for (let e = 0; e < size; e++) {
        if (held[e]) for (let d = 0; d < dims; d++) entries[e * dims + d] = total[e * dims + d] / held[e];
      }
      progress?.(0.75 + ((round + 1) / REFINE_ROUNDS) * 0.25);
    }
  }
}

/** Splits the entries over the branches: more to those with many splats that differ a lot. */
function share(budget: number, held: Uint32Array, spread: Float64Array): number[] {
  const weights = Array.from(spread, (s, c) => (held[c] ? s ** 0.9 + 1e-12 : 0));
  const shares = Array.from(held, (count) => (count ? 1 : 0));
  let left = budget - shares.reduce<number>((a, b) => a + b, 0);
  // A branch takes no more entries than it has splats, so what it cannot use goes round again.
  while (left > 0) {
    const open = weights.map((w, c) => (shares[c] < held[c] ? w : 0));
    const sum = open.reduce((a, b) => a + b, 0);
    if (!sum) break;
    const round = left;
    let given = 0;
    for (let c = 0; c < shares.length; c++) {
      const more = Math.min(held[c] - shares[c], Math.floor((round * open[c]) / sum));
      shares[c] += more;
      given += more;
    }
    left -= given;
    if (!given) {
      // Fewer left than branches: one each to the heaviest.
      const order = open.map((w, c) => [w, c]).filter(([w]) => w > 0).sort((a, b) => b[0] - a[0]);
      for (const [, c] of order.slice(0, left)) {
        shares[c]++;
        left--;
      }
    }
  }
  return shares;
}

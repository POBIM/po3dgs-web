// SPDX-License-Identifier: MIT
/**
 * Writes lossless WebP pictures, exact to the last bit. A canvas cannot be used for this: it
 * stores colours multiplied by their alpha, and Chrome 159 gave back a picture with alpha
 * changed, even in its lossless mode (test/browser shows both cases).
 *
 * Written from the WebP lossless bitstream specification (RFC 9649, section 3), and made for the
 * pictures of a SOG model: numbers that are close to noise, where most of the gain comes from
 * fitting the codes to each region.
 */
import type { Bytes } from "./ply";
import { CODE_LENGTH_ORDER, predict } from "./webp-common";
import type { Picture } from "./webp-decode";

const MAX_LENGTH = 4096;
const NEAR_CODES = 120;
/** The farthest pixel a copy can start from. */
const MAX_DISTANCE = (1 << 20) - NEAR_CODES;
const LENGTH_CODES = 24;
/** Pixels a side of the regions that choose their codes, as a power of two. */
const TILE = 4;
const MAX_GROUPS = 48;
/** Pixels that pay for the codes of one more group. */
const PIXELS_PER_GROUP = 12000;
/** Tiles from which the groups are found; all tiles then join the best of them. */
const TRAINING_TILES = 3000;

class BitWriter {
  private bytes: Uint8Array;
  private size = 0;
  private held = 0;
  private count = 0;

  constructor(capacity: number) {
    this.bytes = new Uint8Array(capacity);
  }

  /** Up to 16 bits, lowest first. */
  write(value: number, bits: number): void {
    this.held |= value << this.count;
    this.count += bits;
    while (this.count >= 8) {
      if (this.size === this.bytes.length) {
        const larger = new Uint8Array(this.bytes.length * 2);
        larger.set(this.bytes);
        this.bytes = larger;
      }
      this.bytes[this.size++] = this.held;
      this.held >>>= 8;
      this.count -= 8;
    }
  }

  finish(): Uint8Array {
    if (this.count) this.write(0, 8 - this.count);
    return this.bytes.subarray(0, this.size);
  }
}

// ---- Prefix codes -----------------------------------------------------------------------

/** Lengths of the best prefix code for these counts, none over `limit`. */
function codeLengths(counts: ArrayLike<number>, limit: number): Uint8Array {
  const lengths = new Uint8Array(counts.length);
  const symbols: number[] = [];
  for (let s = 0; s < counts.length; s++) if (counts[s]) symbols.push(s);
  if (symbols.length < 2) {
    for (const s of symbols) lengths[s] = 1;
    return lengths;
  }
  const n = symbols.length;
  const parent = new Int32Array(2 * n - 1);
  const weight = new Float64Array(2 * n - 1);
  // Raising the rarest counts makes the code flatter until it fits.
  for (let floor = 1; ; floor *= 2) {
    const weightOf = (s: number) => Math.max(counts[s], floor);
    symbols.sort((a, b) => weightOf(a) - weightOf(b) || a - b);
    for (let i = 0; i < n; i++) weight[i] = weightOf(symbols[i]);
    let leaf = 0;
    let node = n;
    const lightest = (made: number) => (leaf < n && (node >= made || weight[leaf] <= weight[node]) ? leaf++ : node++);
    for (let made = n; made < 2 * n - 1; made++) {
      const a = lightest(made);
      const b = lightest(made);
      weight[made] = weight[a] + weight[b];
      parent[a] = parent[b] = made;
    }
    let deepest = 0;
    const depth = new Uint8Array(2 * n - 1);
    for (let i = 2 * n - 3; i >= 0; i--) {
      depth[i] = depth[parent[i]] + 1;
      if (i < n) deepest = Math.max(deepest, depth[i]);
    }
    if (deepest > limit) continue;
    for (let i = 0; i < n; i++) lengths[symbols[i]] = depth[i];
    return lengths;
  }
}

/** The bits of every symbol, turned round because bits are written lowest first. */
function codeBits(lengths: Uint8Array): Uint16Array {
  const next = new Uint16Array(17);
  const counts = new Uint16Array(17);
  for (const n of lengths) counts[n]++;
  counts[0] = 0;
  for (let n = 1; n <= 15; n++) next[n + 1] = (next[n] + counts[n]) << 1;
  return Uint16Array.from(lengths, (n) => {
    let code = n ? next[n]++ : 0;
    let flipped = 0;
    for (let k = 0; k < n; k++, code >>= 1) flipped = (flipped << 1) | (code & 1);
    return flipped;
  });
}

interface Code {
  lengths: Uint8Array;
  bits: Uint16Array;
}

/** Writes the code for these counts, and gives it back for the symbols. */
function writeCode(out: BitWriter, counts: ArrayLike<number>): Code {
  const used: number[] = [];
  for (let s = 0; s < counts.length && used.length < 3; s++) if (counts[s]) used.push(s);
  if (used.length < 3 && used.every((s) => s < 256)) {
    const [first = 0, second] = used;
    out.write(1, 1);
    out.write(second === undefined ? 0 : 1, 1);
    out.write(first > 1 ? 1 : 0, 1);
    out.write(first, first > 1 ? 8 : 1);
    if (second !== undefined) out.write(second, 8);
    const lengths = new Uint8Array(counts.length);
    if (second !== undefined) lengths[first] = lengths[second] = 1;
    return { lengths, bits: codeBits(lengths) };
  }

  const lengths = codeLengths(counts, 15);
  // Runs of equal lengths: 16 repeats the last one that was not zero, 17 and 18 are zeros.
  const tokens: [symbol: number, extra: number, bits: number][] = [];
  let previous = 8;
  for (let s = 0; s < lengths.length; ) {
    const n = lengths[s];
    let run = 1;
    while (s + run < lengths.length && lengths[s + run] === n) run++;
    s += run;
    if (n === 0) {
      while (run >= 11) {
        const take = Math.min(run, 138);
        tokens.push([18, take - 11, 7]);
        run -= take;
      }
      if (run >= 3) {
        tokens.push([17, run - 3, 3]);
        run = 0;
      }
    } else {
      if (n !== previous) {
        tokens.push([n, 0, 0]);
        previous = n;
        run--;
      }
      while (run >= 3) {
        const take = Math.min(run, 6);
        tokens.push([16, take - 3, 2]);
        run -= take;
      }
    }
    while (run-- > 0) tokens.push([n, 0, 0]);
  }
  const tally = new Uint32Array(19);
  for (const [symbol] of tokens) tally[symbol]++;
  const order = codeLengths(tally, 7);
  const orderBits = codeBits(order);
  let stored = 19;
  while (stored > 4 && !order[CODE_LENGTH_ORDER[stored - 1]]) stored--;
  out.write(0, 1);
  out.write(stored - 4, 4);
  for (let i = 0; i < stored; i++) out.write(order[CODE_LENGTH_ORDER[i]], 3);
  out.write(0, 1);
  // A code with one symbol takes no bits.
  const single = tally.reduce((n, count) => n + (count ? 1 : 0), 0) === 1;
  for (const [symbol, extra, bits] of tokens) {
    if (!single) out.write(orderBits[symbol], order[symbol]);
    if (bits) out.write(extra, bits);
  }
  const only = lengths.reduce((n, length) => n + (length ? 1 : 0), 0) === 1;
  return { lengths: only ? new Uint8Array(lengths.length) : lengths, bits: codeBits(lengths) };
}

// ---- Copies of earlier pixels -----------------------------------------------------------

/** The symbol for a length or distance, and how many bits follow it. */
function extent(value: number): [symbol: number, bits: number, extra: number] {
  if (value <= 4) return [value - 1, 0, 0];
  const v = value - 1;
  const high = 31 - Math.clz32(v);
  const second = (v >> (high - 1)) & 1;
  return [2 * high + second, high - 1, v & ((1 << (high - 1)) - 1)];
}

/** The picture as a list of pixels, pixels from the cache of recent ones, and copies. */
interface Tokens {
  count: number;
  /** Position of the first pixel of each token. */
  at: Uint32Array;
  /** 0 for a pixel, otherwise the length of a copy. */
  length: Uint16Array;
  /** Distance of a copy in pixels; for a pixel, its place in the cache plus 1, or 0. */
  distance: Uint32Array;
}

const HASH_BITS = 16;

/** Mean bits of each byte value over the picture, as a guide for what a pixel costs. */
function byteCosts(pixels: Uint32Array): Float32Array {
  const counts = new Uint32Array(1024);
  for (let i = 0; i < pixels.length; i++) {
    const p = pixels[i];
    counts[(p >>> 8) & 255]++;
    counts[256 + ((p >>> 16) & 255)]++;
    counts[512 + (p & 255)]++;
    counts[768 + (p >>> 24)]++;
  }
  return Float32Array.from(counts, (n) => Math.log2(pixels.length / Math.max(n, 0.5)));
}

function findCopies(pixels: Uint32Array, costs: Float32Array): Tokens {
  const n = pixels.length;
  const tokens: Tokens = { count: 0, at: new Uint32Array(n), length: new Uint16Array(n), distance: new Uint32Array(n) };
  const head = new Int32Array(1 << HASH_BITS).fill(-1);
  const price = (p: number) => costs[(p >>> 8) & 255] + costs[256 + ((p >>> 16) & 255)] + costs[512 + (p & 255)] + costs[768 + (p >>> 24)];
  const key = (i: number) =>
    (Math.imul(pixels[i], 0x9e3779b1) ^ Math.imul(pixels[i + 1], 0x85ebca6b) ^ Math.imul(pixels[i + 2], 0xc2b2ae35)) >>> (32 - HASH_BITS);
  for (let i = 0; i < n; ) {
    let length = 0;
    let distance = 0;
    const consider = (from: number) => {
      if (from < 0 || i - from > MAX_DISTANCE || pixels[from] !== pixels[i]) return;
      const most = Math.min(MAX_LENGTH, n - i);
      let k = 1;
      while (k < most && pixels[from + k] === pixels[i + k]) k++;
      if (k > length) {
        length = k;
        distance = i - from;
      }
    };
    consider(i - 1);
    if (i + 2 < n) {
      const slot = key(i);
      consider(head[slot]);
      head[slot] = i;
    }
    if (length) {
      // A copy costs about this many bits; it must beat writing the pixels.
      const cost = 8 + extent(length)[1] + 4 + extent(distance + NEAR_CODES)[1];
      let spared = 0;
      for (let k = 0; k < length && spared <= cost; k++) spared += price(pixels[i + k]);
      for (let k = 1; k < length && i + k + 2 < n; k += 1 + (k >> 5)) head[key(i + k)] = i + k;
      if (spared > cost) {
        tokens.at[tokens.count] = i;
        tokens.length[tokens.count] = length;
        tokens.distance[tokens.count++] = distance;
        i += length;
        continue;
      }
    }
    // Pixels too cheap to copy are written one by one, without looking for a copy of each.
    for (const end = i + Math.max(1, length); i < end; i++) tokens.at[tokens.count++] = i;
  }
  return tokens;
}

// ---- Pixels ------------------------------------------------------------------------------

/** Places of the five codes in one list of counts: red, blue, alpha, distances, and green with the rest. */
const RED = 0;
const BLUE = 256;
const ALPHA = 512;
const FAR = 768;
const GREEN = 808;

/** Adds the symbols of one token to `counts`. */
function tally(counts: Float32Array | Uint32Array, from: number, pixels: Uint32Array, tokens: Tokens, t: number): void {
  if (tokens.length[t]) {
    counts[from + GREEN + 256 + extent(tokens.length[t])[0]]++;
    counts[from + FAR + extent(tokens.distance[t] + NEAR_CODES)[0]]++;
    return;
  }
  if (tokens.distance[t]) {
    counts[from + GREEN + 255 + LENGTH_CODES + tokens.distance[t]]++;
    return;
  }
  const p = pixels[tokens.at[t]];
  counts[from + GREEN + ((p >>> 8) & 255)]++;
  counts[from + RED + ((p >>> 16) & 255)]++;
  counts[from + BLUE + (p & 255)]++;
  counts[from + ALPHA + (p >>> 24)]++;
}

/** Replaces pixels by their place in the cache where the reader will have them there. */
function useCache(pixels: Uint32Array, tokens: Tokens, bits: number): void {
  const cache = new Uint32Array(1 << bits);
  const slot = (p: number) => Math.imul(0x1e35a7bd, p) >>> (32 - bits);
  for (let t = 0; t < tokens.count; t++) {
    const at = tokens.at[t];
    if (tokens.length[t]) {
      for (let i = at; i < at + tokens.length[t]; i++) cache[slot(pixels[i])] = pixels[i];
      continue;
    }
    const k = slot(pixels[at]);
    if (cache[k] === pixels[at]) tokens.distance[t] = k + 1;
    cache[k] = pixels[at];
  }
}

/** Sorts the tiles into groups that share their codes. Gives the group of every tile. */
function groupTiles(pixels: Uint32Array, tokens: Tokens, tileOf: Uint32Array, tiles: number, symbols: number): { group: Uint16Array; groups: number } {
  const start = new Uint32Array(tiles + 1);
  for (let t = 0; t < tokens.count; t++) start[tileOf[t] + 1]++;
  for (let i = 0; i < tiles; i++) start[i + 1] += start[i];
  const inTile = new Uint32Array(tokens.count);
  const fill = start.slice();
  for (let t = 0; t < tokens.count; t++) inTile[fill[tileOf[t]]++] = t;

  const group = new Uint16Array(tiles);
  let groups = Math.min(MAX_GROUPS, tiles, Math.floor(tokens.count / PIXELS_PER_GROUP));
  if (groups < 2) return { group, groups: 1 };

  const counts = new Float32Array(groups * symbols);
  const costs = new Float32Array(groups * symbols);
  const ends = [BLUE, ALPHA, FAR, GREEN, symbols];
  const step = Math.max(1, Math.floor(tiles / TRAINING_TILES));
  const price = () => {
    for (let g = 0; g < groups; g++) {
      let s = g * symbols;
      for (const length of ends) {
        const from = s;
        const end = g * symbols + length;
        let sum = 0;
        for (; s < end; s++) sum += counts[s] + 0.02;
        const log = Math.log2(sum);
        for (s = from; s < end; s++) costs[s] = log - Math.log2(counts[s] + 0.02);
      }
    }
  };
  const local = new Float32Array(symbols);
  const present = new Uint16Array(symbols);
  const best = (tile: number) => {
    // The symbols of the tile once, with how often they occur.
    for (let k = start[tile]; k < start[tile + 1]; k++) tally(local, 0, pixels, tokens, inTile[k]);
    let kinds = 0;
    for (let s = 0; s < symbols; s++) if (local[s]) present[kinds++] = s;
    let choice = 0;
    let least = Infinity;
    for (let g = 0; g < groups; g++) {
      const from = g * symbols;
      let cost = 0;
      for (let k = 0; k < kinds && cost < least; k++) cost += local[present[k]] * costs[from + present[k]];
      if (cost < least) {
        least = cost;
        choice = g;
      }
    }
    for (let k = 0; k < kinds; k++) local[present[k]] = 0;
    return choice;
  };
  const gather = (by: number) => {
    counts.fill(0);
    for (let tile = 0; tile < tiles; tile += by) {
      for (let k = start[tile]; k < start[tile + 1]; k++) tally(counts, group[tile] * symbols, pixels, tokens, inTile[k]);
    }
    price();
  };
  // Neighbouring tiles hold splats from the same place, so runs of them are a good first guess.
  for (let tile = 0; tile < tiles; tile++) group[tile] = Math.floor((tile * groups) / tiles);
  for (let round = 0; round < 4; round++) {
    gather(step);
    for (let tile = 0; tile < tiles; tile += step) group[tile] = best(tile);
  }
  gather(step);
  for (let tile = 0; tile < tiles; tile++) group[tile] = best(tile);

  // Leaves no gaps in the numbers.
  const number = new Int32Array(groups).fill(-1);
  groups = 0;
  for (let tile = 0; tile < tiles; tile++) {
    if (number[group[tile]] < 0) number[group[tile]] = groups++;
    group[tile] = number[group[tile]];
  }
  return { group, groups };
}

/** Writes pixels of 0xAARRGGBB. `main` is the picture itself, which can use several groups of codes. */
function writePixels(out: BitWriter, pixels: Uint32Array, width: number, cacheBits: number, main: boolean): void {
  const tokens = findCopies(pixels, byteCosts(pixels));
  out.write(cacheBits ? 1 : 0, 1);
  if (cacheBits) {
    out.write(cacheBits, 4);
    useCache(pixels, tokens, cacheBits);
  }
  const greens = 256 + LENGTH_CODES + (cacheBits ? 1 << cacheBits : 0);
  const symbols = GREEN + greens;
  const tileOf = new Uint32Array(tokens.count);
  let groups = 1;
  let group: Uint16Array = new Uint16Array(1);
  if (main) {
    const across = tilesAcross(width);
    for (let t = 0; t < tokens.count; t++) {
      const y = Math.floor(tokens.at[t] / width);
      tileOf[t] = (y >> TILE) * across + ((tokens.at[t] - y * width) >> TILE);
    }
    ({ group, groups } = groupTiles(pixels, tokens, tileOf, across * tilesAcross(pixels.length / width), symbols));
    out.write(groups > 1 ? 1 : 0, 1);
    if (groups > 1) {
      out.write(TILE - 2, 3);
      writePixels(out, Uint32Array.from(group, (g) => (g << 8) | 0xff000000), across, 0, false);
    } else tileOf.fill(0);
  }
  const counts = new Uint32Array(groups * symbols);
  for (let t = 0; t < tokens.count; t++) tally(counts, group[tileOf[t]] * symbols, pixels, tokens, t);
  const codes = Array.from({ length: groups }, (_, g) => {
    const code = (from: number, size: number) => writeCode(out, counts.subarray(g * symbols + from, g * symbols + from + size));
    return [code(GREEN, greens), code(RED, 256), code(BLUE, 256), code(ALPHA, 256), code(FAR, 40)];
  });
  for (let t = 0; t < tokens.count; t++) {
    const [green, red, blue, alpha, distances] = codes[group[tileOf[t]]];
    if (tokens.length[t]) {
      const [symbol, bits, extra] = extent(tokens.length[t]);
      out.write(green.bits[256 + symbol], green.lengths[256 + symbol]);
      if (bits) out.write(extra, bits);
      const [far, farBits, farExtra] = extent(tokens.distance[t] + NEAR_CODES);
      out.write(distances.bits[far], distances.lengths[far]);
      if (farBits > 16) {
        out.write(farExtra & 0xffff, 16);
        out.write(farExtra >>> 16, farBits - 16);
      } else if (farBits) out.write(farExtra, farBits);
      continue;
    }
    if (tokens.distance[t]) {
      const symbol = 255 + LENGTH_CODES + tokens.distance[t];
      out.write(green.bits[symbol], green.lengths[symbol]);
      continue;
    }
    const p = pixels[tokens.at[t]];
    const g = (p >>> 8) & 255;
    const r = (p >>> 16) & 255;
    const b = p & 255;
    out.write(green.bits[g], green.lengths[g]);
    out.write(red.bits[r], red.lengths[r]);
    out.write(blue.bits[b], blue.lengths[b]);
    out.write(alpha.bits[p >>> 24], alpha.lengths[p >>> 24]);
  }
}

// ---- Transforms --------------------------------------------------------------------------

const tilesAcross = (size: number) => (size + (1 << TILE) - 1) >> TILE;

const subtract = (a: number, b: number) =>
  ((((a | 0x00ff00ff) - (b & 0xff00ff00)) & 0xff00ff00) | (((a | 0xff00ff00) - (b & 0x00ff00ff)) & 0x00ff00ff)) >>> 0;

/** Stores red and blue as their difference from green. */
function subtractGreen(pixels: Uint32Array): Uint32Array {
  return pixels.map((p) => {
    const green = (p >>> 8) & 255;
    return subtract(p, (green << 16) | green);
  });
}

const MODES = [1, 2, 7, 11, 12];

/** Stores pixels as their difference from a guess; each tile takes the mode that guesses best. */
function predictTiles(pixels: Uint32Array, width: number): { rest: Uint32Array; modes: Uint32Array } {
  const height = pixels.length / width;
  const across = tilesAcross(width);
  const modes = new Uint32Array(across * tilesAcross(height)).fill(0xff000100);
  const rest = new Uint32Array(pixels.length);
  const size = Float32Array.from({ length: 256 }, (_, v) => Math.log2(1 + Math.min(v, 256 - v)));
  const residual = (mode: number, i: number) =>
    subtract(pixels[i], predict(mode, pixels[i - 1], pixels[i - width], pixels[i - width - 1], pixels[i - width + 1]));
  for (let tile = 0; tile < modes.length; tile++) {
    const left = (tile % across) << TILE;
    const top = Math.floor(tile / across) << TILE;
    const right = Math.min(width, left + (1 << TILE));
    const bottom = Math.min(height, top + (1 << TILE));
    let least = Infinity;
    let best = 1;
    for (const mode of MODES) {
      let cost = 0;
      // Every other row is enough to tell the modes apart.
      for (let y = Math.max(1, top); y < bottom; y += 2) {
        for (let x = Math.max(1, left); x < right; x++) {
          const d = residual(mode, y * width + x);
          cost += size[d >>> 24] + size[(d >>> 16) & 255] + size[(d >>> 8) & 255] + size[d & 255];
        }
      }
      if (cost < least) {
        least = cost;
        best = mode;
      }
    }
    modes[tile] = ((best << 8) | 0xff000000) >>> 0;
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const i = y * width + x;
        rest[i] = y && x ? residual(best, i) : subtract(pixels[i], y ? pixels[i - width] : x ? pixels[i - 1] : 0xff000000);
      }
    }
  }
  return { rest, modes };
}

interface Plan {
  green: boolean;
  predict: boolean;
  cacheBits: number;
}

/** The picture without the file around it. */
function encode(pixels: Uint32Array, width: number, plan: Plan): Uint8Array {
  const out = new BitWriter(Math.max(1024, pixels.length * 2));
  out.write(width - 1, 14);
  out.write(pixels.length / width - 1, 14);
  out.write(pixels.every((p) => p >= 0xff000000) ? 0 : 1, 1);
  out.write(0, 3);
  if (plan.green) {
    out.write(1, 1);
    out.write(2, 2);
    pixels = subtractGreen(pixels);
  }
  if (plan.predict) {
    out.write(1, 1);
    out.write(0, 2);
    out.write(TILE - 2, 3);
    const { rest, modes } = predictTiles(pixels, width);
    writePixels(out, modes, tilesAcross(width), 0, false);
    pixels = rest;
  }
  out.write(0, 1);
  writePixels(out, pixels, width, plan.cacheBits, true);
  return out.finish();
}

/** Pixels on which the plans are tried. */
const SAMPLE = 120000;

/** Tries the transforms on a strip from the middle, as which of them helps depends on the numbers. */
function choosePlan(pixels: Uint32Array, width: number): Plan {
  const height = pixels.length / width;
  const rows = Math.min(height, Math.max(1, Math.ceil(SAMPLE / width)));
  const top = (Math.floor((height - rows) / 2) >> TILE) << TILE;
  const strip = pixels.subarray(top * width, (top + rows) * width);
  let best: Plan = { green: false, predict: false, cacheBits: 0 };
  let least = Infinity;
  const consider = (plan: Plan) => {
    const size = encode(strip, width, plan).length;
    if (size >= least) return;
    least = size;
    best = plan;
  };
  for (const green of [false, true]) for (const predict of [false, true]) consider({ green, predict, cacheBits: 0 });
  for (const cacheBits of [4, 7, 10]) consider({ ...best, cacheBits });
  return best;
}

/** A picture whose every byte comes back as it was, also where alpha is 0. */
export function encodeWebp({ width, height, rgba }: Picture): Bytes {
  if (width > 16384 || height > 16384) throw new RangeError("WebP pictures have at most 16384 pixels a side");
  const pixels = new Uint32Array(width * height);
  for (let i = 0, at = 0; i < pixels.length; i++, at += 4) {
    pixels[i] = (rgba[at + 3] << 24) | (rgba[at] << 16) | (rgba[at + 1] << 8) | rgba[at + 2];
  }
  const data = encode(pixels, width, choosePlan(pixels, width));

  const size = data.length + 1;
  const file = new Uint8Array(20 + size + (size & 1));
  const view = new DataView(file.buffer);
  const tag = (text: string, at: number) => file.set(new TextEncoder().encode(text), at);
  tag("RIFF", 0);
  view.setUint32(4, file.length - 8, true);
  tag("WEBPVP8L", 8);
  view.setUint32(16, size, true);
  file[20] = 0x2f;
  file.set(data, 21);
  return file;
}

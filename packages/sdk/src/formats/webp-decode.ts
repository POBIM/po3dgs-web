// SPDX-License-Identifier: MIT
/**
 * Reads lossless WebP pictures exactly. A SOG model keeps numbers in its pictures, and browsers
 * change them: a canvas multiplies colours by their alpha and back, which loses the low bits.
 * Written from the WebP lossless bitstream specification (RFC 9649, section 3).
 */
import { SplatFormatError } from "./errors";
import { CODE_LENGTH_ORDER, NEAR_DISTANCES, predict } from "./webp-common";

export interface Picture {
  width: number;
  height: number;
  /** Four bytes a pixel: red, green, blue, alpha. */
  rgba: Uint8Array<ArrayBuffer>;
}

const damaged = () => new SplatFormatError("damaged", "A picture inside the model is damaged");

class Bits {
  private readonly bytes: Uint8Array;
  private at = 0;
  private held = 0;
  private count = 0;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
  }

  /** At least 16 bits to look at, with zeros behind the end. */
  peek(): number {
    while (this.count < 16) {
      // A few bytes past the end are normal while looking ahead.
      if (this.at > this.bytes.length + 4) throw damaged();
      this.held |= (this.bytes[this.at++] ?? 0) << this.count;
      this.count += 8;
    }
    return this.held;
  }

  skip(count: number): void {
    this.held >>>= count;
    this.count -= count;
  }

  read(count: number): number {
    if (count > 16) return this.read(16) | (this.read(count - 16) << 16);
    const value = this.peek() & ((1 << count) - 1);
    this.skip(count);
    return value;
  }
}

const ROOT = 8;

/**
 * Entries of `symbol << 4 | bits`, looked up by the next 8 bits. Codes that are longer lead to
 * a second table: `offset << 4 | 0`, with its own number of bits in `deep`.
 */
interface Code {
  table: Int32Array;
  deep: Uint8Array;
  /** The symbol when there is only one, which takes no bits; otherwise -1. */
  only: number;
}

function buildCode(lengths: Uint8Array): Code {
  const counts = new Uint16Array(16);
  for (const length of lengths) counts[length]++;
  counts[0] = 0;
  const used = counts.reduce((a, b) => a + b, 0);
  const deep = new Uint8Array(1 << ROOT);
  if (used === 0) throw damaged();
  if (used === 1) return { table: new Int32Array(0), deep, only: lengths.findIndex((n) => n > 0) };
  const next = new Uint16Array(17);
  let space = 0;
  for (let n = 1; n <= 15; n++) {
    next[n + 1] = (next[n] + counts[n]) << 1;
    space += counts[n] * 2 ** (15 - n);
  }
  if (space !== 1 << 15) throw damaged();

  const reversed = new Uint16Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) {
    const n = lengths[s];
    if (!n) continue;
    let code = next[n]++;
    let flipped = 0;
    for (let k = 0; k < n; k++, code >>= 1) flipped = (flipped << 1) | (code & 1);
    reversed[s] = flipped;
    if (n > ROOT) deep[flipped & 255] = Math.max(deep[flipped & 255], n - ROOT);
  }
  let size = 1 << ROOT;
  const offsets = new Int32Array(1 << ROOT);
  for (let i = 0; i < 1 << ROOT; i++) {
    if (!deep[i]) continue;
    offsets[i] = size;
    size += 1 << deep[i];
  }
  const table = new Int32Array(size);
  for (let i = 0; i < 1 << ROOT; i++) table[i] = offsets[i] << 4;
  for (let s = 0; s < lengths.length; s++) {
    const n = lengths[s];
    if (!n) continue;
    const entry = (s << 4) | n;
    if (n <= ROOT) for (let i = reversed[s]; i < 1 << ROOT; i += 1 << n) table[i] = entry;
    else {
      const root = reversed[s] & 255;
      for (let i = reversed[s] >> ROOT; i < 1 << deep[root]; i += 1 << (n - ROOT)) table[offsets[root] + i] = entry;
    }
  }
  return { table, deep, only: -1 };
}

function readSymbol(bits: Bits, code: Code): number {
  if (code.only >= 0) return code.only;
  const held = bits.peek();
  let entry = code.table[held & 255];
  if (!(entry & 15)) entry = code.table[(entry >> 4) + ((held >>> ROOT) & ((1 << code.deep[held & 255]) - 1))];
  bits.skip(entry & 15);
  return entry >> 4;
}

function readCode(bits: Bits, alphabet: number): Code {
  const lengths = new Uint8Array(alphabet);
  if (bits.read(1)) {
    const two = bits.read(1);
    const first = bits.read(bits.read(1) ? 8 : 1);
    const symbols = two ? [first, bits.read(8)] : [first];
    for (const symbol of symbols) {
      if (symbol >= alphabet) throw damaged();
      lengths[symbol] = 1;
    }
    return buildCode(lengths);
  }
  const order = new Uint8Array(19);
  const count = bits.read(4) + 4;
  for (let i = 0; i < count; i++) order[CODE_LENGTH_ORDER[i]] = bits.read(3);
  const code = buildCode(order);
  let left = bits.read(1) ? 2 + bits.read(2 + 2 * bits.read(3)) : alphabet;
  let previous = 8;
  for (let s = 0; s < alphabet && left-- > 0; ) {
    const symbol = readSymbol(bits, code);
    if (symbol < 16) {
      lengths[s++] = symbol;
      if (symbol) previous = symbol;
      continue;
    }
    const repeat = symbol === 16 ? 3 + bits.read(2) : symbol === 17 ? 3 + bits.read(3) : 11 + bits.read(7);
    if (s + repeat > alphabet) throw damaged();
    if (symbol === 16) lengths.fill(previous, s, s + repeat);
    s += repeat;
  }
  return buildCode(lengths);
}

/** Lengths and distances: a symbol for the size, and bits for the rest. */
function readExtent(bits: Bits, symbol: number): number {
  if (symbol < 4) return symbol + 1;
  const extra = (symbol - 2) >> 1;
  return ((2 + (symbol & 1)) << extra) + bits.read(extra) + 1;
}

/** Pixels as 0xAARRGGBB. `main` is the picture itself, which can use several sets of codes. */
function readPixels(bits: Bits, width: number, height: number, main: boolean): Uint32Array {
  const cacheBits = bits.read(1) ? bits.read(4) : 0;
  if (cacheBits > 11) throw damaged();
  const cache = new Uint32Array(1 << cacheBits);
  let tile = 0;
  let across = 0;
  let sets: Uint32Array | null = null;
  let groups = 1;
  if (main && bits.read(1)) {
    tile = bits.read(3) + 2;
    across = (width + (1 << tile) - 1) >> tile;
    sets = readPixels(bits, across, (height + (1 << tile) - 1) >> tile, false);
    for (let i = 0; i < sets.length; i++) {
      sets[i] = (sets[i] >>> 8) & 0xffff;
      groups = Math.max(groups, sets[i] + 1);
    }
  }
  const codes = Array.from({ length: groups }, () =>
    [256 + 24 + (cacheBits ? 1 << cacheBits : 0), 256, 256, 256, 40].map((alphabet) => readCode(bits, alphabet)));

  const pixels = new Uint32Array(width * height);
  const remember = (argb: number) => {
    cache[Math.imul(0x1e35a7bd, argb) >>> (32 - cacheBits)] = argb;
  };
  let set = codes[0];
  for (let i = 0, x = 0, y = 0; i < pixels.length; ) {
    if (sets) set = codes[sets[(y >> tile) * across + (x >> tile)]];
    const green = readSymbol(bits, set[0]);
    if (green < 256) {
      const red = readSymbol(bits, set[1]);
      const blue = readSymbol(bits, set[2]);
      const alpha = readSymbol(bits, set[3]);
      const argb = ((alpha << 24) | (red << 16) | (green << 8) | blue) >>> 0;
      pixels[i++] = argb;
      if (cacheBits) remember(argb);
      x++;
    } else if (green < 280) {
      const length = readExtent(bits, green - 256);
      const code = readExtent(bits, readSymbol(bits, set[4]));
      const near = NEAR_DISTANCES[code - 1];
      const distance = near ? Math.max(1, near[0] + near[1] * width) : code - 120;
      if (distance > i || i + length > pixels.length) throw damaged();
      for (let k = 0; k < length; k++, i++) {
        pixels[i] = pixels[i - distance];
        if (cacheBits) remember(pixels[i]);
      }
      x += length;
    } else {
      const argb = cache[green - 280];
      pixels[i++] = argb;
      remember(argb);
      x++;
    }
    while (x >= width) {
      x -= width;
      y++;
    }
  }
  return pixels;
}

const add = (a: number, b: number) =>
  ((((a & 0xff00ff00) >>> 0) + ((b & 0xff00ff00) >>> 0)) & 0xff00ff00) | (((a & 0x00ff00ff) + (b & 0x00ff00ff)) & 0x00ff00ff);

function undoPrediction(p: Uint32Array, width: number, modes: Uint32Array, tile: number): void {
  const across = (width + (1 << tile) - 1) >> tile;
  p[0] = add(p[0], 0xff000000);
  for (let x = 1; x < width; x++) p[x] = add(p[x], p[x - 1]);
  for (let i = width, y = 1; i < p.length; y++) {
    p[i] = add(p[i], p[i - width]);
    i++;
    for (let x = 1; x < width; x++, i++) {
      const mode = (modes[(y >> tile) * across + (x >> tile)] >>> 8) & 15;
      p[i] = add(p[i], predict(mode, p[i - 1], p[i - width], p[i - width - 1], p[i - width + 1]));
    }
  }
}

function undoColor(p: Uint32Array, width: number, factors: Uint32Array, tile: number): void {
  const across = (width + (1 << tile) - 1) >> tile;
  const signed = (x: number) => (x << 24) >> 24;
  for (let i = 0; i < p.length; i++) {
    const y = Math.floor(i / width);
    const f = factors[(y >> tile) * across + ((i - y * width) >> tile)];
    const green = signed(p[i] >>> 8);
    const red = ((p[i] >>> 16) + ((signed(f) * green) >> 5)) & 255;
    const blue = (p[i] + ((signed(f >>> 8) * green) >> 5) + ((signed(f >>> 16) * signed(red)) >> 5)) & 255;
    p[i] = (p[i] & 0xff00ff00) | (red << 16) | blue;
  }
}

/** The picture in a `.webp` file. Only lossless pictures hold exact numbers, so only those are read. */
export function decodeWebp(file: Uint8Array): Picture {
  const tag = (at: number) => String.fromCharCode(...file.subarray(at, at + 4));
  if (tag(0) !== "RIFF" || tag(8) !== "WEBP") throw new SplatFormatError("unsupported", "A picture inside the model is not WebP");
  const view = new DataView(file.buffer, file.byteOffset, file.length);
  let at = 12;
  while (at + 8 <= file.length && tag(at) !== "VP8L") {
    if (tag(at) === "VP8 ") throw new SplatFormatError("unsupported", "A picture inside the model was saved with losses");
    at += 8 + view.getUint32(at + 4, true);
    at += at & 1;
  }
  if (at + 13 > file.length || file[at + 8] !== 0x2f) throw damaged();
  const bits = new Bits(file.subarray(at + 9, at + 8 + view.getUint32(at + 4, true)));
  const width = bits.read(14) + 1;
  const height = bits.read(14) + 1;
  bits.read(4);

  const undo: ((pixels: Uint32Array) => Uint32Array)[] = [];
  let stored = width;
  for (let seen = 0; bits.read(1); ) {
    const type = bits.read(2);
    if (seen & (1 << type)) throw damaged();
    seen |= 1 << type;
    const at = stored;
    if (type < 2) {
      const tile = bits.read(3) + 2;
      const side = (n: number) => (n + (1 << tile) - 1) >> tile;
      const data = readPixels(bits, side(stored), side(height), false);
      undo.push((p) => {
        (type ? undoColor : undoPrediction)(p, at, data, tile);
        return p;
      });
    } else if (type === 2) {
      undo.push((p) => {
        for (let i = 0; i < p.length; i++) {
          const green = (p[i] >>> 8) & 255;
          p[i] = (p[i] & 0xff00ff00) | (((p[i] & 0x00ff00ff) + (green << 16) + green) & 0x00ff00ff);
        }
        return p;
      });
    } else {
      const size = bits.read(8) + 1;
      const colors = new Uint32Array(256);
      colors.set(readPixels(bits, size, 1, false));
      for (let i = 1; i < size; i++) colors[i] = add(colors[i], colors[i - 1]);
      const pack = size <= 2 ? 3 : size <= 4 ? 2 : size <= 16 ? 1 : 0;
      stored = (stored + (1 << pack) - 1) >> pack;
      const packed = stored;
      undo.push((p) => {
        const out = new Uint32Array(at * height);
        const each = 8 >> pack;
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < at; x++) {
            const green = (p[y * packed + (x >> pack)] >>> 8) & 255;
            out[y * at + x] = colors[(green >> ((x & ((1 << pack) - 1)) * each)) & ((1 << each) - 1)];
          }
        }
        return out;
      });
    }
  }
  let pixels = readPixels(bits, stored, height, true);
  for (const step of undo.reverse()) pixels = step(pixels);

  const rgba = new Uint8Array(pixels.buffer as ArrayBuffer);
  for (let i = 0, at = 0; i < pixels.length; i++, at += 4) {
    const p = pixels[i];
    rgba[at] = p >>> 16;
    rgba[at + 1] = p >>> 8;
    rgba[at + 2] = p;
    rgba[at + 3] = p >>> 24;
  }
  return { width, height, rgba };
}

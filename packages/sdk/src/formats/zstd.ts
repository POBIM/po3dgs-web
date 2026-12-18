// SPDX-License-Identifier: MIT
/**
 * Unpacks Zstandard data, which newer .spz files use and browsers cannot all unpack.
 * Written from RFC 8878. Dictionaries are not supported and checksums are not compared.
 */
import { SplatFormatError } from "./errors";
import type { Bytes } from "./ply";

const FRAME = 0xfd2fb528;
const damaged = (what: string) => new SplatFormatError("damaged", `The Zstandard data is damaged (${what})`);
const highBit = (x: number) => 31 - Math.clz32(x);

/** Reads bits from the end of a range towards its start; zeros follow after the last one. */
class BackwardBits {
  /** Bits not yet read, counted from the start of the range. */
  left: number;
  private readonly bytes: Uint8Array;
  private readonly start: number;

  constructor(bytes: Uint8Array, start: number, end: number) {
    const last = end > start ? bytes[end - 1] : 0;
    if (!last) throw damaged("bit stream");
    this.bytes = bytes;
    this.start = start;
    this.left = (end - start) * 8 - (8 - highBit(last));
  }

  /** The next `count` (at most 24) bits, without taking them. */
  peek(count: number): number {
    const { bytes, start, left } = this;
    const from = left - count;
    if (from < 0) return left <= 0 ? 0 : (this.window(0) & ((1 << left) - 1)) << -from;
    const at = start + (from >> 3);
    const word = bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16) | (bytes[at + 3] << 24);
    return (word >>> (from & 7)) & ((1 << count) - 1);
  }

  private window(at: number): number {
    const { bytes, start } = this;
    return bytes[start + at] | (bytes[start + at + 1] << 8) | (bytes[start + at + 2] << 16) | (bytes[start + at + 3] << 24);
  }

  read(count: number): number {
    if (count > 24) return this.read(count - 16) * 65536 + this.read(16);
    const value = count ? this.peek(count) : 0;
    this.left -= count;
    return value;
  }
}

interface FseTable {
  log: number;
  symbol: Uint8Array;
  bits: Uint8Array;
  next: Uint16Array;
}

function buildFse(probabilities: ArrayLike<number>, log: number): FseTable {
  const size = 1 << log;
  const symbol = new Uint8Array(size);
  const bits = new Uint8Array(size);
  const next = new Uint16Array(size);
  const counter = new Uint16Array(probabilities.length);
  let high = size - 1;
  for (let s = 0; s < probabilities.length; s++) {
    counter[s] = Math.abs(probabilities[s]);
    if (probabilities[s] === -1) symbol[high--] = s;
  }
  const step = (size >> 1) + (size >> 3) + 3;
  let at = 0;
  for (let s = 0; s < probabilities.length; s++) {
    for (let k = 0; k < probabilities[s]; k++) {
      symbol[at] = s;
      do at = (at + step) & (size - 1);
      while (at > high);
    }
  }
  if (at) throw damaged("table");
  for (let i = 0; i < size; i++) {
    const x = counter[symbol[i]]++;
    bits[i] = log - highBit(x);
    next[i] = (x << bits[i]) - size;
  }
  return { log, symbol, bits, next };
}

/** A table description, and where it ends. */
function readFse(bytes: Uint8Array, start: number, maxSymbol: number, maxLog: number): { table: FseTable; end: number } {
  let at = start * 8;
  const peek = (count: number) => {
    const b = at >> 3;
    const word = bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16) | (bytes[b + 3] << 24);
    return (word >>> (at & 7)) & ((1 << count) - 1);
  };
  const log = peek(4) + 5;
  at += 4;
  if (log > maxLog) throw damaged("table");
  const probabilities: number[] = [];
  let remaining = 1 << log;
  while (remaining > 0) {
    if (probabilities.length > maxSymbol) throw damaged("table");
    const count = highBit(remaining + 1) + 1;
    const low = (1 << (count - 1)) - 1;
    const spare = (1 << count) - 1 - (remaining + 1);
    let value = peek(count);
    if ((value & low) < spare) {
      value &= low;
      at += count - 1;
    } else {
      if (value > low) value -= spare;
      at += count;
    }
    const probability = value - 1;
    remaining -= Math.abs(probability);
    probabilities.push(probability);
    if (probability === 0) {
      for (let repeat = 3; repeat === 3; ) {
        repeat = peek(2);
        at += 2;
        for (let k = 0; k < repeat; k++) probabilities.push(0);
      }
    }
  }
  if (remaining < 0 || probabilities.length > maxSymbol + 1) throw damaged("table");
  return { table: buildFse(probabilities, log), end: (at + 7) >> 3 };
}

const single = (symbol: number): FseTable => ({
  log: 0, symbol: Uint8Array.of(symbol), bits: new Uint8Array(1), next: new Uint16Array(1),
});

interface HuffmanTable {
  log: number;
  symbol: Uint8Array;
  bits: Uint8Array;
}

function readHuffman(bytes: Uint8Array, start: number): { table: HuffmanTable; end: number } {
  const header = bytes[start];
  const weights: number[] = [];
  let end: number;
  if (header >= 128) {
    const count = header - 127;
    end = start + 1 + ((count + 1) >> 1);
    for (let i = 0; i < count; i++) {
      const pair = bytes[start + 1 + (i >> 1)];
      weights.push(i & 1 ? pair & 15 : pair >> 4);
    }
  } else {
    end = start + 1 + header;
    const { table, end: from } = readFse(bytes, start + 1, 12, 6);
    const stream = new BackwardBits(bytes, from, end);
    // Two states take turns; the one that runs out of bits ends the list with the other.
    let a = stream.read(table.log);
    let b = stream.read(table.log);
    for (;;) {
      weights.push(table.symbol[a]);
      a = table.next[a] + stream.read(table.bits[a]);
      if (stream.left < 0) {
        weights.push(table.symbol[b]);
        break;
      }
      [a, b] = [b, a];
      if (weights.length > 255) throw damaged("Huffman weights");
    }
  }
  // The last weight is not stored: it fills the table up to a power of two.
  const sum = weights.reduce((n, w) => n + (w ? 1 << (w - 1) : 0), 0);
  if (!sum) throw damaged("Huffman weights");
  const log = highBit(sum) + 1;
  const missing = (1 << log) - sum;
  if (log > 11 || missing & (missing - 1)) throw damaged("Huffman weights");
  weights.push(highBit(missing) + 1);
  const symbol = new Uint8Array(1 << log);
  const bits = new Uint8Array(1 << log);
  let at = 0;
  for (let weight = 1; weight <= log; weight++) {
    for (let s = 0; s < weights.length; s++) {
      if (weights[s] !== weight) continue;
      const size = 1 << (weight - 1);
      symbol.fill(s, at, at + size);
      bits.fill(log + 1 - weight, at, at + size);
      at += size;
    }
  }
  return { table: { log, symbol, bits }, end };
}

function readLiterals(bytes: Uint8Array, start: number, end: number, table: HuffmanTable, out: Uint8Array): void {
  const stream = new BackwardBits(bytes, start, end);
  const { log, symbol, bits } = table;
  for (let i = 0; i < out.length; i++) {
    const at = stream.peek(log);
    out[i] = symbol[at];
    stream.left -= bits[at];
  }
  if (stream.left) throw damaged("literals");
}

const LENGTH_BASE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256,
  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
const LENGTH_BITS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const MATCH_BASE = [...Array.from({ length: 32 }, (_, i) => i + 3), 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515,
  1027, 2051, 4099, 8195, 16387, 32771, 65539];
const MATCH_BITS = [...Array<number>(32).fill(0), 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

const LENGTH_TABLE = buildFse([4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
  -1, -1, -1, -1], 6);
const MATCH_TABLE = buildFse([1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1], 6);
const OFFSET_TABLE = buildFse([1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1], 5);

/** Unpacks every frame in `bytes`, which must give `size` bytes. */
export function decompressZstd(bytes: Uint8Array, size: number): Bytes {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  // No block gives more than 128 KiB, and none takes less than 4 bytes.
  if (size > (bytes.length / 4 + 1) * 131072) throw damaged("size");
  const out = new Uint8Array(size);
  let written = 0;
  let at = 0;

  while (at < bytes.length) {
    if (at + 8 > bytes.length) throw damaged("frame");
    const magic = view.getUint32(at, true);
    if (magic >>> 4 === 0x184d2a5) {
      at += 8 + view.getUint32(at + 4, true);
      continue;
    }
    if (magic !== FRAME) throw damaged("frame");
    const descriptor = bytes[at + 4];
    const whole = (descriptor >> 5) & 1;
    if (descriptor & 3) throw new SplatFormatError("unsupported", "Zstandard dictionaries are not supported");
    at += 5 + (whole ? 0 : 1) + [whole, 2, 4, 8][descriptor >> 6];

    const frame = written;
    const repeat = [1, 4, 8];
    let huffman: HuffmanTable | null = null;
    let lengths: FseTable | null = null;
    let offsets: FseTable | null = null;
    let matches: FseTable | null = null;

    for (let last = 0; !last; ) {
      if (at + 3 > bytes.length) throw damaged("block");
      const head = bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16);
      last = head & 1;
      const type = (head >> 1) & 3;
      const blockSize = head >> 3;
      at += 3;
      const end = at + (type === 1 ? 1 : blockSize);
      if (end > bytes.length || type === 3) throw damaged("block");
      if (type < 2) {
        if (written + blockSize > size) throw damaged("size");
        if (type) out.fill(bytes[at], written, written + blockSize);
        else out.set(bytes.subarray(at, end), written);
        written += blockSize;
        at = end;
        continue;
      }

      // Literals: the bytes that are not copied from before.
      const kind = bytes[at] & 3;
      const format = (bytes[at] >> 2) & 3;
      let literals: Uint8Array;
      if (kind < 2) {
        const [header, count] = format === 1 ? [2, (bytes[at] >> 4) | (bytes[at + 1] << 4)]
          : format === 3 ? [3, (bytes[at] >> 4) | (bytes[at + 1] << 4) | (bytes[at + 2] << 12)] : [1, bytes[at] >> 3];
        at += header;
        literals = kind ? new Uint8Array(count).fill(bytes[at]) : bytes.subarray(at, at + count);
        at += kind ? 1 : count;
      } else {
        const header = format < 2 ? 3 : format + 2;
        const width = [10, 10, 14, 18][format];
        let value = 0;
        for (let k = header - 1; k >= 0; k--) value = value * 256 + bytes[at + k];
        value = Math.floor(value / 16);
        const count = value % 2 ** width;
        const packed = Math.floor(value / 2 ** width);
        at += header;
        const stop = at + packed;
        if (stop > end || count > 131072) throw damaged("literals");
        if (kind === 2) ({ table: huffman, end: at } = readHuffman(bytes, at));
        if (!huffman) throw damaged("literals");
        literals = new Uint8Array(count);
        if (format === 0) readLiterals(bytes, at, stop, huffman, literals);
        else {
          const part = (count + 3) >> 2;
          let from = at + 6;
          for (let k = 0; k < 4; k++) {
            const to = k < 3 ? from + view.getUint16(at + k * 2, true) : stop;
            if (to > stop) throw damaged("literals");
            readLiterals(bytes, from, to, huffman, literals.subarray(k * part, k < 3 ? (k + 1) * part : count));
            from = to;
          }
        }
        at = stop;
      }

      // Sequences: so many literals, then a copy of what was written before.
      let count = bytes[at++];
      if (count > 127) {
        if (count < 255) count = ((count - 128) << 8) + bytes[at++];
        else {
          count = bytes[at] + (bytes[at + 1] << 8) + 0x7f00;
          at += 2;
        }
      }
      let used = 0;
      if (count) {
        const modes = bytes[at++];
        const table = (mode: number, standard: FseTable, previous: FseTable | null, maxSymbol: number, maxLog: number) => {
          if (mode === 0) return standard;
          if (mode === 1) return single(bytes[at++]);
          if (mode === 3) {
            if (!previous) throw damaged("sequences");
            return previous;
          }
          const read = readFse(bytes, at, maxSymbol, maxLog);
          at = read.end;
          return read.table;
        };
        const L: FseTable = (lengths = table(modes >> 6, LENGTH_TABLE, lengths, 35, 9));
        const O: FseTable = (offsets = table((modes >> 4) & 3, OFFSET_TABLE, offsets, 31, 8));
        const M: FseTable = (matches = table((modes >> 2) & 3, MATCH_TABLE, matches, 52, 9));
        const stream = new BackwardBits(bytes, at, end);
        let l = stream.read(L.log);
        let o = stream.read(O.log);
        let m = stream.read(M.log);
        for (let i = 0; i < count; i++) {
          const code = O.symbol[o];
          const value = 2 ** code + stream.read(code);
          const match = MATCH_BASE[M.symbol[m]] + stream.read(MATCH_BITS[M.symbol[m]]);
          const length = LENGTH_BASE[L.symbol[l]] + stream.read(LENGTH_BITS[L.symbol[l]]);
          let offset: number;
          if (value > 3) {
            offset = value - 3;
            repeat[2] = repeat[1];
            repeat[1] = repeat[0];
            repeat[0] = offset;
          } else {
            const which = value - 1 + (length ? 0 : 1);
            offset = which === 3 ? repeat[0] - 1 : repeat[which];
            if (which > 1) repeat[2] = repeat[1];
            if (which > 0) repeat[1] = repeat[0];
            repeat[0] = offset;
          }
          if (i + 1 < count) {
            l = L.next[l] + stream.read(L.bits[l]);
            m = M.next[m] + stream.read(M.bits[m]);
            o = O.next[o] + stream.read(O.bits[o]);
          }
          if (stream.left < 0 || used + length > literals.length || written + length + match > size) throw damaged("sequences");
          for (let k = 0; k < length; k++) out[written++] = literals[used++];
          if (offset < 1 || offset > written - frame) throw damaged("sequences");
          if (offset >= match) out.copyWithin(written, written - offset, written - offset + match);
          else for (let k = 0; k < match; k++) out[written + k] = out[written + k - offset];
          written += match;
        }
        if (stream.left) throw damaged("sequences");
      }
      if (written + literals.length - used > size) throw damaged("size");
      out.set(literals.subarray(used), written);
      written += literals.length - used;
      at = end;
    }
    if (descriptor & 4) at += 4;
  }
  if (written !== size) throw damaged("size");
  return out;
}

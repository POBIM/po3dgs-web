// SPDX-License-Identifier: MIT
/**
 * SPZ, the compressed splats of Niantic. Written from the format description in the README of
 * https://github.com/nianticlabs/spz (MIT); how values are rounded follows its reference code.
 *
 * Writes version 3, like the desktop app: one gzip stream, which Blender and every other reader
 * take. Reads versions 1 to 3 and 4 (Zstandard).
 *
 * Steps of the stored values: positions 1/4096 unit (coarser when the scene reaches beyond
 * 2,048 units), log sizes 1/16, opacity and colour 1/255, rotations 0.0014 a component,
 * colour bands 1/16 for the first and 1/8 for the others.
 */
import { SplatFormatError } from "./errors";
import { SH_COEFFICIENTS, createPly, logit, type Bytes, type ShDegree, type SplatTable } from "./ply";
import { StreamReader, compress, decompress, type Progress } from "./streams";
import { decompressZstd } from "./zstd";

const MAGIC = 0x5053474e; // "NGSP"
const HEADER_BYTES = 16;
const FRACTION_BITS = 12;
const MAX_FIXED = (1 << 23) - 1;
const COLOR_SCALE = 0.15;
const BATCH = 1 << 16;

// SPZ looks along -z with y up; a .ply along +z with y down. Turning half way about x changes
// the sign of y and z, and of the colour terms with an odd number of them.
const SH_SIGNS = [-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1];

const f32 = Math.fround;
/** Halves away from zero, as in C. */
const round = (x: number) => (x < 0 ? -Math.floor(0.5 - x) : Math.floor(x + 0.5));
const byte = (x: number) => Math.min(255, Math.max(0, round(x)));

function packSh(x: number, bucket: number): number {
  const q = Math.trunc((round(f32(x * 128)) + 128 + bucket / 2) / bucket) * bucket;
  return Math.min(255, Math.max(0, q));
}

/** Bits behind the point with which the farthest splat still fits into 24 bits. */
function fractionBits(table: SplatTable, rows: Uint32Array): number {
  let reach = 0;
  for (const column of table.position) {
    for (let i = 0; i < rows.length; i++) reach = Math.max(reach, Math.abs(table.data[rows[i] * table.stride + column]));
  }
  let bits = FRACTION_BITS;
  while (bits > 0 && round(reach * 2 ** bits) > MAX_FIXED) bits--;
  if (bits < 4) throw new SplatFormatError("too-large", `The scene is too large for .spz: a splat lies ${Math.round(reach)} units from the centre`);
  return bits;
}

export async function writeSpz(table: SplatTable, rows: Uint32Array, progress?: Progress): Promise<Bytes> {
  const { data, stride, position, color, rest, opacity, scale, rotation, degree } = table;
  const perChannel = SH_COEFFICIENTS[degree];
  const bits = fractionBits(table, rows);
  const unit = 2 ** bits;
  const width = 9 + 1 + 3 + 3 + 4 + rest.length;
  let written = 0;

  return compress("gzip", async (push) => {
    const header = new DataView(new ArrayBuffer(HEADER_BYTES));
    header.setUint32(0, MAGIC, true);
    header.setUint32(4, 3, true);
    header.setUint32(8, rows.length, true);
    header.setUint8(12, degree);
    header.setUint8(13, bits);
    await push(new Uint8Array(header.buffer));

    /** One property of every splat. */
    const section = async (size: number, pack: (out: Uint8Array, at: number, row: number) => void) => {
      for (let start = 0; start < rows.length; start += BATCH) {
        const end = Math.min(rows.length, start + BATCH);
        const out = new Uint8Array((end - start) * size);
        for (let i = start; i < end; i++) pack(out, (i - start) * size, rows[i] * stride);
        await push(out);
        written += (end - start) * size;
        progress?.(written / (rows.length * width));
      }
    };

    await section(9, (out, at, row) => {
      for (let a = 0; a < 3; a++) {
        const v = round(f32(data[row + position[a]] * unit)) * (a ? -1 : 1);
        out[at + a * 3] = v;
        out[at + a * 3 + 1] = v >> 8;
        out[at + a * 3 + 2] = v >> 16;
      }
    });
    await section(1, (out, at, row) => {
      out[at] = byte(f32(f32(1 / f32(1 + f32(Math.exp(-data[row + opacity])))) * 255));
    });
    const toColor = f32(f32(COLOR_SCALE) * 255);
    await section(3, (out, at, row) => {
      for (let c = 0; c < 3; c++) out[at + c] = byte(f32(f32(data[row + color[c]] * toColor) + 127.5));
    });
    await section(3, (out, at, row) => {
      for (let a = 0; a < 3; a++) out[at + a] = byte(f32(f32(data[row + scale[a]] + 10) * 16));
    });
    const q = new Float32Array(4);
    await section(4, (out, at, row) => {
      // x, y, z, w with the half turn about x.
      q[0] = data[row + rotation[1]];
      q[1] = -data[row + rotation[2]];
      q[2] = -data[row + rotation[3]];
      q[3] = data[row + rotation[0]];
      const norm = f32(Math.hypot(q[0], q[1], q[2], q[3]));
      if (norm > 0) for (let k = 0; k < 4; k++) q[k] /= norm;
      else q.set([0, 0, 0, 1]);
      let largest = 0;
      for (let k = 1; k < 4; k++) if (Math.abs(q[k]) > Math.abs(q[largest])) largest = k;
      let packed = largest;
      for (let k = 0; k < 4; k++) {
        if (k === largest) continue;
        const negative = q[k] < 0 !== q[largest] < 0 ? 1 : 0;
        const magnitude = Math.floor(f32(f32(511 * f32(Math.abs(q[k]) / f32(Math.SQRT1_2))) + 0.5));
        packed = (packed << 10) | (negative << 9) | magnitude;
      }
      for (let k = 0; k < 4; k++) out[at + k] = packed >>> (8 * k);
    });
    if (degree) {
      await section(rest.length, (out, at, row) => {
        for (let k = 0; k < perChannel; k++) {
          const bucket = k < 3 ? 8 : 16;
          for (let c = 0; c < 3; c++) {
            out[at + k * 3 + c] = packSh(data[row + rest[c * perChannel + k]] * SH_SIGNS[k], bucket);
          }
        }
      });
    }
  });
}

function half(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (exponent ? 2 ** (exponent - 15) * (1 + fraction / 1024) : (fraction / 1024) * 2 ** -14);
}

/** Version 4 compresses every property by itself, after a plain header and a table of sizes. */
async function openVersion4(file: Blob): Promise<{ header: DataView; reader: StreamReader }> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const header = new DataView(bytes.buffer);
  const streams = bytes[15];
  const table = header.getUint32(16, true);
  if (table < 32 || table + streams * 16 > bytes.length) throw new SplatFormatError("damaged", "The .spz header is damaged");
  let at = table + streams * 16;
  let stream = 0;
  const source = new ReadableStream<Bytes>({
    pull(controller) {
      if (stream === streams) return controller.close();
      const size = Number(header.getBigUint64(table + stream * 16, true));
      const unpacked = Number(header.getBigUint64(table + stream * 16 + 8, true));
      stream++;
      if (at + size > bytes.length) throw new SplatFormatError("damaged", "The .spz file ends too early");
      controller.enqueue(decompressZstd(bytes.subarray(at, at + size), unpacked));
      at += size;
    },
  }, { highWaterMark: 0 });
  return { header, reader: new StreamReader(source) };
}

export async function readSpz(file: Blob, progress?: Progress): Promise<Bytes> {
  const zstd = new DataView(await file.slice(0, 4).arrayBuffer()).getUint32(0, true) === MAGIC;
  let reader: StreamReader;
  let header: DataView;
  if (zstd) {
    if (file.size < 32) throw new SplatFormatError("damaged", "The .spz file ends too early");
    ({ header, reader } = await openVersion4(file));
  } else {
    reader = new StreamReader(decompress(file.stream(), "gzip"));
    header = new DataView((await reader.read(HEADER_BYTES)).buffer as ArrayBuffer);
  }
  try {
    const version = header.getUint32(4, true);
    const count = header.getUint32(8, true);
    const stored = header.getUint8(12);
    const unit = 2 ** -header.getUint8(13);
    if (header.getUint32(0, true) !== MAGIC) throw new SplatFormatError("unknown", "This is not an .spz file");
    if (version < 1 || version > 4) throw new SplatFormatError("unsupported", `.spz version ${version} cannot be read`);
    if (stored > 4) throw new SplatFormatError("damaged", "The .spz header is damaged");
    if (!count) throw new SplatFormatError("empty", "The model has no splats");
    // No file packs its positions better than this; the header is wrong then.
    if (count * 9 > file.size * 1100) throw new SplatFormatError("damaged", "The .spz header is damaged");

    // Band 4 is left out: neither the viewers nor the trainer know it.
    const degree = Math.min(stored, 3) as ShDegree;
    const storedPerChannel = (stored + 1) ** 2 - 1;
    const perChannel = SH_COEFFICIENTS[degree];
    const { bytes, table } = createPly(count, degree, "read from .spz");
    const { data, stride, position, color, rest, opacity, scale, rotation } = table;
    const widths = [version === 1 ? 6 : 9, 1, 3, 3, version < 3 ? 3 : 4, storedPerChannel * 3];
    const total = widths.reduce((a, b) => a + b);
    let before = 0;
    const section = async (size: number, take: (b: Uint8Array, at: number, row: number) => void) => {
      await reader.records(count, size, (b, at, i) => {
        take(b, at, i * stride);
        if (i % BATCH === 0) progress?.((before + (size * i) / count) / total);
      });
      before += size;
    };

    await section(widths[0], (b, at, row) => {
      for (let a = 0; a < 3; a++) {
        const value = version === 1
          ? half(b[at + a * 2] | (b[at + a * 2 + 1] << 8))
          : ((b[at + a * 3] << 8) | (b[at + a * 3 + 1] << 16) | (b[at + a * 3 + 2] << 24)) / 256 * unit;
        data[row + position[a]] = a ? -value : value;
      }
    });
    await section(1, (b, at, row) => {
      data[row + opacity] = logit(b[at] / 255);
    });
    await section(3, (b, at, row) => {
      for (let c = 0; c < 3; c++) data[row + color[c]] = (b[at + c] / 255 - 0.5) / COLOR_SCALE;
    });
    await section(3, (b, at, row) => {
      for (let a = 0; a < 3; a++) data[row + scale[a]] = b[at + a] / 16 - 10;
    });
    const q = new Float64Array(4);
    await section(widths[4], (b, at, row) => {
      let sum = 0;
      let left = 3;
      if (version < 3) {
        for (let k = 0; k < 3; k++) q[k] = b[at + k] / 127.5 - 1;
      } else {
        let packed = b[at] | (b[at + 1] << 8) | (b[at + 2] << 16) | (b[at + 3] << 24);
        left = packed >>> 30;
        for (let k = 3; k >= 0; k--) {
          if (k === left) continue;
          q[k] = ((packed & 511) / 511) * Math.SQRT1_2 * (packed & 512 ? -1 : 1);
          packed >>>= 10;
        }
      }
      for (let k = 0; k < 4; k++) if (k !== left) sum += q[k] * q[k];
      q[left] = Math.sqrt(Math.max(0, 1 - sum));
      data[row + rotation[0]] = q[3];
      data[row + rotation[1]] = q[0];
      data[row + rotation[2]] = -q[1];
      data[row + rotation[3]] = -q[2];
    });
    if (stored) {
      await section(widths[5], (b, at, row) => {
        for (let k = 0; k < perChannel; k++) {
          for (let c = 0; c < 3; c++) data[row + rest[c * perChannel + k]] = ((b[at + k * 3 + c] - 128) / 128) * SH_SIGNS[k];
        }
      });
    }
    return bytes;
  } finally {
    reader.cancel();
  }
}

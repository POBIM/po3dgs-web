// SPDX-License-Identifier: MIT
/**
 * Trained models as `.ply`: the binary layout of the original 3D Gaussian Splatting release,
 * which our trainer writes too. Columns are found by name, so files with other columns, or
 * with fewer colour bands, work as well.
 */
import { SplatFormatError } from "./errors";

export type Bytes = Uint8Array<ArrayBuffer>;
export type ShDegree = 0 | 1 | 2 | 3;

/** Colour coefficients of a channel above the base colour, by degree. */
export const SH_COEFFICIENTS = [0, 3, 8, 15] as const;

/**
 * What the desktop app calls "Remove dust (transparent splats)": it drops splats under 5%
 * opacity (PO3DGS/src/pages/result.rs, and `opacity_filter` in PO3DGS/src/engine/sfm/ply.rs).
 */
export const DUST_MIN_OPACITY = 0.05;

const HEADER_LIMIT = 1 << 20;
const SIZES: Record<string, number> = {
  char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};

interface Column {
  type: string;
  /** Bytes from the start of the row. */
  offset: number;
}

export interface PlyHeader {
  count: number;
  /** Bytes of a row. */
  stride: number;
  /** Where the rows start. */
  body: number;
  columns: Map<string, Column>;
  /** The `element vertex N` line, without its line end. */
  countLine: [number, number];
}

/** One splat per row of floats. */
export interface SplatTable {
  count: number;
  data: Float32Array<ArrayBuffer>;
  /** Floats from one row to the next. */
  stride: number;
  degree: ShDegree;
  /** Which float of a row holds what. Rotations are w, x, y, z. */
  position: number[];
  color: number[];
  /** All of red, then green, then blue; always next to each other. */
  rest: number[];
  opacity: number;
  scale: number[];
  rotation: number[];
}

export function isPly(bytes: Uint8Array): boolean {
  return bytes[0] === 0x70 && bytes[1] === 0x6c && bytes[2] === 0x79 && (bytes[3] === 10 || bytes[3] === 13);
}

export function readHeader(bytes: Uint8Array): PlyHeader {
  if (!isPly(bytes)) throw new SplatFormatError("unknown", "This is not a .ply file");
  const text = new TextDecoder("latin1").decode(bytes.subarray(0, HEADER_LIMIT));
  const elements: { name: string; count: number; stride: number; columns: Map<string, Column>; line: [number, number] }[] = [];
  let binary = false;
  let at = 0;
  let body = 0;
  while (!body) {
    const end = text.indexOf("\n", at);
    if (end < 0) throw new SplatFormatError("damaged", "The .ply header has no end");
    const line = text.slice(at, end).trimEnd();
    const words = line.trim().split(/\s+/);
    if (words[0] === "end_header") body = end + 1;
    else if (words[0] === "format") {
      if (words[1] !== "binary_little_endian") {
        throw new SplatFormatError("unsupported", `Only binary little-endian .ply files can be read, not ${words[1]}`);
      }
      binary = true;
    } else if (words[0] === "element") {
      const count = Number(words[2]);
      if (!Number.isSafeInteger(count) || count < 0) throw new SplatFormatError("damaged", `Bad .ply element count: ${line}`);
      elements.push({ name: words[1], count, stride: 0, columns: new Map(), line: [at, at + line.length] });
    } else if (words[0] === "property") {
      const element = elements.at(-1);
      const size = SIZES[words[1]];
      if (words[1] === "list") throw new SplatFormatError("unsupported", "This .ply holds a mesh, not splats");
      if (!element || !size) throw new SplatFormatError("damaged", `Bad .ply property: ${line}`);
      element.columns.set(words[2], { type: words[1], offset: element.stride });
      element.stride += size;
    }
    at = end + 1;
  }
  if (!binary) throw new SplatFormatError("damaged", "The .ply header names no format");
  for (const { name, count, stride, columns, line } of elements) {
    if (name === "vertex") {
      if (!stride || body + count * stride > bytes.length) {
        throw new SplatFormatError("damaged", "The .ply file is shorter than its header says");
      }
      return { count, stride, body, columns, countLine: line };
    }
    body += count * stride;
  }
  throw new SplatFormatError("unsupported", "This .ply holds no splats");
}

const VEC = (name: string, n: number) => Array.from({ length: n }, (_, i) => `${name}_${i}`);
const NEEDED = ["x", "y", "z", ...VEC("f_dc", 3), "opacity", ...VEC("scale", 3), ...VEC("rot", 4)];

/** The degree of the colour bands, after checking that the file holds splats. */
export function checkSplats(header: PlyHeader): ShDegree {
  const missing = NEEDED.filter((name) => !header.columns.has(name));
  if (missing.length) {
    const packed = header.columns.has("packed_position") ? " It is a compressed .ply, which cannot be read here." : "";
    throw new SplatFormatError("unsupported", `This .ply holds no splats: it has no ${missing[0]}.${packed}`);
  }
  const rest = [...header.columns.keys()].filter((name) => name.startsWith("f_rest_")).length;
  const degree = SH_COEFFICIENTS.findIndex((n) => n * 3 === rest);
  if (degree < 0 || VEC("f_rest", rest).some((name) => !header.columns.has(name))) {
    throw new SplatFormatError("unsupported", `${rest} f_rest columns are no known colour layout`);
  }
  if (!header.count) throw new SplatFormatError("empty", "The model has no splats");
  return degree as ShDegree;
}

function reader(view: DataView, type: string): (at: number) => number {
  switch (type) {
    case "char": case "int8": return (at) => view.getInt8(at);
    case "uchar": case "uint8": return (at) => view.getUint8(at);
    case "short": case "int16": return (at) => view.getInt16(at, true);
    case "ushort": case "uint16": return (at) => view.getUint16(at, true);
    case "int": case "int32": return (at) => view.getInt32(at, true);
    case "uint": case "uint32": return (at) => view.getUint32(at, true);
    case "double": case "float64": return (at) => view.getFloat64(at, true);
    default: return (at) => view.getFloat32(at, true);
  }
}

/**
 * The rows of a model as floats. Needs no second copy for rows of floats, which is what
 * trainers write: it moves them inside `bytes` by up to three bytes, so that they line up.
 * `bytes` is no longer a valid `.ply` afterwards.
 */
export function openTable(bytes: Bytes): SplatTable {
  const header = readHeader(bytes);
  const degree = checkSplats(header);
  const rest = VEC("f_rest", SH_COEFFICIENTS[degree] * 3);
  const { count, columns } = header;
  // Rows of floats with the colour bands in a block: what every trainer writes.
  const floats = [...columns.values()].every((c) => c.type === "float" || c.type === "float32")
    && rest.every((name, k) => columns.get(name)!.offset === columns.get(rest[0])!.offset + k * 4);

  let data: Float32Array<ArrayBuffer>;
  let stride: number;
  let place: (name: string) => number;
  if (floats) {
    const from = bytes.byteOffset + header.body;
    const aligned = from & ~3;
    const size = count * header.stride;
    if (aligned !== from) new Uint8Array(bytes.buffer).copyWithin(aligned, from, from + size);
    stride = header.stride / 4;
    data = new Float32Array(bytes.buffer, aligned, count * stride);
    place = (name) => columns.get(name)!.offset / 4;
  } else {
    const names = [...NEEDED, ...rest];
    const view = new DataView(bytes.buffer, bytes.byteOffset + header.body, count * header.stride);
    stride = names.length;
    data = new Float32Array(count * stride);
    names.forEach((name, column) => {
      const { type, offset } = columns.get(name)!;
      const read = reader(view, type);
      for (let i = 0; i < count; i++) data[i * stride + column] = read(i * header.stride + offset);
    });
    place = (name) => names.indexOf(name);
  }
  return {
    count, data, stride, degree,
    position: ["x", "y", "z"].map(place),
    color: VEC("f_dc", 3).map(place),
    rest: rest.map(place),
    opacity: place("opacity"),
    scale: VEC("scale", 3).map(place),
    rotation: VEC("rot", 4).map(place),
  };
}

/** The stored (logit) opacity from which a splat stays, worked out as the desktop app does. */
export function opacityThreshold(minOpacity: number | undefined): number {
  if (!minOpacity) return -Infinity;
  if (!(minOpacity > 0 && minOpacity < 1)) throw new RangeError("minOpacity must be between 0 and 1");
  const p = Math.fround(minOpacity);
  return Math.log(p / (1 - p));
}

/**
 * The rows to write, in file order: those opaque enough, and free of values that are not
 * numbers, which the compressed formats cannot store.
 */
export function selectRows(table: SplatTable, minOpacity?: number): Uint32Array<ArrayBuffer> {
  const { count, data, stride, opacity } = table;
  const threshold = opacityThreshold(minOpacity);
  const used = [...table.position, ...table.color, ...table.rest, opacity, ...table.scale, ...table.rotation];
  const rows = new Uint32Array(count);
  let kept = 0;
  for (let i = 0; i < count; i++) {
    const row = i * stride;
    if (data[row + opacity] < threshold) continue;
    let sum = 0;
    for (let k = 0; k < used.length; k++) sum += data[row + used[k]] * 0;
    if (sum === 0) rows[kept++] = i;
  }
  if (!kept) throw new SplatFormatError("empty", "No splat is left to write");
  return rows.subarray(0, kept);
}

/**
 * Drops the splats less opaque than `minOpacity`, inside `bytes` itself. Like the desktop's
 * `opacity_filter` it keeps finite opacities from the threshold up, copies rows byte for byte,
 * and keeps the length of the header by padding its count with spaces.
 */
export function filterPly(bytes: Bytes, minOpacity?: number): { bytes: Bytes; splats: number } {
  const header = readHeader(bytes);
  checkSplats(header);
  const { count, stride, body, countLine } = header;
  if (!minOpacity) return { bytes, splats: count };
  const threshold = opacityThreshold(minOpacity);
  const { type, offset } = header.columns.get("opacity")!;
  const read = reader(new DataView(bytes.buffer, bytes.byteOffset + body, count * stride), type);
  let kept = 0;
  // Neighbours that stay move together, which is far quicker than row by row.
  let run = 0;
  const flush = (end: number) => {
    if (run !== kept) bytes.copyWithin(body + kept * stride, body + run * stride, body + end * stride);
    kept += end - run;
  };
  for (let i = 0; i < count; i++) {
    const value = read(i * stride + offset);
    if (value >= threshold && value < Infinity) continue;
    flush(i);
    run = i + 1;
  }
  flush(count);
  if (!kept) throw new SplatFormatError("empty", "No splat is that opaque");
  const tail = body + count * stride;
  bytes.copyWithin(body + kept * stride, tail);
  const line = `element vertex ${kept}`.padEnd(countLine[1] - countLine[0]);
  bytes.set(new TextEncoder().encode(line), countLine[0]);
  return { bytes: bytes.subarray(0, bytes.length - (count - kept) * stride), splats: kept };
}

/** An empty model with the columns our trainer writes, to be filled through `table`. */
export function createPly(count: number, degree: ShDegree, comment: string): { bytes: Bytes; table: SplatTable } {
  const names = ["x", "y", "z", "nx", "ny", "nz", ...VEC("f_dc", 3), ...VEC("f_rest", SH_COEFFICIENTS[degree] * 3),
    "opacity", ...VEC("scale", 3), ...VEC("rot", 4)];
  const head = `ply\nformat binary_little_endian 1.0\ncomment ${comment}`;
  const tail = `\nelement vertex ${count}\n${names.map((name) => `property float ${name}\n`).join("")}end_header\n`;
  // Padded so that the rows can be read as floats in place.
  const header = new TextEncoder().encode(head + " ".repeat((4 - ((head.length + tail.length) % 4)) % 4) + tail);
  let bytes: Bytes;
  try {
    bytes = new Uint8Array(header.length + count * names.length * 4);
  } catch {
    throw new SplatFormatError("too-large", `There is not enough memory for ${count} splats`);
  }
  bytes.set(header);
  const place = (list: string[]) => list.map((name) => names.indexOf(name));
  return {
    bytes,
    table: {
      count,
      data: new Float32Array(bytes.buffer, header.length, count * names.length),
      stride: names.length,
      degree,
      position: place(["x", "y", "z"]),
      color: place(VEC("f_dc", 3)),
      rest: place(VEC("f_rest", SH_COEFFICIENTS[degree] * 3)),
      opacity: names.indexOf("opacity"),
      scale: place(VEC("scale", 3)),
      rotation: place(VEC("rot", 4)),
    },
  };
}

/** Stored opacity of an alpha of 0 to 1, kept finite at both ends. */
export function logit(alpha: number): number {
  const p = Math.min(1 - 1 / 1020, Math.max(1 / 1020, alpha));
  return Math.log(p / (1 - p));
}

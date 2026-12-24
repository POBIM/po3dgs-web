// SPDX-License-Identifier: MIT
/**
 * What an Insta360 camera writes behind its .insv video: which lens is where, and how each of them
 * sees, as measured in the factory. The format is from the notes of freeKC/raw360-formats (MIT),
 * checked on recordings of an X3, X4, X4 Air, X5 and X6.
 */

/** How a fisheye lens draws: a ray at `t` radians from the axis lands `focal (t + k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9)` from the centre. */
export interface LensModel {
  /** Focal length and centre, as shares of the edge of the square picture. */
  focal: number;
  cx: number;
  cy: number;
  k: [number, number, number, number];
}

export interface Insta360Info {
  /** Such as "Insta360 X5"; empty when the file does not tell. */
  model: string;
  /** Whether the pictures are panoramas that the camera has stitched itself. */
  stitched: boolean;
  /** Whether the first video track holds the second lens, as on the X4 and X5. */
  swapped: boolean;
  /** Both lenses in the order of the calibration; null when it cannot be read. */
  lenses: [LensModel, LensModel] | null;
}

const MAGIC = "8db42d694ccc418790edff439fe026bf";
const TAIL_BYTES = 72;
const FOOTER_BYTES = 6;
const METADATA = 1;
/** A metadata record is a few kilobytes. */
const MAX_METADATA_BYTES = 1 << 20;
/** The model is fitted up to here, a little beyond what is used of the picture. */
const FITTED_DEG = 100;

const view = async (file: Blob, from: number, bytes: number) => new DataView(await file.slice(from, from + bytes).arrayBuffer());

/** The metadata record of the trailer, or null when the file has none. */
async function readMetadata(file: Blob): Promise<Uint8Array<ArrayBuffer> | null> {
  if (file.size < TAIL_BYTES + FOOTER_BYTES) return null;
  const tail = await view(file, file.size - TAIL_BYTES, TAIL_BYTES);
  if (new TextDecoder("latin1").decode(tail.buffer.slice(40)) !== MAGIC) return null;
  const start = file.size - tail.getUint32(32, true);
  const record = async (at: number, bytes: number) =>
    at >= start && bytes <= MAX_METADATA_BYTES ? new Uint8Array(await file.slice(at, at + bytes).arrayBuffer()) : null;

  // Every record ends with its format, number and length. Newer cameras put a list of all at the end.
  for (let end = file.size - TAIL_BYTES; end - FOOTER_BYTES >= start; ) {
    const footer = await view(file, end - FOOTER_BYTES, FOOTER_BYTES);
    const [format, id, bytes] = [footer.getUint8(0), footer.getUint8(1), footer.getUint32(2, true)];
    const at = end - FOOTER_BYTES - bytes;
    if (at < start) return null;
    if (id === METADATA) return record(at, bytes);
    if (format === 0 && id === 0) {
      const list = await view(file, at, bytes);
      for (let i = 0; i + 10 <= bytes; i += 10) {
        if (list.getUint8(i) === METADATA) return record(start + list.getUint32(i + 6, true), list.getUint32(i + 2, true));
      }
      return null;
    }
    end = at;
  }
  return null;
}

type Field = number | Uint8Array<ArrayBuffer>;

/** The fields of a protobuf message without its schema; the first of a number counts. */
function readFields(bytes: Uint8Array<ArrayBuffer>): Map<number, Field> {
  const fields = new Map<number, Field>();
  let at = 0;
  const varint = () => {
    let value = 0;
    for (let shift = 1; at < bytes.length; shift *= 128) {
      const byte = bytes[at++];
      value += (byte & 127) * shift;
      if (byte < 128) break;
    }
    return value;
  };
  while (at < bytes.length) {
    const key = varint();
    const [number, type] = [Math.floor(key / 8), key % 8];
    let value: Field;
    if (type === 0) value = varint();
    else if (type === 1 || type === 2 || type === 5) {
      const length = type === 1 ? 8 : type === 5 ? 4 : varint();
      value = bytes.slice(at, at + length);
      at += length;
    } else break;
    if (!fields.has(number)) fields.set(number, value);
  }
  return fields;
}

/** Solves `a x = b` for a small well-behaved matrix, given as rows with `b` at their end. */
function solve(rows: number[][]): number[] {
  const n = rows.length;
  for (let i = 0; i < n; i++) {
    const pivot = rows.slice(i).reduce((best, row, j) => (Math.abs(row[i]) > Math.abs(rows[best][i]) ? i + j : best), i);
    [rows[i], rows[pivot]] = [rows[pivot], rows[i]];
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const factor = rows[j][i] / rows[i][i];
      for (let c = i; c <= n; c++) rows[j][c] -= factor * rows[i][c];
    }
  }
  return rows.map((row, i) => row[n] / row[i]);
}

/** The numbers of the closest model for a lens that draws a ray at `t` radians `radius(t)` from its centre. */
function fit(radius: (t: number) => number): Pick<LensModel, "focal" | "k"> {
  const most = (FITTED_DEG * Math.PI) / 180;
  const rows = Array.from({ length: 5 }, () => new Array<number>(6).fill(0));
  for (let i = 1; i <= 200; i++) {
    // Powers of a number up to 1 keep the sums in one range.
    const s = i / 200;
    const powers = [s, s ** 3, s ** 5, s ** 7, s ** 9];
    const r = radius(s * most);
    for (const [a, row] of rows.entries()) {
      for (const [b, power] of powers.entries()) row[b] += powers[a] * power;
      row[5] += powers[a] * r;
    }
  }
  const [focal, ...k] = solve(rows).map((c, i) => c / most ** (2 * i + 1));
  return { focal, k: k.map((c) => c / focal) as LensModel["k"] };
}

/**
 * Both lenses from a calibration text: for each lens xi, fx, fy, cx, cy, three turns and three shifts,
 * the bends k1, k2, ..., some small terms, and the size of a canvas with the pictures of all lenses side
 * by side. Version 3 has 19 numbers for a lens and three bends, version 6 has 27 and five. `cut` is the
 * side of the square on the canvas that a video frame shows.
 */
export function readCalibration(text: string, cut: number | null): [LensModel, LensModel] | null {
  const numbers = text.split("_").map(Number);
  const [each, bends] = numbers.length === 40 ? [19, 3] : numbers.length === 56 ? [27, 5] : [0, 0];
  if (!each || numbers[0] !== 2 || numbers.some((n) => !Number.isFinite(n))) return null;
  const lenses = [0, 1].map((lens): LensModel | null => {
    const of = numbers.slice(1 + lens * each, 1 + (lens + 1) * each);
    const [xi, fx, fy, cx, cy] = of;
    const k = of.slice(11, 11 + bends);
    const [width, height] = of.slice(each - 3);
    const side = cut || height;
    const area = width / 2;
    if (!(fx > 0 && fy > 0 && side > 0 && side <= height && area >= side)) return null;
    // Mei's model: a point on a sphere seen from `xi` behind its centre, then bent.
    const radius = (t: number) => {
      const x = Math.sin(t) / (Math.cos(t) + xi);
      const q = x * x;
      return (((fx + fy) / 2) * x * (1 + k.reduceRight((sum, bend) => (sum + bend) * q, 0))) / side;
    };
    return { ...fit(radius), cx: (cx - lens * area - (area - side) / 2) / side, cy: (cy - (height - side) / 2) / side };
  });
  return lenses[0] && lenses[1] ? [lenses[0], lenses[1]] : null;
}

/** Null for a file without the trailer of an Insta360. */
export async function readInsta360(file: Blob): Promise<Insta360Info | null> {
  const metadata = await readMetadata(file);
  if (!metadata) return null;
  const fields = readFields(metadata);
  const text = (number: number) => {
    const value = fields.get(number);
    return value instanceof Uint8Array ? new TextDecoder().decode(value) : "";
  };
  const cutField = fields.get(27);
  const cut = cutField instanceof Uint8Array ? readFields(cutField).get(3) : null;
  const side = typeof cut === "number" ? cut : null;
  return {
    model: text(2),
    stitched: fields.get(129) === 6,
    // Said by 80, and since the X5 by 131 as well. The X3 has neither, nor two tracks.
    swapped: fields.get(80) !== 2 && fields.get(131) !== 3,
    // The X6 only has the newer text.
    lenses: readCalibration(text(54), side) ?? readCalibration(text(111), side),
  };
}

/** How far from the centre, as a share of the edge, a lens draws what is `degrees` from its axis. */
export function radiusAt({ focal, k }: LensModel, degrees: number): number {
  const t = (degrees * Math.PI) / 180;
  const q = t * t;
  return focal * t * (1 + q * (k[0] + q * (k[1] + q * (k[2] + q * k[3]))));
}

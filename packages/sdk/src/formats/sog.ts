// SPDX-License-Identifier: MIT
/**
 * SOG, the compressed splats of PlayCanvas: numbers stored as pictures, in a .zip. Written from
 * the format descriptions at
 * https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/ (versions 2 and 3).
 *
 * Writes version 2, which every reader takes, the desktop app included. Reads versions 2 and 3.
 *
 * Steps of the stored values: positions 1/65,535 of the (logarithmic) extent along each axis,
 * sizes and colours the nearest of 256 fitted numbers, opacity 1/255, rotations 1/180 a
 * component, and the colour bands the nearest of up to 65,536 fitted sets.
 */
import { buildCodebook, buildPalette } from "./cluster";
import { SplatFormatError } from "./errors";
import { sortAlongCurve, squeezedBounds, squeeze } from "./order";
import { SH_COEFFICIENTS, createPly, logit, type Bytes, type ShDegree, type SplatTable } from "./ply";
import type { Progress } from "./streams";
import { decodeWebp, type Picture } from "./webp-decode";
import { encodeWebp } from "./webp-encode";
import { openZip, writeZip } from "./zip";

const PALETTE_ACROSS = 64;
const MAX_PALETTE = 65536;
/** Side of the squares that consecutive splats fill; the same as the regions of the encoder. */
const SQUARE = 16;

interface Meta {
  version: number;
  count: number;
  means: { mins: number[]; maxs: number[]; files: string[] };
  scales: { codebook: number[]; files: string[] };
  quats: { files: string[] };
  sh0: { codebook: number[]; files: string[] };
  shN?: { count: number; bands: number; codebook: number[]; files: string[] };
}

/** Puts splats that follow each other into the same square of the picture, so that squares are alike inside. */
function layOut(rows: Uint32Array, width: number): Uint32Array {
  const placed = new Uint32Array(rows.length);
  let next = 0;
  for (let top = 0; top * width < rows.length; top += SQUARE) {
    for (let left = 0; left < width; left += SQUARE) {
      for (let y = top; y < top + SQUARE; y++) {
        for (let x = left; x < Math.min(width, left + SQUARE); x++) {
          const pixel = y * width + x;
          if (pixel < rows.length) placed[pixel] = rows[next++];
        }
      }
    }
  }
  return placed;
}

/** The shortest text that reads back as the same 32-bit number. */
const short = (values: ArrayLike<number>) => Array.from(values, (v) => Number(Math.fround(v).toPrecision(9)));

export async function writeSog(table: SplatTable, selected: Uint32Array<ArrayBuffer>, progress?: Progress): Promise<Bytes> {
  const { data, stride, position, color, opacity, scale, rotation, rest, degree } = table;
  const count = selected.length;
  const width = Math.ceil(Math.sqrt(count) / 4) * 4;
  const height = Math.ceil(count / width / 4) * 4;
  if (width > 16384) throw new SplatFormatError("too-large", "The model has too many splats for .sog");
  const { mins, maxs } = squeezedBounds(table, selected);
  const rows = layOut(sortAlongCurve(table, selected, mins, maxs), width);

  // Share of the time, roughly; the colour bands take most of it.
  const steps = degree ? { plain: 0.3, bands: 0.6 } : { plain: 1, bands: 0 };
  let done = 0;
  const step = (share: number) => progress?.((done += share));
  const files: { name: string; bytes: Uint8Array }[] = [];

  const picture = (name: string, fill: (rgba: Uint8Array, at: number, row: number, i: number) => void) => {
    const rgba = new Uint8Array(width * height * 4);
    for (let i = 0; i < count; i++) {
      rgba[i * 4 + 3] = 255;
      fill(rgba, i * 4, rows[i] * stride, i);
    }
    for (let at = count * 4 + 3; at < rgba.length; at += 4) rgba[at] = 255;
    files.push({ name, bytes: encodeWebp({ width, height, rgba }) });
  };

  const unit = mins.map((min, a) => (maxs[a] > min ? 65535 / (maxs[a] - min) : 0));
  const place = (row: number, a: number) => Math.round((squeeze(data[row + position[a]]) - mins[a]) * unit[a]);
  picture("means_l.webp", (rgba, at, row) => {
    for (let a = 0; a < 3; a++) rgba[at + a] = place(row, a);
  });
  step(steps.plain / 5);
  picture("means_u.webp", (rgba, at, row) => {
    for (let a = 0; a < 3; a++) rgba[at + a] = place(row, a) >> 8;
  });
  step(steps.plain / 5);

  const sizes = buildCodebook(data, stride, scale, rows);
  picture("scales.webp", (rgba, at, row) => {
    for (let a = 0; a < 3; a++) rgba[at + a] = sizes.index(data[row + scale[a]]);
  });
  step(steps.plain / 5);

  picture("quats.webp", (rgba, at, row) => {
    // The three smallest of w, x, y, z; which one is left out goes into the alpha.
    let norm = 0;
    let largest = 0;
    for (let k = 0; k < 4; k++) {
      const v = data[row + rotation[k]];
      norm += v * v;
      if (Math.abs(v) > Math.abs(data[row + rotation[largest]])) largest = k;
    }
    const factor = norm > 0 ? (Math.SQRT2 / 2 / Math.sqrt(norm)) * (data[row + rotation[largest]] < 0 ? -1 : 1) : 0;
    for (let k = 0, c = 0; k < 4; k++) {
      if (k !== largest) rgba[at + c++] = Math.round((data[row + rotation[k]] * factor + 0.5) * 255);
    }
    rgba[at + 3] = 252 + largest;
  });
  step(steps.plain / 5);

  const colors = buildCodebook(data, stride, color, rows);
  picture("sh0.webp", (rgba, at, row) => {
    for (let c = 0; c < 3; c++) rgba[at + c] = colors.index(data[row + color[c]]);
    rgba[at + 3] = Math.round(255 / (1 + Math.exp(-data[row + opacity])));
  });
  step(steps.plain / 5);

  const meta: Meta & { asset: { generator: string } } = {
    version: 2,
    asset: { generator: "po3dgs-web" },
    count,
    means: { mins, maxs, files: ["means_l.webp", "means_u.webp"] },
    scales: { codebook: short(sizes.values), files: ["scales.webp"] },
    quats: { files: ["quats.webp"] },
    sh0: { codebook: short(colors.values), files: ["sh0.webp"] },
  };

  if (degree) {
    const before = done;
    const size = Math.min(MAX_PALETTE, 2 ** Math.floor(Math.log2(count)));
    const palette = buildPalette(table, rows, size, (part) => progress?.(before + part * steps.bands));
    done = before + steps.bands;
    const perChannel = SH_COEFFICIENTS[degree];
    const bands = buildCodebook(palette.entries, rest.length, rest.map((_, d) => d), null, palette.size);
    const across = PALETTE_ACROSS * perChannel;
    const down = Math.ceil(palette.size / PALETTE_ACROSS);
    const rgba = new Uint8Array(across * down * 4).fill(255);
    for (let e = 0; e < palette.size; e++) {
      for (let k = 0; k < perChannel; k++) {
        const at = (Math.floor(e / PALETTE_ACROSS) * across + (e % PALETTE_ACROSS) * perChannel + k) * 4;
        for (let c = 0; c < 3; c++) rgba[at + c] = bands.index(palette.entries[e * rest.length + c * perChannel + k]);
      }
    }
    files.push({ name: "shN_centroids.webp", bytes: encodeWebp({ width: across, height: down, rgba }) });
    picture("shN_labels.webp", (rgba, at, _row, i) => {
      rgba[at] = palette.labels[i];
      rgba[at + 1] = palette.labels[i] >> 8;
    });
    meta.shN = {
      count: palette.size, bands: degree, codebook: short(bands.values),
      files: ["shN_centroids.webp", "shN_labels.webp"],
    };
  }
  files.unshift({ name: "meta.json", bytes: new TextEncoder().encode(JSON.stringify(meta)) });
  const bytes = writeZip(files);
  progress?.(1);
  return bytes;
}

const damaged = (what: string) => new SplatFormatError("damaged", `The .sog model is damaged (${what})`);

function checkMeta(meta: Meta): void {
  const numbers = (list: unknown, n: number) => Array.isArray(list) && list.length >= n && list.every(Number.isFinite);
  const files = (part: { files: string[] } | undefined, n: number) =>
    Array.isArray(part?.files) && part.files.length >= n && part.files.every((name) => typeof name === "string");
  if (!Number.isSafeInteger(meta.count) || meta.count < 0) throw damaged("count");
  if (!files(meta.means, 2) || !numbers(meta.means.mins, 3) || !numbers(meta.means.maxs, 3)) throw damaged("means");
  if (!files(meta.scales, 1) || !numbers(meta.scales.codebook, LEVELS)) throw damaged("scales");
  if (!files(meta.quats, 1)) throw damaged("quats");
  if (!files(meta.sh0, 1) || !numbers(meta.sh0.codebook, LEVELS)) throw damaged("sh0");
  const { shN } = meta;
  if (shN && (!files(shN, 2) || !numbers(shN.codebook, LEVELS) || !(shN.bands >= 1 && shN.bands <= 4) || !(shN.count >= 1))) {
    throw damaged("shN");
  }
}

const LEVELS = 256;

export async function readSog(file: Blob, progress?: Progress): Promise<Bytes> {
  const open = await openZip(file);
  let meta: Meta;
  try {
    meta = JSON.parse(new TextDecoder().decode(await open("meta.json"))) as Meta;
  } catch (error) {
    if (error instanceof SyntaxError) throw damaged("meta.json");
    throw error;
  }
  if (meta?.version !== 2 && meta?.version !== 3) {
    throw new SplatFormatError("unsupported", `.sog version ${meta?.version ?? 1} cannot be read`);
  }
  checkMeta(meta);
  const { version, count, means, scales, quats, sh0, shN } = meta;
  if (!count) throw new SplatFormatError("empty", "The model has no splats");

  const pictures = shN ? 7 : 5;
  let read = 0;
  const picture = async (name: string, needed = count): Promise<Picture> => {
    const image = decodeWebp(await open(name));
    if (image.width * image.height < needed) throw damaged(name);
    progress?.(++read / pictures);
    return image;
  };
  const low = await picture(means.files[0]);
  // Band 4 is left out: neither the viewers nor the trainer know it.
  const degree = Math.min(shN?.bands ?? 0, 3) as ShDegree;
  const { bytes, table } = createPly(count, degree, "read from .sog");
  const { data, stride, position, color, opacity, scale, rotation, rest } = table;

  const high = await picture(means.files[1]);
  for (let a = 0; a < 3; a++) {
    const min = means.mins[a];
    const unit = (means.maxs[a] - min) / 65535;
    for (let i = 0; i < count; i++) {
      const v = min + ((high.rgba[i * 4 + a] << 8) | low.rgba[i * 4 + a]) * unit;
      data[i * stride + position[a]] = Math.sign(v) * Math.expm1(Math.abs(v));
    }
  }

  let { rgba } = await picture(scales.files[0]);
  for (let i = 0; i < count; i++) {
    for (let a = 0; a < 3; a++) data[i * stride + scale[a]] = scales.codebook[rgba[i * 4 + a]];
  }

  ({ rgba } = await picture(quats.files[0]));
  for (let i = 0; i < count; i++) {
    const row = i * stride;
    if (version === 2) {
      const largest = rgba[i * 4 + 3] - 252;
      if (largest < 0) throw damaged("quats");
      let sum = 0;
      for (let k = 0, c = 0; k < 4; k++) {
        if (k === largest) continue;
        const v = (rgba[i * 4 + c++] / 255 - 0.5) * Math.SQRT2;
        data[row + rotation[k]] = v;
        sum += v * v;
      }
      data[row + rotation[largest]] = Math.sqrt(Math.max(0, 1 - sum));
    } else {
      const p = [0, 1, 2].map((a) => (rgba[i * 4 + a] - 128) / 127);
      const r = Math.hypot(p[0], p[1], p[2]);
      const angle = (Math.PI / 2) * r;
      data[row + rotation[0]] = Math.cos(angle);
      for (let a = 0; a < 3; a++) data[row + rotation[a + 1]] = r ? (p[a] * Math.sin(angle)) / r : 0;
    }
  }

  ({ rgba } = await picture(sh0.files[0]));
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < 3; c++) data[i * stride + color[c]] = sh0.codebook[rgba[i * 4 + c]];
    const a = rgba[i * 4 + 3];
    // Version 3 can hold more than 1, which a .ply cannot.
    data[i * stride + opacity] = logit(version === 2 ? a / 255 : (a / 204) ** 2);
  }

  if (shN) {
    const stored = (shN.bands + 1) ** 2 - 1;
    const perChannel = SH_COEFFICIENTS[degree];
    const entries = await picture(shN.files[0], Math.ceil(shN.count / PALETTE_ACROSS) * PALETTE_ACROSS * stored);
    if (entries.width !== PALETTE_ACROSS * stored) throw damaged("shN");
    ({ rgba } = await picture(shN.files[1]));
    for (let i = 0; i < count; i++) {
      const label = rgba[i * 4] | (rgba[i * 4 + 1] << 8) | (version === 3 ? rgba[i * 4 + 2] << 16 : 0);
      if (label >= shN.count) throw damaged("shN");
      const at = (Math.floor(label / PALETTE_ACROSS) * entries.width + (label % PALETTE_ACROSS) * stored) * 4;
      for (let k = 0; k < perChannel; k++) {
        for (let c = 0; c < 3; c++) data[i * stride + rest[c * perChannel + k]] = shN.codebook[entries.rgba[at + k * 4 + c]];
      }
    }
  }
  return bytes;
}

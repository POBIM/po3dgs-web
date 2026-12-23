// SPDX-License-Identifier: MIT
/**
 * The part of MP4/MOV a frame sampler needs: the video track's codec, rotation, and where each
 * frame's bytes are. Reads only the index (`moov`), and skips boxes it does not know, so phone
 * files with odd metadata still open.
 */

export interface Mp4Frame {
  offset: number;
  size: number;
  /** Presentation time, seconds from the first frame shown. */
  time: number;
  key: boolean;
}

export interface Mp4Video {
  /** WebCodecs codec string. */
  codec: string;
  /** Decoder configuration record (avcC, hvcC, ...), when the codec has one. */
  description?: Uint8Array;
  width: number;
  height: number;
  /** Clockwise turn that makes the picture upright. */
  rotation: 0 | 90 | 180 | 270;
  /** In decoding order. */
  frames: Mp4Frame[];
}

interface Box {
  type: string;
  start: number;
  end: number;
}

const MAX_INDEX_BYTES = 256 * 1024 * 1024;

const typeAt = (v: DataView, at: number) =>
  String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));

/** Child boxes in `[start, end)`; stops at the first one that does not fit. */
function boxes(v: DataView, start: number, end: number): Box[] {
  const out: Box[] = [];
  let at = start;
  while (at + 8 <= end) {
    let size = v.getUint32(at);
    let header = 8;
    if (size === 1 && at + 16 <= end) {
      size = Number(v.getBigUint64(at + 8));
      header = 16;
    } else if (size === 0) {
      size = end - at;
    }
    if (size < header || at + size > end) break;
    out.push({ type: typeAt(v, at + 4), start: at + header, end: at + size });
    at += size;
  }
  return out;
}

function find(v: DataView, parent: Box, ...path: string[]): Box | undefined {
  let box: Box | undefined = parent;
  for (const type of path) {
    if (!box) return undefined;
    box = boxes(v, box.start, box.end).find((b) => b.type === type);
  }
  return box;
}

/** Locate `moov` by hopping over the file's top-level boxes, reading 16 bytes of each. */
async function readIndex(file: Blob): Promise<DataView | null> {
  let at = 0;
  while (at + 8 <= file.size) {
    const head = new DataView(await file.slice(at, at + 16).arrayBuffer());
    let size = head.getUint32(0);
    if (size === 1 && head.byteLength >= 16) size = Number(head.getBigUint64(8));
    else if (size === 0) size = file.size - at;
    if (size < 8) return null;
    if (typeAt(head, 4) === "moov") {
      return size <= MAX_INDEX_BYTES ? new DataView(await file.slice(at, at + size).arrayBuffer()) : null;
    }
    at += size;
  }
  return null;
}

const hex = (n: number, width = 0) => n.toString(16).toUpperCase().padStart(width, "0");
const two = (n: number) => String(n).padStart(2, "0");

/** WebCodecs codec string from the sample entry's configuration record (RFC 6381). */
/**
 * The HEVC decoder record with its profile, tier and level. Some cameras (Insta360 X4) leave them out
 * there; the picture settings (SPS) in the same record have them, too.
 */
export function wholeHevcConfig(config: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  const KNOWN_BYTES = 12;
  const SPS = 33;
  if (config.length < 23 || (config[1] & 0x1f) !== 0) return config;
  let at = 23;
  for (let arrays = config[22]; arrays > 0 && at + 3 <= config.length; arrays--) {
    const type = config[at] & 0x3f;
    let units = (config[at + 1] << 8) | config[at + 2];
    at += 3;
    for (; units > 0 && at + 2 <= config.length; units--) {
      const length = (config[at] << 8) | config[at + 1];
      const unit = config.subarray(at + 2, at + 2 + length);
      at += 2 + length;
      if (type !== SPS) continue;
      // A 3 after two zeros only keeps the data from looking like the start of a unit.
      const plain = unit.filter((byte, i) => !(byte === 3 && i >= 2 && unit[i - 1] === 0 && unit[i - 2] === 0));
      // Two bytes of header and one of numbers come first.
      if (plain.length < 3 + KNOWN_BYTES) return config;
      const whole = config.slice();
      whole.set(plain.subarray(3, 3 + KNOWN_BYTES), 1);
      return whole;
    }
  }
  return config;
}

export function codecString(entry: string, config: Uint8Array | undefined): string | null {
  if (!config) return null;
  switch (entry) {
    case "avc1":
    case "avc3":
      return config.length < 4 ? null : `${entry}.${hex(config[1], 2)}${hex(config[2], 2)}${hex(config[3], 2)}`;
    case "hvc1":
    case "hev1":
    case "dvh1":
    case "dvhe": {
      if (config.length < 13) return null;
      const space = ["", "A", "B", "C"][config[1] >> 6];
      const tier = config[1] & 0x20 ? "H" : "L";
      let flags = 0;
      for (let bit = 0; bit < 32; bit++) {
        if ((config[2 + (bit >> 3)] >> (7 - (bit & 7))) & 1) flags |= 1 << bit;
      }
      const constraints = Array.from(config.subarray(6, 12));
      while (constraints.length > 0 && constraints[constraints.length - 1] === 0) constraints.pop();
      // Dolby Vision phone clips carry a plain HEVC base layer; decode that.
      const name = entry === "dvh1" ? "hvc1" : entry === "dvhe" ? "hev1" : entry;
      return [
        name,
        `${space}${config[1] & 0x1f}`,
        hex(flags >>> 0),
        `${tier}${config[12]}`,
        ...constraints.map((c) => hex(c)),
      ].join(".");
    }
    case "av01": {
      if (config.length < 3) return null;
      const depth = config[2] & 0x40 ? (config[2] & 0x20 ? 12 : 10) : 8;
      const tier = config[2] & 0x80 ? "H" : "M";
      return `av01.${config[1] >> 5}.${two(config[1] & 0x1f)}${tier}.${two(depth)}`;
    }
    case "vp08":
      return "vp8";
    case "vp09":
      // A full box: version and flags come first.
      return config.length < 7 ? null : `vp09.${two(config[4])}.${two(config[5])}.${two(config[6] >> 4)}`;
    default:
      return null;
  }
}

const CONFIG_BOXES: Record<string, string> = {
  avc1: "avcC", avc3: "avcC",
  hvc1: "hvcC", hev1: "hvcC", dvh1: "hvcC", dvhe: "hvcC",
  av01: "av1C", vp08: "vpcC", vp09: "vpcC",
};

function rotationOf(v: DataView, tkhd: Box): 0 | 90 | 180 | 270 {
  const at = tkhd.start + (v.getUint8(tkhd.start) === 1 ? 52 : 40);
  const a = v.getInt32(at);
  const b = v.getInt32(at + 4);
  const turn = (Math.round(Math.atan2(b, a) / (Math.PI / 2)) + 4) % 4;
  return (turn * 90) as 0 | 90 | 180 | 270;
}

function frameTable(v: DataView, stbl: Box, timescale: number): Mp4Frame[] | null {
  const table = (type: string) => find(v, stbl, type);
  const stsz = table("stsz");
  const stsc = table("stsc");
  const stts = table("stts");
  const chunks = table("stco") ?? table("co64");
  if (!stsz || !stsc || !stts || !chunks) return null;

  const fixedSize = v.getUint32(stsz.start + 4);
  const count = v.getUint32(stsz.start + 8);
  const frames: Mp4Frame[] = new Array(count);

  // Byte ranges: chunks hold runs of frames.
  const long = chunks.type === "co64";
  const chunkCount = v.getUint32(chunks.start + 4);
  const runs = v.getUint32(stsc.start + 4);
  let n = 0;
  for (let run = 0; run < runs; run++) {
    const at = stsc.start + 8 + run * 12;
    const first = v.getUint32(at) - 1;
    const perChunk = v.getUint32(at + 4);
    const last = run + 1 < runs ? v.getUint32(at + 12) - 1 : chunkCount;
    for (let c = first; c < last && c < chunkCount; c++) {
      let offset = long
        ? Number(v.getBigUint64(chunks.start + 8 + c * 8))
        : v.getUint32(chunks.start + 8 + c * 4);
      for (let k = 0; k < perChunk && n < count; k++, n++) {
        const size = fixedSize || v.getUint32(stsz.start + 12 + n * 4);
        frames[n] = { offset, size, time: 0, key: false };
        offset += size;
      }
    }
  }
  if (n !== count) return null;

  // Decoding times, then the display offset of each frame.
  let i = 0;
  let decode = 0;
  for (let e = 0, entries = v.getUint32(stts.start + 4); e < entries; e++) {
    const repeat = v.getUint32(stts.start + 8 + e * 8);
    const delta = v.getUint32(stts.start + 12 + e * 8);
    for (let k = 0; k < repeat && i < count; k++, i++) {
      frames[i].time = decode;
      decode += delta;
    }
  }
  const ctts = table("ctts");
  if (ctts) {
    i = 0;
    for (let e = 0, entries = v.getUint32(ctts.start + 4); e < entries; e++) {
      const repeat = v.getUint32(ctts.start + 8 + e * 8);
      const shift = v.getInt32(ctts.start + 12 + e * 8);
      for (let k = 0; k < repeat && i < count; k++, i++) frames[i].time += shift;
    }
  }
  const first = frames.reduce((min, f) => Math.min(min, f.time), Infinity);
  for (const f of frames) f.time = (f.time - first) / timescale;

  const stss = table("stss");
  if (stss) {
    for (let e = 0, entries = v.getUint32(stss.start + 4); e < entries; e++) {
      const frame = frames[v.getUint32(stss.start + 8 + e * 4) - 1];
      if (frame) frame.key = true;
    }
  } else {
    for (const f of frames) f.key = true;
  }
  return frames;
}

/** The video track of an MP4/MOV file, or null when this reader cannot use the file. */
export async function readMp4Video(file: Blob): Promise<Mp4Video | null> {
  const v = await readIndex(file);
  if (!v) return null;
  const [moov] = boxes(v, 0, v.byteLength);
  for (const trak of boxes(v, moov.start, moov.end).filter((b) => b.type === "trak")) {
    const hdlr = find(v, trak, "mdia", "hdlr");
    if (!hdlr || typeAt(v, hdlr.start + 8) !== "vide") continue;
    const mdhd = find(v, trak, "mdia", "mdhd");
    const tkhd = find(v, trak, "tkhd");
    const stbl = find(v, trak, "mdia", "minf", "stbl");
    const stsd = stbl && find(v, stbl, "stsd");
    if (!mdhd || !tkhd || !stbl || !stsd) continue;

    const [entry] = boxes(v, stsd.start + 8, stsd.end);
    const configBox = entry && CONFIG_BOXES[entry.type];
    if (!configBox) continue;
    const record = boxes(v, entry.start + 78, entry.end).find((b) => b.type === configBox);
    const stored = record && new Uint8Array(v.buffer as ArrayBuffer, v.byteOffset + record.start, record.end - record.start).slice();
    const config = stored && configBox === "hvcC" ? wholeHevcConfig(stored) : stored;
    const codec = codecString(entry.type, config);
    if (!codec) continue;

    const timescale = v.getUint32(mdhd.start + (v.getUint8(mdhd.start) === 1 ? 20 : 12));
    const frames = timescale > 0 ? frameTable(v, stbl, timescale) : null;
    if (!frames || frames.length === 0) continue;
    return {
      codec,
      description: entry.type.startsWith("vp") ? undefined : config,
      width: v.getUint16(entry.start + 24),
      height: v.getUint16(entry.start + 26),
      rotation: rotationOf(v, tkhd),
      frames,
    };
  }
  return null;
}

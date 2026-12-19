// SPDX-License-Identifier: Apache-2.0
// The camera names and their focal lengths are from PO3DGS src/engine/media/mod.rs (f4d9086).
/**
 * What an MP4/MOV file says about the camera: its video tracks (a DJI Osmo 360 records two) and
 * the tags with make, model and focal length. Reads the index only.
 */
import { readMp4Video, type Mp4Video } from "../video/mp4";

interface Box {
  type: string;
  /** Of the whole box, and of what is in it. */
  at: number;
  start: number;
  end: number;
}

const MAX_INDEX_BYTES = 256 * 1024 * 1024;

const typeAt = (v: DataView, at: number) =>
  String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));

function boxes(v: DataView, start: number, end: number): Box[] {
  const out: Box[] = [];
  for (let at = start; at + 8 <= end; ) {
    let size = v.getUint32(at);
    let header = 8;
    if (size === 1 && at + 16 <= end) {
      size = Number(v.getBigUint64(at + 8));
      header = 16;
    } else if (size === 0) size = end - at;
    if (size < header || at + size > end) break;
    out.push({ type: typeAt(v, at + 4), at, start: at + header, end: at + size });
    at += size;
  }
  return out;
}

const child = (v: DataView, parent: Box | undefined, type: string, skip = 0) =>
  parent && boxes(v, parent.start + skip, parent.end).find((b) => b.type === type);

/** The file's `moov` box, whole. */
async function readMoov(file: Blob): Promise<DataView | null> {
  for (let at = 0; at + 8 <= file.size; ) {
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

/** A `moov` with one track only, which `readMp4Video` takes for a file. Offsets stay those of the real file. */
function singleTrack(v: DataView, trak: Box): Blob {
  const track = new Uint8Array(v.buffer as ArrayBuffer, v.byteOffset + trak.at, trak.end - trak.at);
  const header = new DataView(new ArrayBuffer(8));
  header.setUint32(0, 8 + track.length);
  header.setUint32(4, 0x6d6f6f76); // "moov"
  return new Blob([header, track]);
}

const decode = (v: DataView, start: number, end: number) =>
  new TextDecoder().decode(new Uint8Array(v.buffer as ArrayBuffer, v.byteOffset + start, end - start)).replace(/\0+$/, "").trim();

/** The names that ffmpeg gives the tags of the classic QuickTime and iTunes lists. */
const TAG_NAMES: Record<string, string> = { "\u00a9mak": "make", "\u00a9mod": "model" };

/** The text tags of the file, with lower-case names. The first of a name counts. */
function readTags(v: DataView, moov: Box): Map<string, string> {
  const tags = new Map<string, string>();
  const add = (name: string | undefined, value: string) => {
    const key = name?.toLowerCase();
    if (key && value && !tags.has(key)) tags.set(key, value);
  };
  const udta = child(v, moov, "udta");
  // QuickTime's `meta` is a plain box, that of MP4 starts with four bytes of version and flags.
  for (const meta of [child(v, moov, "meta"), child(v, udta, "meta")]) {
    const skip = child(v, meta, "hdlr") ? 0 : 4;
    const list = child(v, meta, "ilst", skip);
    if (!meta || !list) continue;
    const names: string[] = [];
    const keys = child(v, meta, "keys", skip);
    for (let at = (keys?.start ?? 0) + 8; keys && at + 8 <= keys.end; ) {
      const size = v.getUint32(at);
      if (size < 8 || at + size > keys.end) break;
      names.push(decode(v, at + 8, at + size));
      at += size;
    }
    for (const item of boxes(v, list.start, list.end)) {
      const data = child(v, item, "data");
      if (!data || data.end - data.start < 8) continue;
      const kind = v.getUint32(data.start);
      const at = data.start + 8;
      const size = data.end - at;
      let value = "";
      if (kind === 1) value = decode(v, at, data.end);
      else if (kind === 23 && size === 4) value = String(v.getFloat32(at));
      else if (kind === 24 && size === 8) value = String(v.getFloat64(at));
      else if (kind === 21 || kind === 22 || kind === 0 || (kind >= 65 && kind <= 78)) {
        if (size <= 4 && size > 0) value = String([v.getUint8(at), v.getUint8(at), size >= 2 ? v.getUint16(at) : 0, 0, size === 4 ? v.getUint32(at) : 0][size]);
      }
      add(names[v.getUint32(item.at + 4) - 1] ?? TAG_NAMES[item.type], value);
    }
  }
  for (const box of udta ? boxes(v, udta.start, udta.end) : []) {
    const name = TAG_NAMES[box.type];
    // A length, a language, then the text.
    if (name && box.end - box.start > 4) add(name, decode(v, box.start + 4, Math.min(box.end, box.start + 4 + v.getUint16(box.start))));
  }
  return tags;
}

export interface VideoContainer {
  /** The video tracks this reader knows, in the order of the file. */
  tracks: Mp4Video[];
  make: string | null;
  model: string | null;
  /** Focal length as on a 35 mm camera: from the file, or what the named camera has. */
  focal35mm: number | null;
}

/** Null when the file is no MP4 or MOV. */
export async function readContainer(file: Blob): Promise<VideoContainer | null> {
  const v = await readMoov(file);
  if (!v) return null;
  const [moov] = boxes(v, 0, v.byteLength);
  const tracks: Mp4Video[] = [];
  for (const trak of boxes(v, moov.start, moov.end).filter((b) => b.type === "trak")) {
    const track = await readMp4Video(singleTrack(v, trak));
    if (track) tracks.push(track);
  }
  const tags = readTags(v, moov);
  return { tracks, make: tag(tags, MAKE), model: tag(tags, MODEL), focal35mm: videoFocal35mm(tags) };
}

const MAKE = ["com.apple.quicktime.make", "make", "manufacturer"];
const MODEL = ["com.apple.quicktime.model", "model", "camera_model", "product"];
const FOCAL = [
  "com.apple.quicktime.camera.focal_length.35mm_equivalent",
  "focal_length_in_35mm_film",
  "focal_length_35mm",
  "lens_focal_length_35mm",
  "com.apple.quicktime.camera.focal_length_35mm",
];
const tag = (tags: Map<string, string>, names: string[]) => names.map((name) => tags.get(name)).find((value) => value) ?? null;

/** The main camera's focal length for a name that occurs in make and model; the first that fits counts. */
const CAMERAS: [name: RegExp, mm: number][] = [
  [/iphone|ipad/, 26],
  [/gopro/, 16],
  [/dji.*action|action.*dji/, 16],
  [/dji/, 24],
  [/samsung|pixel|xiaomi|oppo|vivo|oneplus|huawei/, 25],
];

/** A first focal length in millimetres for an ordinary video; the reconstruction refines it. */
export function videoFocal35mm(tags: Map<string, string>): number | null {
  const told = Number.parseFloat(tag(tags, FOCAL)?.match(/[\d.-]+/)?.[0] ?? "");
  if (told >= 8 && told <= 400) return told;
  const camera = `${tag(tags, MAKE) ?? ""} ${tag(tags, MODEL) ?? ""}`.toLowerCase();
  return CAMERAS.find(([name]) => name.test(camera))?.[1] ?? null;
}

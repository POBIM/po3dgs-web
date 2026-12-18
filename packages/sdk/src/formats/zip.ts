// SPDX-License-Identifier: MIT
/** The .zip around a SOG model, from PKWARE's APPNOTE: written uncompressed, as the pictures inside are packed. */
import { SplatFormatError } from "./errors";
import type { Bytes } from "./ply";
import { join } from "./streams";

const LOCAL = 0x04034b50;
const CENTRAL = 0x02014b50;
const END = 0x06054b50;
/** 1 January 1980, so that the same model gives the same file. */
const DATE = 0x21;

let crcTable: Uint32Array | null = null;

function crc32(bytes: Uint8Array): number {
  crcTable ??= Uint32Array.from({ length: 256 }, (_, n) => {
    for (let k = 0; k < 8; k++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
    return n;
  });
  let crc = -1;
  for (let i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
  return ~crc >>> 0;
}

export function writeZip(files: { name: string; bytes: Uint8Array }[]): Bytes {
  const parts: Uint8Array[] = [];
  const directory: Uint8Array[] = [];
  let at = 0;
  for (const { name, bytes } of files) {
    const path = new TextEncoder().encode(name);
    const crc = crc32(bytes);
    /** The fields that both headers share, from the version needed on. */
    const common = (view: DataView, from: number) => {
      view.setUint16(from, 20, true);
      view.setUint16(from + 8, DATE, true);
      view.setUint32(from + 10, crc, true);
      view.setUint32(from + 14, bytes.length, true);
      view.setUint32(from + 18, bytes.length, true);
      view.setUint16(from + 22, path.length, true);
    };
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, LOCAL, true);
    common(local, 4);
    parts.push(new Uint8Array(local.buffer), path, bytes);
    const central = new DataView(new ArrayBuffer(46));
    central.setUint32(0, CENTRAL, true);
    central.setUint16(4, 20, true);
    common(central, 6);
    central.setUint32(42, at, true);
    directory.push(new Uint8Array(central.buffer), path);
    at += 30 + path.length + bytes.length;
  }
  if (at > 0xffffffff) throw new SplatFormatError("too-large", "The model is too large for one .sog file");
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, END, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, directory.reduce((n, part) => n + part.length, 0), true);
  end.setUint32(16, at, true);
  return join([...parts, ...directory, new Uint8Array(end.buffer)]);
}

/** Reads the list of files; the function it gives reads one of them. */
export async function openZip(file: Blob): Promise<(name: string) => Promise<Bytes>> {
  const damaged = () => new SplatFormatError("damaged", "The .sog archive is damaged or incomplete");
  const tail = new DataView(await file.slice(Math.max(0, file.size - 65557)).arrayBuffer());
  let end = tail.byteLength - 22;
  while (end >= 0 && tail.getUint32(end, true) !== END) end--;
  if (end < 0) throw damaged();
  const size = tail.getUint32(end + 12, true);
  const start = tail.getUint32(end + 16, true);
  if (start + size > file.size) throw damaged();
  const directory = new DataView(await file.slice(start, start + size).arrayBuffer());
  const entries = new Map<string, { method: number; size: number; at: number }>();
  for (let at = 0; at + 46 <= size && directory.getUint32(at, true) === CENTRAL; ) {
    const [name, extra, comment] = [28, 30, 32].map((k) => directory.getUint16(at + k, true));
    if (at + 46 + name > size) throw damaged();
    entries.set(new TextDecoder().decode(new Uint8Array(directory.buffer, at + 46, name)), {
      method: directory.getUint16(at + 10, true),
      size: directory.getUint32(at + 20, true),
      at: directory.getUint32(at + 42, true),
    });
    at += 46 + name + extra + comment;
  }
  return async (name) => {
    const entry = entries.get(name);
    if (!entry) throw new SplatFormatError("damaged", `The .sog archive has no ${name}`);
    const local = new DataView(await file.slice(entry.at, entry.at + 30).arrayBuffer());
    if (local.byteLength < 30 || local.getUint32(0, true) !== LOCAL) throw damaged();
    const from = entry.at + 30 + local.getUint16(26, true) + local.getUint16(28, true);
    const data = file.slice(from, from + entry.size);
    if (data.size !== entry.size) throw damaged();
    if (entry.method === 0) return new Uint8Array(await data.arrayBuffer());
    if (entry.method !== 8) throw new SplatFormatError("unsupported", "The .sog archive uses an unknown compression");
    try {
      const stream = data.stream().pipeThrough(new DecompressionStream("deflate-raw"));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    } catch {
      throw damaged();
    }
  };
}

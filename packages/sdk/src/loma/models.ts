// SPDX-License-Identifier: Apache-2.0
import { HANDHELD } from "../resources/device";

export interface ModelFile {
  file: string;
  bytes: number;
  sha256: string;
}
/** Part, offset and length in bytes of every tensor of a network. */
export type WeightIndex = Record<string, [number, number, number]>;
/** The weights of a network: as files in the manifest, as bytes once they are loaded. */
export interface Stored<Part> {
  index: WeightIndex;
  parts: Part[];
}
/** `manifest.json`, as tools/loma-bench/convert.py writes it beside the model files. */
export interface Models<Part = Uint8Array<ArrayBuffer>> {
  /** The detector and the descriptor. `grid`: patches of its vision transformer along each side. */
  network: Stored<Part> & { grid: number };
  matcher: Stored<Part>;
}

/** Times a file is asked for again without getting any further. */
const RETRIES = 3;
const WAIT_MS = 1000;

const CACHE_NAME = "po3dgs-loma-models";

/** Null where the browser has no Cache API (insecure pages) or blocks it (some private windows). */
async function openCache(): Promise<Cache | null> {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function isIntact(data: Uint8Array<ArrayBuffer>, entry: ModelFile): Promise<boolean> {
  if (data.length !== entry.bytes) return false;
  if (!globalThis.crypto?.subtle) return true; // insecure page: the length has to do
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("") === entry.sha256;
}

async function request(url: URL, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init);
  if (!response.ok) throw new Refused(`Could not download ${url.href}: HTTP ${response.status}.`);
  return response;
}

/** The server has answered, and will not change its mind. */
class Refused extends Error {}

/**
 * Reads the file into one buffer of its full size. When the connection breaks, it goes on from
 * where it was; a server that cannot do that starts again.
 */
export async function download(url: URL, size: number, onBytes: (count: number) => void, signal?: AbortSignal, waitMs = WAIT_MS) {
  const data = new Uint8Array(size);
  let at = 0;
  for (let failures = 0; ; ) {
    const before = at;
    try {
      const response = await request(url, { signal, headers: at > 0 ? { Range: `bytes=${at}-` } : undefined });
      if (response.status !== 206) at = 0;
      if (!response.body) throw new Refused(`Could not download ${url.href}: empty response.`);
      for (const reader = response.body.getReader(); ; ) {
        const { done, value } = await reader.read();
        if (done) break;
        if (at + value.length > size) throw new Refused(`${url.href} is larger than its manifest says.`);
        data.set(value, at);
        at += value.length;
        onBytes(at);
      }
      if (at === size) return data;
      throw new Error(`${url.href} ended after ${at} of ${size} bytes.`);
    } catch (error) {
      failures = at > before ? 1 : failures + 1;
      if (signal?.aborted || error instanceof Refused || failures > RETRIES) throw error;
      await new Promise((resume) => setTimeout(resume, waitMs * failures));
    }
  }
}

/**
 * The manifest of the folder `base` and the files it names, from the browser's cache where they
 * are there already. File names carry their hash, so a new model version is a new cache entry; old
 * ones are dropped. Every file is cached as soon as it is complete, so a visit that was cut off is
 * not lost. What `use` makes of a file takes its place, and the memory of its bytes is given back at
 * once; on a phone the next file only follows then.
 */
export async function loadFiles<Manifest, Used = Uint8Array<ArrayBuffer>>(
  base: URL,
  filesOf: (manifest: Manifest) => ModelFile[],
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
  signal?: AbortSignal,
  use?: (data: Uint8Array<ArrayBuffer>) => Promise<Used>
): Promise<{ manifest: Manifest; data: Used[] }> {
  const manifest = (await (await request(new URL("manifest.json", base), { signal, cache: "no-cache" })).json()) as Manifest;
  const files = filesOf(manifest);
  const total = files.reduce((sum, file) => sum + file.bytes, 0);
  const cache = await openCache();
  const loaded = new Map<string, number>();
  const progress = (file: string, count: number) => {
    loaded.set(file, count);
    onProgress?.([...loaded.values()].reduce((a, b) => a + b, 0), total);
  };

  const load = async (entry: ModelFile): Promise<Uint8Array<ArrayBuffer>> => {
    const url = new URL(entry.file, base);
    const hit = await cache?.match(url);
    if (hit) {
      const data = new Uint8Array(await hit.arrayBuffer());
      if (await isIntact(data, entry)) {
        progress(entry.file, entry.bytes);
        return data;
      }
      await cache?.delete(url);
    }
    const data = await download(url, entry.bytes, (count) => progress(entry.file, count), signal);
    if (!(await isIntact(data, entry))) throw new Error(`${url.href} does not match its checksum.`);
    // A full disk only costs the next visit a download.
    await cache?.put(url, new Response(data)).catch(() => undefined);
    return data;
  };
  const take = async (entry: ModelFile): Promise<Used> => {
    const data = await load(entry);
    if (!use) return data as Used;
    try {
      return await use(data);
    } finally {
      // Without this the bytes stay until the browser looks for what is no longer used.
      (data.buffer as ArrayBuffer & { transfer?(length: number): ArrayBuffer }).transfer?.(0);
    }
  };
  const data: Used[] = [];
  if (HANDHELD) for (const file of files) data.push(await take(file));
  else data.push(...(await Promise.all(files.map(take))));

  const wanted = new Set(files.map(({ file }) => new URL(file, base).href));
  const folder = new URL(".", base).href;
  for (const old of (await cache?.keys()) ?? []) {
    if (old.url.startsWith(folder) && !wanted.has(old.url)) await cache?.delete(old);
  }
  return { manifest, data };
}

/** The LoMa networks from the folder `base`, with what `use` makes of every file. */
export async function loadModels<Used = Uint8Array<ArrayBuffer>>(
  base: URL,
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
  signal?: AbortSignal,
  use?: (data: Uint8Array<ArrayBuffer>) => Promise<Used>
): Promise<Models<Used>> {
  const { manifest, data } = await loadFiles<Models<ModelFile>, Used>(base, ({ matcher, network }) => [...matcher.parts, ...network.parts], onProgress, signal, use);
  const { matcher, network } = manifest;
  const split = matcher.parts.length;
  return { matcher: { ...matcher, parts: data.slice(0, split) }, network: { ...network, parts: data.slice(split) } };
}

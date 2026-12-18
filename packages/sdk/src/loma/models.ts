// SPDX-License-Identifier: Apache-2.0

/** `manifest.json`, as tools/loma-bench/convert.py writes it beside the model files. */
export type ModelName = "detector" | "descriptor" | "matcher";
export type ModelManifest = Record<ModelName, { file: string; bytes: number; sha256: string }>;

const CACHE_NAME = "po3dgs-loma-models";

/** Null where the browser has no Cache API (insecure pages) or blocks it (some private windows). */
async function openCache(): Promise<Cache | null> {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function isIntact(data: Uint8Array<ArrayBuffer>, entry: { bytes: number; sha256: string }): Promise<boolean> {
  if (data.length !== entry.bytes) return false;
  if (!globalThis.crypto?.subtle) return true; // insecure page: the length has to do
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("") === entry.sha256;
}

async function request(url: URL, signal?: AbortSignal, cache?: RequestCache): Promise<Response> {
  const response = await fetch(url, { signal, cache });
  if (!response.ok) throw new Error(`Could not download ${url.href}: HTTP ${response.status}.`);
  return response;
}

async function download(url: URL, size: number, onBytes: (count: number) => void, signal?: AbortSignal) {
  const response = await request(url, signal);
  if (!response.body) throw new Error(`Could not download ${url.href}: empty response.`);
  const data = new Uint8Array(size);
  let at = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error(`${url.href} is larger than its manifest says.`);
    data.set(value, at);
    at += value.length;
    onBytes(at);
  }
  return data.subarray(0, at);
}

/**
 * The three models from the folder `base`, from the browser's cache where they are there already.
 * File names carry their hash, so a new model version is a new cache entry; old ones are dropped.
 */
export async function loadModels(
  base: URL,
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
  signal?: AbortSignal
): Promise<Record<ModelName, Uint8Array<ArrayBuffer>>> {
  const manifest = (await (await request(new URL("manifest.json", base), signal, "no-cache")).json()) as ModelManifest;
  const names = Object.keys(manifest) as ModelName[];
  const total = names.reduce((sum, name) => sum + manifest[name].bytes, 0);
  const cache = await openCache();
  const loaded = new Map<ModelName, number>();
  const progress = (name: ModelName, count: number) => {
    loaded.set(name, count);
    onProgress?.([...loaded.values()].reduce((a, b) => a + b, 0), total);
  };

  const models = await Promise.all(
    names.map(async (name) => {
      const entry = manifest[name];
      const url = new URL(entry.file, base);
      const hit = await cache?.match(url);
      if (hit) {
        const data = new Uint8Array(await hit.arrayBuffer());
        if (await isIntact(data, entry)) {
          progress(name, entry.bytes);
          return [name, data] as const;
        }
        await cache?.delete(url);
      }
      const data = await download(url, entry.bytes, (count) => progress(name, count), signal);
      if (!(await isIntact(data, entry))) throw new Error(`${url.href} does not match its checksum.`);
      // A full disk only costs the next visit a download.
      await cache?.put(url, new Response(data)).catch(() => undefined);
      return [name, data] as const;
    })
  );

  const wanted = new Set(names.map((name) => new URL(manifest[name].file, base).href));
  const folder = new URL(".", base).href;
  for (const old of (await cache?.keys()) ?? []) {
    if (old.url.startsWith(folder) && !wanted.has(old.url)) await cache?.delete(old);
  }
  return Object.fromEntries(models) as Record<ModelName, Uint8Array<ArrayBuffer>>;
}

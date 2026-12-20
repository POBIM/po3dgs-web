// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { afterEach, test } from "node:test";
import { download, loadFiles, loadModels, type ModelFile } from "./models";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

const file = Uint8Array.from({ length: 1000 }, (_, i) => (i * 7) % 251);
const url = new URL("https://example.test/models/file.bin");

/** Sends `data` in pieces of 100 bytes and breaks the connection after `until` of them. */
function body(data: Uint8Array, until = Infinity): ReadableStream<Uint8Array> {
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= until) return controller.error(new TypeError("network error"));
      if (at >= data.length) return controller.close();
      controller.enqueue(data.slice(at, (at += 100)));
    },
  });
}

/** Answers the requests in turn and returns the Range header of each. */
function serve(...answers: ((from: number) => Response)[]): (string | null)[] {
  const ranges: (string | null)[] = [];
  globalThis.fetch = async (_url, init) => {
    const range = new Headers(init?.headers).get("Range");
    ranges.push(range);
    return answers[Math.min(ranges.length, answers.length) - 1](Number(range?.match(/\d+/)?.[0] ?? 0));
  };
  return ranges;
}

test("a broken download goes on from where it was", async () => {
  const seen: number[] = [];
  const ranges = serve(() => new Response(body(file, 300)), (from) => new Response(body(file.slice(from)), { status: 206 }));
  assert.deepEqual(await download(url, 1000, (count) => seen.push(count), undefined, 0), file);
  assert.deepEqual(ranges, [null, "bytes=300-"]);
  assert.deepEqual(seen, [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]);
});

test("a server without ranges sends the file again", async () => {
  serve(() => new Response(body(file, 300)), () => new Response(body(file)));
  assert.deepEqual(await download(url, 1000, () => undefined, undefined, 0), file);
});

test("a download ends when it gets no further, is refused or is too large", async () => {
  const dead = serve(() => new Response(body(file, 0)));
  await assert.rejects(download(url, 1000, () => undefined, undefined, 0), /network error/);
  assert.equal(dead.length, 4);
  const missing = serve(() => new Response("", { status: 404 }));
  await assert.rejects(download(url, 1000, () => undefined, undefined, 0), /HTTP 404/);
  assert.equal(missing.length, 1);
  const large = serve(() => new Response(body(file)));
  await assert.rejects(download(url, 900, () => undefined, undefined, 0), /larger than its manifest/);
  assert.equal(large.length, 1);
});

test("the weights come in parts, with one progress for all", async () => {
  const entry = (name: string, data: Uint8Array) => ({ file: name, bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") });
  const files: Record<string, Uint8Array> = { "a.bin": file.slice(0, 500), "b.bin": file.slice(300, 900), "c.bin": file.slice(0, 100) };
  const network = { grid: 32, index: { "vit.class": [1, 256, 64] } };
  const matcher = { index: { final: [0, 0, 64] } };
  const parts = (...names: string[]) => names.map((name) => entry(name, files[name]));
  const manifest = { network: { ...network, parts: parts("a.bin", "b.bin") }, matcher: { ...matcher, parts: parts("c.bin") } };
  globalThis.fetch = async (at) => {
    const name = String(at).split("/").pop()!;
    return new Response(name === "manifest.json" ? JSON.stringify(manifest) : body(files[name]));
  };
  const progress: [number, number][] = [];
  const models = await loadModels(new URL("https://example.test/models/"), (loaded, total) => progress.push([loaded, total]));
  assert.deepEqual(models, { network: { ...network, parts: [files["a.bin"], files["b.bin"]] }, matcher: { ...matcher, parts: [files["c.bin"]] } });
  assert.deepEqual(progress.at(-1), [1200, 1200]);
  assert.ok(progress.every(([loaded], k) => k === 0 || loaded >= progress[k - 1][0]));

  files["b.bin"] = files["b.bin"].slice().reverse();
  await assert.rejects(loadModels(new URL("https://example.test/models/")), /does not match its checksum/);
});

test("the mask model is one file", async () => {
  const entry = { file: "eomt.onnx", bytes: file.length, sha256: createHash("sha256").update(file).digest("hex") };
  globalThis.fetch = async (at) => new Response(String(at).endsWith("manifest.json") ? JSON.stringify({ network: entry }) : body(file));
  const { data } = await loadFiles<{ network: ModelFile }>(new URL("https://example.test/masks/"), ({ network }) => [network]);
  assert.deepEqual(data, [file]);
});

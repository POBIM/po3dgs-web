// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { afterEach, test } from "node:test";
import { download, loadModels } from "./models";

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

test("a network comes with its weight files and one progress for all", async () => {
  const entry = (name: string, data: Uint8Array) => ({ file: name, bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") });
  const files: Record<string, Uint8Array> = { "a.onnx": file.slice(0, 200), "b.onnx": file.slice(0, 300), "b.bin": file.slice(300, 900), "c.onnx": file.slice(0, 100) };
  const manifest = {
    detector: entry("a.onnx", files["a.onnx"]),
    descriptor: { ...entry("b.onnx", files["b.onnx"]), weights: [entry("b.bin", files["b.bin"])] },
    matcher: entry("c.onnx", files["c.onnx"]),
  };
  globalThis.fetch = async (at) => {
    const name = String(at).split("/").pop()!;
    return new Response(name === "manifest.json" ? JSON.stringify(manifest) : body(files[name]));
  };
  const progress: [number, number][] = [];
  const models = await loadModels(new URL("https://example.test/models/"), (loaded, total) => progress.push([loaded, total]));
  assert.deepEqual(models.descriptor, { graph: files["b.onnx"], weights: [{ path: "b.bin", data: files["b.bin"] }] });
  assert.deepEqual(models.matcher.weights, []);
  assert.deepEqual(progress.at(-1), [1200, 1200]);
  assert.ok(progress.every(([loaded], k) => k === 0 || loaded >= progress[k - 1][0]));

  files["b.bin"] = files["b.bin"].slice().reverse();
  await assert.rejects(loadModels(new URL("https://example.test/models/")), /does not match its checksum/);
});

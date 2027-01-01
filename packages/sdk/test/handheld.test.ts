// SPDX-License-Identifier: MIT
// What changes on phones and tablets, where the browser ends a page that takes much memory.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import "./resolve-ts.ts";

const IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1";
const MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15";
Object.defineProperty(globalThis, "navigator", { value: { userAgent: IPHONE, maxTouchPoints: 5, hardwareConcurrency: 6 }, configurable: true });

const { HANDHELD, isHandheld } = await import("../src/resources/device.ts");
const { pageOf, PAGE_ID, workerName } = await import("../src/resources/names.ts");
const { isWebKit, sweep } = await import("../src/resources/sweep.ts");
const { photoWorkers } = await import("../src/resources/pool.ts");
const { loadFiles } = await import("../src/loma/models.ts");
const { uploadPart } = await import("../src/loma/upload.ts");
const { DEVICE_PROFILES, recommendDeviceProfile } = await import("../src/profile.ts");

test("phones and tablets are told from computers", () => {
  assert.equal(HANDHELD, true);
  assert.equal(isHandheld({ userAgent: IPHONE }), true);
  assert.equal(isHandheld({ userAgent: "Mozilla/5.0 (Linux; Android 16; Pixel 10) Chrome/150.0.0.0 Mobile Safari/537.36" }), true);
  // An iPad says it is a Mac; a Mac has no touch screen.
  assert.equal(isHandheld({ userAgent: MAC, maxTouchPoints: 5 }), true);
  assert.equal(isHandheld({ userAgent: MAC, maxTouchPoints: 0 }), false);
  assert.equal(isHandheld({ userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/150.0.0.0 Safari/537.36", maxTouchPoints: 10, userAgentData: { mobile: false } }), false);
});

test("Safari is told from the browsers that only name it", () => {
  assert.equal(isWebKit(IPHONE), true);
  assert.equal(isWebKit(MAC), true);
  // Chrome on an iPhone is Safari inside.
  assert.equal(isWebKit(IPHONE.replace("Version/26.0", "CriOS/150.0.0.0")), true);
  assert.equal(isWebKit("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"), false);
  assert.equal(isWebKit("Mozilla/5.0 (Macintosh; rv:150.0) Gecko/20100101 Firefox/150.0"), false);
});

test("Safari is asked for as much memory as was wasted, and a refusal harms nothing", () => {
  const { ArrayBuffer } = globalThis;
  const asked: number[] = [];
  let full = false;
  globalThis.ArrayBuffer = class {
    constructor(bytes: number) {
      if (full) throw new RangeError("Out of memory");
      asked.push(bytes);
    }
  } as never;
  try {
    sweep();
    sweep(3);
    full = true;
    sweep();
  } finally {
    globalThis.ArrayBuffer = ArrayBuffer;
  }
  assert.deepEqual(asked, [1, 1, 1, 1].map(() => 32 * 2 ** 20));
});

test("a worker learns from its name what it runs on, and keeps its page", () => {
  assert.match(workerName("mapper"), /^po3dgs-mapper@\w+-handheld$/);
  assert.equal(pageOf(workerName("mapper")), PAGE_ID);
  assert.equal(pageOf("po3dgs-mapper@abc123"), "abc123");
  assert.equal(photoWorkers(100), 2);
});

test("a phone gets the profile made for it, whatever its graphics chip reports", () => {
  const adapter = { max_storage_buffer_binding_size: 4 * 1024 ** 3, device_type: "IntegratedGpu" } as never;
  assert.equal(recommendDeviceProfile(adapter).id, "mobile");
  assert.equal(recommendDeviceProfile(adapter, false).id, "balanced");
  const { mobile, lite } = DEVICE_PROFILES;
  assert.ok(mobile.pictureBytes < lite.pictureBytes && mobile.trainConfig.max_splats < lite.trainConfig.max_splats && mobile.denseFeatures < lite.denseFeatures);
});

test("model files are loaded one after the other, and none stays in memory", async () => {
  const contents = [40, 30, 20].map((n) => new Uint8Array(n).fill(n));
  const files = contents.map((data, i) => ({ file: `${i}.bin`, bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") }));
  const events: string[] = [];
  const held: Uint8Array[] = [];
  globalThis.fetch = (async (url: URL) => {
    const name = url.href.split("/").at(-1)!;
    if (name === "manifest.json") return Response.json({ files });
    events.push(`load ${name}`);
    return new Response(contents[Number(name[0])]);
  }) as never;
  const { data } = await loadFiles<{ files: typeof files }, number>(new URL("https://example.test/m/"), (m) => m.files, undefined, undefined, async (bytes) => {
    assert.ok(held.every((old) => old.length === 0), "the files before are gone");
    held.push(bytes);
    events.push(`use ${bytes[0]}`);
    return bytes[0];
  });
  assert.deepEqual(data, [40, 30, 20]);
  assert.deepEqual(events, ["load 0.bin", "use 40", "load 1.bin", "use 30", "load 2.bin", "use 20"]);
  assert.ok(held.every((old) => old.length === 0));
});

test("weights go to the GPU in pieces, each after the one before has arrived", async () => {
  const size = (40 << 20) + 8;
  const data = new Uint8Array(size);
  let waiting = 0;
  const written: [at: number, length: number][] = [];
  const device = {
    createBuffer: ({ size }: { size: number }) => ({ size }),
    queue: {
      writeBuffer: (_: unknown, at: number, source: Uint8Array, from: number, length: number) => {
        assert.deepEqual([source, from, waiting], [data, at, 0]);
        waiting += length;
        written.push([at, length]);
      },
      onSubmittedWorkDone: async () => void (waiting = 0),
    },
  };
  assert.equal((await uploadPart(device as never, data)).size, size);
  const piece = 16 << 20;
  assert.deepEqual(written, [[0, piece], [piece, piece], [2 * piece, size - 2 * piece]]);
});

// SPDX-License-Identifier: Apache-2.0
// Cases adapted from the PO3DGS desktop app (PO3DGS/src/engine/masks/tests.rs).
import "./resolve-ts.ts";
import assert from "node:assert/strict";
import { test } from "node:test";

const { featuresOutsideMask, maskToPixels, pixelsToMask, resizeMask } = await import("../src/masks/apply.ts");
const { buildMask, chooseObjects, sampleMap, takeOut } = await import("../src/masks/clean.ts");
const { eomt } = await import("../src/masks/models.ts");
const { dilateDisc, fillHoles, guidedFilter, keepLargeAreas, shrinkToPlanes, toBytes } = await import("../src/masks/pixels.ts");
const { MASK_IGNORE, MASK_KEEP, MASK_SKY } = await import("../src/masks/types.ts");
const { makeMasks } = await import("../src/masks/index.ts");

type Area = [number, number, number, number];

/** A photo painted by a function that gives one grey value per pixel. */
function grey(width: number, height: number, value: (x: number, y: number) => number) {
  const data = new Uint8ClampedArray(width * height * 4).fill(255);
  for (let i = 0; i < width * height; i++) data.fill(value(i % width, Math.floor(i / width)), i * 4, i * 4 + 3);
  return { width, height, data };
}
function map(area: Area, width: number, height: number, value: (x: number, y: number) => number) {
  return { area, width, height, data: Float32Array.from({ length: width * height }, (_, i) => value(i % width, Math.floor(i / width))) };
}
const all: Area = [0, 0, 1, 1];
const thing = (kind: "person" | "vehicle" | "animal" | "carried", area: Area) => ({ kind, score: 0.9, shape: map(area, 8, 8, () => 1) });
const count = (data: ArrayLike<number>, value: number) => Array.from(data).filter((v) => v === value).length;

test("shrinking averages all pixels it covers", () => {
  const photo = grey(8, 4, (x) => (x % 2 === 0 ? 0 : 200));
  const rows = (width: number, side: number) => [...toBytes(shrinkToPlanes(photo, width, 1), side)];
  assert.deepEqual(rows(2, 2), [...Array(6).fill(100), ...Array(6).fill(0)]); // black below
  assert.deepEqual(rows(8, 8).slice(0, 24), [0, 200, 0, 200, 0, 200, 0, 200].flatMap((v) => [v, v, v]));
});

test("the guided filter moves a coarse edge onto the edge in the photo", () => {
  // The photo changes at 83, the coarse map (8 pixel cells) at 80.
  const photo = grey(160, 120, (x) => (x < 83 ? 40 : 210));
  const coarse = map(all, 20, 15, (x) => (x < 10 ? 1 : 0));
  const out = guidedFilter(photo, { x0: 0, y0: 0, x1: 160, y1: 120 }, (w, h) => sampleMap(coarse, all, w, h), { radius: 10, eps: 2e-4, workSize: 640 });
  const edge = Array.from({ length: 160 }, (_, x) => out[60 * 160 + x] > 0.5).lastIndexOf(true) + 1;
  assert.ok(Math.abs(edge - 83) <= 1, `edge at ${edge}`);
});

test("small holes are filled, large ones and bays at the edge stay open", () => {
  const mask = new Uint8Array(40 * 40).fill(255);
  const clear = (x0: number, y0: number, n: number) => {
    for (let y = y0; y < y0 + n; y++) mask.fill(0, y * 40 + x0, y * 40 + x0 + n);
  };
  clear(5, 5, 3);
  clear(15, 15, 10);
  clear(0, 30, 3);
  fillHoles(mask, 40, 40, 20);
  assert.equal(mask[6 * 40 + 6], 255);
  assert.equal(mask[20 * 40 + 20], 0);
  assert.equal(mask[31 * 40 + 1], 0);
});

test("small areas go, also when they touch a large one nowhere", () => {
  const mask = new Uint8Array(20 * 20);
  mask.fill(255, 0, 100);
  mask[15 * 20 + 15] = 255;
  mask[16 * 20 + 16] = 255; // connected across the corner
  keepLargeAreas(mask, 20, 20, 2);
  assert.equal(count(mask, 255), 102);
  keepLargeAreas(mask, 20, 20, 3);
  assert.equal(count(mask, 255), 100);
});

test("growing a mask draws a disc", () => {
  const mask = new Uint8Array(11 * 11);
  mask[5 * 11 + 5] = 255;
  dilateDisc(mask, 11, 11, 3);
  for (let y = 0; y < 11; y++) {
    for (let x = 0; x < 11; x++) assert.equal(mask[y * 11 + x] > 0, (x - 5) ** 2 + (y - 5) ** 2 <= 9, `${x},${y}`);
  }
});

/** Numbers in 0..1, the same in every run. */
function randoms(seed: number): () => number {
  return () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 2 ** 24;
}

test("areas, holes and growth agree with looking at every pixel", () => {
  const random = randoms(7);
  for (let round = 0; round < 60; round++) {
    const [w, h] = [1 + Math.floor(random() * 40), 1 + Math.floor(random() * 30)];
    const share = random();
    const start = Uint8Array.from({ length: w * h }, () => (random() < share ? 255 : 0));
    /** The pixels of `value` that hang together, area by area. */
    const areas = (value: number, corners: boolean) => {
      const seen = new Set<number>();
      return Array.from(start.keys()).filter((i) => start[i] === value).flatMap((first) => {
        if (seen.has(first)) return [];
        const area = [first];
        seen.add(first);
        for (const i of area) {
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1], ...(corners ? [[1, 1], [1, -1], [-1, 1], [-1, -1]] : [])]) {
            const [x, y] = [(i % w) + dx, Math.floor(i / w) + dy];
            if (x < 0 || y < 0 || x >= w || y >= h || start[y * w + x] !== value || seen.has(y * w + x)) continue;
            seen.add(y * w + x);
            area.push(y * w + x);
          }
        }
        return [area];
      });
    };
    const limit = 1 + Math.floor(random() * 12);
    const kept = start.slice();
    keepLargeAreas(kept, w, h, limit);
    const large = new Set(areas(255, true).filter((area) => area.length >= limit).flat());
    assert.deepEqual(kept, start.map((_, i) => (large.has(i) ? 255 : 0)));

    const filled = start.slice();
    fillHoles(filled, w, h, limit);
    const atEdge = (i: number) => i % w === 0 || i % w === w - 1 || i < w || i >= w * (h - 1);
    const holes = new Set(areas(0, false).filter((area) => area.length <= limit && !area.some(atEdge)).flat());
    assert.deepEqual(filled, start.map((v, i) => (holes.has(i) ? 255 : v)));

    const radius = 1 + Math.floor(random() * 4);
    const grown = start.slice();
    dilateDisc(grown, w, h, radius);
    const near = (i: number) => start.some((v, k) => v > 0 && ((k % w) - (i % w)) ** 2 + (Math.floor(k / w) - Math.floor(i / w)) ** 2 <= radius ** 2);
    assert.deepEqual(grown, start.map((_, i) => (near(i) ? 255 : 0)));
  }
});

test("a photo that was made smaller before gives the same sky", () => {
  const random = randoms(3);
  const photo = grey(900, 600, (x, y) => (y < 200 + 40 * Math.sin(x / 50) ? 180 : 60) + random() * 30);
  const sky = map(all, 160, 107, (_, y) => (y < 38 ? 0.95 : 0.05));
  const found = { objects: [], sky };
  const alone = buildMask(photo, found);
  assert.ok(alone.sky > 0.2 && alone.sky < 0.5, `${alone.sky}`);
  assert.deepEqual(buildMask(photo, found, shrinkToPlanes(photo, 640, 427)), alone);
});

/** Stands in for the workers of `makeMasks`: photo `n` is `n` bytes long, and so is its mask. */
class FakeWorker {
  static answer: (request: { size: number; finish: boolean }) => unknown;
  static busy = 0;
  static most = 0;
  static alive = new Set<FakeWorker>();
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: { message: string }) => void) | null = null;
  readonly network: boolean;
  constructor(url: URL) {
    this.network = url.pathname.endsWith("mask.worker.ts");
    FakeWorker.alive.add(this);
  }
  terminate() {
    FakeWorker.alive.delete(this);
  }
  async postMessage(data: any) {
    const reply = (data: unknown) => this.onmessage?.({ data });
    if (data.start) return setTimeout(() => reply({ type: "ready" }));
    if (data.look) return setTimeout(() => reply({ type: "found", id: data.look.id, found: data.look.input.planes.length, networkMs: 1 }), 2);
    FakeWorker.most = Math.max(FakeWorker.most, ++FakeWorker.busy);
    // Small photos take longest, so that they end in another order than they began.
    const size = data.file?.size ?? data.found;
    await new Promise((resolve) => setTimeout(resolve, 12 - size));
    FakeWorker.busy--;
    const answer = FakeWorker.answer({ size, finish: "open" in data });
    if (answer === "crash") return this.onerror?.({ message: "" });
    if (answer) return reply(answer);
    const planes = [new Uint8Array(1), new Uint8Array(1), new Uint8Array(1)];
    reply("open" in data ? { masked: { width: size } } : { open: { photo: { data: planes[0] }, small: { colors: planes } }, input: { planes: new Uint16Array(size) } });
  }
}

test("several workers share the photos, and the masks come in the order of the photos", async (t) => {
  const before = globalThis.Worker;
  t.after(() => (globalThis.Worker = before));
  globalThis.Worker = FakeWorker as unknown as typeof Worker;
  const photos = Array.from({ length: 10 }, (_, i) => new Blob(["x".repeat(i + 1)]));
  const options = { modelUrl: "https://models.test/", targets: { people: true } };

  FakeWorker.answer = () => null;
  const seen: number[] = [];
  const masks = await makeMasks(photos, { ...options, onPhoto: (index, { width }) => seen.push(index) && assert.equal(width, index + 1) });
  assert.deepEqual(masks.map((m) => m.width), photos.map((p) => p.size));
  assert.deepEqual(seen.toSorted((a, b) => a - b), [...photos.keys()]);
  if (navigator.hardwareConcurrency > 2) assert.ok(FakeWorker.most > 1);
  assert.equal(FakeWorker.alive.size, 0);

  FakeWorker.answer = ({ size, finish }) => (size === 4 && finish ? { error: new Error("photo 4") } : null);
  await assert.rejects(makeMasks(photos, options), /photo 4/);
  assert.equal(FakeWorker.alive.size, 0);

  const stop = new AbortController();
  FakeWorker.answer = ({ size }) => (size === 3 ? stop.abort(new Error("stopped")) : null);
  await assert.rejects(makeMasks(photos, { ...options, signal: stop.signal }), /stopped/);
  assert.equal(FakeWorker.alive.size, 0);

  // Without its worker the photo is done here, which Node cannot; it has to say so and not hang.
  FakeWorker.answer = ({ size }) => (size === 2 ? "crash" : null);
  await assert.rejects(makeMasks(photos, options), /createImageBitmap/);
});

test("what a person carries goes with them, a suitcase on its own stays", () => {
  const person = thing("person", [0.4, 0.4, 0.5, 0.8]);
  const bag = thing("carried", [0.505, 0.6, 0.55, 0.7]);
  const suitcase = thing("carried", [0.8, 0.6, 0.9, 0.7]);
  const car = thing("vehicle", [0.7, 0.5, 0.95, 0.8]);
  const found = [person, bag, suitcase, car];
  assert.deepEqual(chooseObjects(found, 1000, 1000, new Set(["person"])), [person, bag]);
  assert.deepEqual(chooseObjects(found, 1000, 1000, new Set(["vehicle"])), [car]);
});

test("objects become 0 and sky 64; sky behind an object stays 0", () => {
  const photo = grey(200, 200, (x, y) => (x >= 80 && x < 120 && y >= 60 && y < 160 ? 20 : y < 100 ? 230 : 120));
  const { mask, removed, sky } = buildMask(photo, {
    objects: [thing("person", [0.4, 0.3, 0.6, 0.8])],
    sky: map(all, 40, 40, (_, y) => (y < 20 ? 1 : 0)),
  });
  const at = (x: number, y: number) => mask.data[y * 200 + x];
  assert.equal(at(20, 20), MASK_SKY);
  assert.equal(at(100, 80), MASK_IGNORE);
  assert.equal(at(100, 140), MASK_IGNORE);
  assert.equal(at(20, 180), MASK_KEEP);
  assert.equal(count(mask.data, MASK_KEEP) + count(mask.data, MASK_SKY) + count(mask.data, MASK_IGNORE), 200 * 200);
  assert.ok(Math.abs(removed - 0.1) < 0.03 && Math.abs(sky - 0.45) < 0.03, `${removed} ${sky}`);
});

test("a mask that would leave next to nothing is refused", () => {
  const fresh = () => ({ width: 100, height: 10, data: new Uint8Array(1000).fill(MASK_KEEP) });
  const marked = new Uint8Array(1000).fill(255);
  marked.fill(0, 0, 9);
  const refused = fresh();
  assert.equal(takeOut(refused, marked, MASK_SKY), 0);
  assert.equal(count(refused.data, MASK_KEEP), 1000);
  marked.fill(0, 0, 10);
  const taken = fresh();
  assert.equal(takeOut(taken, marked, MASK_SKY), 990);
  assert.equal(count(taken.data, MASK_KEEP), 10);
  // Pixels already taken out do not count as left.
  const half = fresh();
  half.data.fill(MASK_IGNORE, 0, 10);
  assert.equal(takeOut(half, marked, MASK_SKY), 0);
});

test("features in the sky or on an object are dropped by the pixel under them", () => {
  const mask = { width: 4, height: 2, data: Uint8Array.of(255, 64, 0, 254, 255, 255, 255, 253) };
  const points = [0.9, 0.9, 1.0, 0.5, 2.5, 0.5, 3.99, 0.5, 3.5, 1.5, 4, 1, -0.1, 0];
  assert.deepEqual([...featuresOutsideMask(mask, 4, 2, points)], [0, 3]);
  // The same points in a photo of twice the size.
  assert.deepEqual([...featuresOutsideMask(mask, 8, 4, points.map((v) => v * 2))], [0, 3]);
});

test("resizing a mask makes no new values", () => {
  const mask = { width: 2, height: 2, data: Uint8Array.of(255, 64, 0, 255) };
  assert.deepEqual([...resizeMask(mask, 4, 2).data], [255, 255, 64, 64, 0, 0, 255, 255]);
  assert.deepEqual(resizeMask(resizeMask(mask, 6, 6), 2, 2), mask);
});

test("a straightened mask keeps only what all its sources keep, and the rim is ignored", () => {
  const mask = { width: 4, height: 1, data: Uint8Array.of(255, 64, 0, 253) };
  assert.deepEqual([...pixelsToMask(maskToPixels(mask), 4, 1).data], [255, 64, 0, 0]);
  // Blends of keep and sky, and of sky and object; then a pixel without a source.
  const blended = Uint8Array.of(128, 127, 0, 255, 0, 200, 0, 255, 255, 0, 0, 0);
  assert.deepEqual([...pixelsToMask(blended, 3, 1).data], [0, 0, 0]);
});

test("a map is read between its cells, and is empty outside", () => {
  const row = sampleMap(map([0.25, 0, 0.75, 1], 2, 1, (x) => x), all, 8, 1);
  assert.deepEqual([...row], [0, 0, 0, 0.25, 0.75, 1, 0, 0]);
});

test("EoMT: classes, boxes from the masks, and the unused part of the square", () => {
  const [side, cells] = [16, 256];
  const classes = { dims: [3, 133], data: new Float32Array(3 * 133) };
  const masks = { dims: [3, side, side], data: new Float32Array(3 * cells).fill(-10) };
  classes.data[0] = 0.9; // a person in the cells 2..4 x 4..8
  for (let y = 4; y < 8; y++) masks.data.fill(10, y * side + 2, y * side + 4);
  classes.data[133 + 24] = 0.2; // a backpack the network is not sure of
  classes.data[2 * 133 + 119] = 0.8; // sky in the upper rows, and in the empty part on the right
  for (let y = 0; y < 4; y++) masks.data.fill(10, 2 * cells + y * side, 2 * cells + (y + 1) * side);
  const { objects, sky } = eomt.read({ classes, masks }, [0.5, 1]);
  assert.deepEqual(objects.map((o) => o.kind), ["person"]);
  const [l, t, r, b] = objects[0].shape.area; // one cell of margin on each side
  assert.deepEqual([l, t, r, b], [1 / 8, 3 / 16, 5 / 8, 9 / 16]);
  assert.deepEqual([sky!.width, sky!.height], [8, 16]);
  assert.ok(Math.abs(sky!.data[0] - 0.8) < 1e-3 && sky!.data[10 * 8] < 1e-3);
});

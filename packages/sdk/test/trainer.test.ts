// SPDX-License-Identifier: MIT
/** The trainer behind its worker, with a stand-in for the WASM module. */
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";

// The sources are written for a bundler: no file extensions, and a WASM package that is built.
const WASM = `data:text/javascript,${encodeURIComponent("export const { default: init, initWebGpu, runSmokeTest, WebTrainer } = globalThis.fakeWasm; export default init;")}`;
registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith("/splat_wasm.js")) return { url: WASM, shortCircuit: true };
    // A copy of the SDK has its own links.
    const copy = context.parentURL?.match(/\?copy=\d+$/)?.[0];
    if (specifier === "./link" && copy) return next("./link.ts" + copy, context);
    try {
      return next(specifier, context);
    } catch (err) {
      if (!specifier.startsWith(".")) throw err;
      for (const end of [".ts", "/index.ts"]) {
        try {
          return next(specifier + end, context);
        } catch {
          // Try the other one.
        }
      }
      throw err;
    }
  },
});

let calls: string[] = [];
let loaded: { names: string[]; photos: Uint8Array[]; masks: string[]; args: unknown[] } | null = null;
let freed = 0;
let storageBuffers = 10;

/** Like the WASM trainer, it cannot take a call while another one runs. */
class WebTrainer {
  at = 0;
  end = 50;
  locked = false;
  static async createSynthetic(views: number, width: number, height: number, config?: string) {
    calls.push(`synthetic ${views} ${width}x${height} ${config}`);
    return new WebTrainer();
  }
  static async createFromColmap(...a: any[]) {
    loaded = { names: a[6], photos: a[7], masks: a[10], args: a };
    return new WebTrainer();
  }
  async alone<T>(what: string, result: () => T): Promise<T> {
    if (this.locked) throw new Error("recursive use of an object detected");
    this.locked = true;
    await new Promise((resolve) => setTimeout(resolve, 1));
    this.locked = false;
    calls.push(what);
    return result();
  }
  numViews = () => 2;
  viewWidth = (i: number) => 10 + i;
  viewHeight = (i: number) => 20 + i;
  plan = () => ({ options: {}, notes: ["a note"] });
  stepCount = () => this.at;
  totalSteps = () => this.end;
  numSplats = () => 100 + this.at;
  step = () =>
    this.alone("step", () => {
      if (this.at === 33) throw "the GPU ran out of memory";
      return { step: ++this.at, total: this.end, num_splats: 100 + this.at, loss: NaN };
    });
  viewGroundTruthRgba = (i: number) => Uint8Array.of(i, 1, 2, 3);
  renderViewRgba = (i: number) => this.alone(`render ${i}`, () => Uint8Array.of(i));
  renderOrbitRgba = () => this.alone("orbit", () => new Uint8Array(4));
  evaluate = () => this.alone("evaluate", () => ({}));
  exportPly = () => this.alone("ply", () => new Uint8Array(8));
  splatCloud = async () => new Uint8Array(64);
  free() {
    freed++;
  }
}
Object.assign(globalThis, {
  fakeWasm: { default: async () => undefined, initWebGpu: async () => ({ name: "gpu", max_storage_buffers_per_shader_stage: storageBuffers }), runSmokeTest: async () => undefined, WebTrainer },
});
const gpu = { requestAdapter: async () => ({}) };
Object.defineProperty(globalThis, "navigator", { value: { gpu }, configurable: true });

const { TrainerEngine } = await import("../src/trainer/engine.ts");

/** A worker thread as the page sees it: messages are copied, and some buffers move. */
class FakeWorker {
  static started: FakeWorker[] = [];
  static webGpu = true;
  static broken = false;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: { message: string }) => void) | null = null;
  ended = false;
  name: string;
  engine = new TrainerEngine((steps) => this.answer({ steps }));
  constructor(_url: URL, options: { name: string }) {
    this.name = options.name;
    FakeWorker.started.push(this);
    if (FakeWorker.broken) setTimeout(() => this.onerror?.({ message: "" }));
  }
  answer(message: unknown) {
    const data = structuredClone(message);
    setImmediate(() => this.ended || this.onmessage?.({ data }));
  }
  postMessage(message: unknown, transfer: ArrayBuffer[] = []) {
    if (FakeWorker.broken) return;
    const { id, call, args } = structuredClone(message, { transfer }) as { id: number; call: string; args: unknown[] };
    setImmediate(async () => {
      if (call === "load" && !FakeWorker.webGpu) return this.answer({ id, result: false });
      try {
        this.answer({ id, result: await (this.engine as any)[call](...args) });
      } catch (error) {
        this.answer({ id, error });
      }
    });
  }
  terminate() {
    this.ended = true;
  }
}
Object.assign(globalThis, { Worker: FakeWorker });

beforeEach(() => {
  calls = [];
  loaded = null;
  freed = 0;
  FakeWorker.started = [];
});

/** Modules of their own, because the SDK remembers whether workers can be used. */
let copies = 0;
const sdk = async () => (await import(`../src/trainer/index.ts?copy=${++copies}`)) as typeof import("../src/trainer/index.ts");

test("the trainer keeps its API when it runs in a worker", async () => {
  const { GaussianTrainer, initWebGpu } = await sdk();
  assert.equal((await initWebGpu()).name, "gpu");
  storageBuffers = 8;
  await assert.rejects(initWebGpu(), /allows 8 storage buffers/);
  const trainer = await GaussianTrainer.createSynthetic({ numViews: 2, config: { iterations: 50 } });
  assert.equal(FakeWorker.started.length, 1, "the trainer takes over the worker that looked at the GPU");
  assert.match(FakeWorker.started[0].name, /^po3dgs-trainer@\w+$/);
  assert.deepEqual(calls, ['synthetic 2 256x256 {"iterations":50}']);
  assert.deepEqual([trainer.numViews, trainer.stepCount, trainer.totalSteps, trainer.numSplats], [2, 0, 50, 100]);
  assert.deepEqual(trainer.viewSize(1), { width: 11, height: 21 });
  assert.throws(() => trainer.viewSize(2), /Invalid view index 2/);
  assert.deepEqual(trainer.plan().notes, ["a note"]);

  const stats = await trainer.step();
  assert.equal(stats.step, 1);
  assert.ok(Number.isNaN(stats.loss));
  assert.deepEqual([trainer.stepCount, trainer.numSplats], [1, 101]);
  assert.deepEqual([...(await trainer.viewGroundTruthRgba(1))], [1, 1, 2, 3]);
  assert.equal((await trainer.splatCloud())!.count, 2);
  assert.equal((await trainer.exportPly()).length, 8);
  trainer.dispose();
  assert.ok(FakeWorker.started.at(-1)!.ended);
  await assert.rejects(trainer.step(), /disposed/);
});

test("calls that overlap run one after the other", async () => {
  const { GaussianTrainer } = await sdk();
  const trainer = await GaussianTrainer.createSynthetic();
  calls = [];
  await Promise.all([trainer.step(), trainer.renderViewRgba(0), trainer.step(), trainer.exportPly()]);
  assert.deepEqual(calls, ["step", "render 0", "step", "ply"]);
  trainer.dispose();
});

test("training by itself reports every step once, in batches, and lets previews in", async () => {
  const { GaussianTrainer } = await sdk();
  const trainer = await GaussianTrainer.createSynthetic();
  const batches: number[][] = [];
  const run = trainer.train({ steps: 30, onSteps: (steps) => batches.push(steps.map((s) => s.step)) });
  while (!calls.includes("step")) await new Promise((resolve) => setTimeout(resolve, 1));
  await trainer.renderViewRgba(1);
  await run;
  assert.ok(calls.indexOf("render 1") < calls.lastIndexOf("step"), "the preview did not wait for the end");
  assert.deepEqual(batches.flat(), Array.from({ length: 30 }, (_, i) => i + 1));
  assert.ok(batches.length < 10, `${batches.length} batches`);
  assert.equal(trainer.stepCount, 30);
  trainer.dispose();
});

test("a pause ends after the step at hand, and training goes on from there", async () => {
  const { GaussianTrainer } = await sdk();
  const trainer = await GaussianTrainer.createSynthetic();
  const seen: number[] = [];
  const onSteps = (steps: Array<{ step: number }>) => seen.push(...steps.map((s) => s.step));
  const pause = new AbortController();
  const first = trainer.train({ signal: pause.signal, onSteps });
  setTimeout(() => pause.abort(), 12);
  // Asking again at once must not leave two loops running.
  const second = new Promise((resolve) => setTimeout(resolve, 12)).then(() => trainer.train({ steps: 3, onSteps }));
  await first;
  const at = trainer.stepCount;
  assert.ok(at > 0 && at < 30, `paused at ${at}`);
  await second;
  assert.equal(trainer.stepCount, at + 3);
  assert.deepEqual(seen, Array.from({ length: at + 3 }, (_, i) => i + 1));

  await assert.rejects(trainer.train({ onSteps }), (err) => err === "the GPU ran out of memory");
  assert.equal(seen.at(-1), 33, "the steps before the failure are reported");
  trainer.dispose();
});

test("photos reach the trainer while the caller keeps its own", async () => {
  const { GaussianTrainer } = await sdk();
  const all = new Uint8Array(1000).fill(7);
  const sfm = {
    camerasBin: Uint8Array.of(1),
    imagesBin: Uint8Array.of(2),
    points3dBin: Uint8Array.of(3),
    imageNames: ["a.jpg", "b.jpg"],
    // Two views of one buffer: only their own bytes may travel.
    imageBlobs: [all.subarray(0, 4), all.subarray(4, 9)],
    maskNames: ["b.jpg"],
    maskBlobs: [Uint8Array.of(255)],
  };
  const trainer = await GaussianTrainer.createFromSfm(sfm as never, { maxDim: 640 });
  assert.deepEqual(loaded!.names, ["a.jpg", "b.jpg"]);
  assert.deepEqual(loaded!.photos.map((p) => [p.length, p.buffer.byteLength]), [[4, 4], [5, 5]]);
  assert.deepEqual(loaded!.masks, ["b.jpg"]);
  assert.equal(loaded!.args[8], 640);
  // No storage here, so there is no file and all photos stay in memory.
  assert.deepEqual(loaded!.args.slice(12), [undefined, 2_000_000_000]);
  assert.equal(all.length, 1000, "the caller's photos are still there");
  trainer.dispose();

  const file = (name: string, path: string) => Object.assign(new File(["x"], name), { webkitRelativePath: path });
  const folder = ["cameras.bin", "images.txt", "points3D.bin"].map((n) => file(n, `scene/sparse/0/${n}`));
  folder.push(file("1.jpg", "scene/images/left/1.jpg"), file("1.png", "scene/masks/left/1.png"));
  (await GaussianTrainer.createFromColmapFiles(folder)).dispose();
  assert.deepEqual([loaded!.names, loaded!.masks], [["left/1.jpg"], ["left/1.png"]]);
  assert.deepEqual([loaded!.args[1], loaded!.args[3], loaded!.args[5]], [false, true, false]);
  await assert.rejects(GaussianTrainer.createFromColmapFiles(folder.slice(1)), /Missing COLMAP files/);
});

test("photos beyond the memory get a file of their own, and old files go", async () => {
  // Storage like a browser's: a file that is open cannot be deleted.
  const files = new Map<string, { open: boolean }>([["of a closed tab", { open: false }], ["of another tab", { open: true }]]);
  const folder = {
    keys: async function* () {
      yield* [...files.keys()];
    },
    removeEntry: async (name: string) => {
      if (files.get(name)?.open) throw new DOMException("in use", "NoModificationAllowedError");
      files.delete(name);
    },
    getFileHandle: async (name: string) => {
      const file = { open: false };
      files.set(name, file);
      return { createSyncAccessHandle: async () => ((file.open = true), { name }) };
    },
  };
  const storage = { getDirectory: async () => ({ getDirectoryHandle: async () => folder }), estimate: async () => ({ usage: 1e9, quota: 11e9 }) };
  const before = Object.getOwnPropertyDescriptor(navigator, "storage");
  Object.defineProperty(navigator, "storage", { value: storage, configurable: true });
  try {
    const { TrainerEngine } = await import("../src/trainer/engine.ts");
    const engine = new TrainerEngine(() => undefined);
    assert.equal(await engine.photoStorage(), 10e9);
    assert.equal(await engine.photoStorage(), 10e9);
    assert.equal(files.size, 2, "one new file, and the one that another tab uses");
    assert.ok(files.has("of another tab") && !files.has("of a closed tab"));
    const file = { data: new Uint8Array(1), isText: false };
    await engine.createFromColmap(file, file, file, 640, 5);
    assert.ok(files.has((loaded!.args[12] as { name: string }).name));
    assert.equal(loaded!.args[13], 5);
  } finally {
    if (before) Object.defineProperty(navigator, "storage", before);
    else delete (navigator as { storage?: unknown }).storage;
  }
});

test("cancelling while the photos load ends the worker", async () => {
  const { GaussianTrainer } = await sdk();
  const job = new AbortController();
  const cancelsHere = Object.assign(Uint8Array.of(1), {
    slice() {
      job.abort();
      return Uint8Array.of(1);
    },
  });
  const sfm = { imageNames: ["a", "b"], imageBlobs: [Uint8Array.of(1), cancelsHere] };
  await assert.rejects(GaussianTrainer.createFromSfm(sfm as never, { signal: job.signal }), { name: "AbortError" });
  assert.equal(FakeWorker.started.length, 1);
  assert.ok(FakeWorker.started.every((w) => w.ended));
});

for (const [why, flaw] of [["workers have no WebGPU", { webGpu: false }], ["the worker does not start", { broken: true }]] as const) {
  test(`it trains on the page when ${why}`, async () => {
    Object.assign(FakeWorker, flaw);
    try {
      const { GaussianTrainer } = await sdk();
      const trainer = await GaussianTrainer.createSynthetic();
      assert.ok(FakeWorker.started.every((w) => w.ended));
      const seen: number[] = [];
      await trainer.train({ steps: 5, onSteps: (steps) => seen.push(...steps.map((s) => s.step)) });
      assert.deepEqual(seen, [1, 2, 3, 4, 5]);
      assert.equal((await trainer.step()).step, 6);
      trainer.dispose();
      await new Promise((resolve) => setTimeout(resolve, 5));
      assert.equal(freed, 1);
      await (await GaussianTrainer.createSynthetic()).step();
      assert.equal(FakeWorker.started.length, 1, "it does not try a worker again");
    } finally {
      Object.assign(FakeWorker, { webGpu: true, broken: false });
    }
  });
}

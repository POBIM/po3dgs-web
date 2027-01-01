// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { Thread, covered, makeSample } from "../src/resources/sample.ts";
import type { ThreadUsage } from "../src/resources/usage.ts";

// ---- A browser with a GPU, as far as the measuring looks at it --------------------------------

let finishGpu: Array<() => void> = [];
class GPUQueue {
  submitted = 0;
  submit() {
    this.submitted++;
  }
  onSubmittedWorkDone() {
    return new Promise<void>((resolve) => finishGpu.push(resolve));
  }
}
class GPUBuffer {
  readonly size: number;
  constructor(size: number) {
    this.size = size;
  }
  destroy() {}
}
class GPUTexture {
  format = "rgba16float";
  width = 8;
  height = 4;
  depthOrArrayLayers = 1;
  mipLevelCount = 2;
  sampleCount = 1;
  dimension = "2d";
  destroy() {}
}
class GPUDevice {
  queue = new GPUQueue();
  lose!: () => void;
  lost = new Promise<void>((resolve) => (this.lose = resolve));
  createBuffer({ size }: { size: number }) {
    return new GPUBuffer(size);
  }
  createTexture() {
    return new GPUTexture();
  }
}
/** The clock thread; the test taps by hand. */
class FakeWorker {
  static clock: FakeWorker;
  onmessage: ((event: { data: number }) => void) | null = null;
  messages: unknown[] = [];
  constructor() {
    FakeWorker.clock = this;
  }
  postMessage(message: unknown) {
    this.messages.push(message);
  }
  tap(msAgo: number) {
    this.onmessage?.({ data: performance.timeOrigin + performance.now() - msAgo });
  }
}
class Bitmap {
  width = 10;
  height = 5;
  close() {
    this.width = this.height = 0;
  }
}
class VideoDecoder {
  state = "unconfigured";
  configure() {
    this.state = "configured";
  }
  close() {
    this.state = "closed";
  }
}
Object.assign(globalThis, {
  VideoDecoder,
  GPUQueue,
  GPUBuffer,
  GPUTexture,
  GPUDevice,
  Worker: FakeWorker,
  createImageBitmap: async () => new Bitmap(),
});
const { usage } = await import("../src/resources/usage.ts");

test("GPU memory counts until it is destroyed or its device is lost", async () => {
  const before = usage.read().gpu!.bytes;
  const { destroyed } = usage;
  const device = new GPUDevice();
  const a = device.createBuffer({ size: 1000 });
  device.createBuffer({ size: 500 });
  // 8 x 4 and 4 x 2 pixels of 8 bytes.
  const texture = device.createTexture();
  assert.equal(usage.read().gpu!.bytes - before, 1500 + 40 * 8);
  a.destroy();
  a.destroy();
  texture.destroy();
  assert.equal(usage.read().gpu!.bytes - before, 500);
  // Destroyed once each: what Safari may still hold.
  assert.equal(usage.destroyed - destroyed, 1000 + 40 * 8);
  device.lose();
  await device.lost;
  assert.equal(usage.read().gpu!.bytes, before);
});

test("the GPU is at work from a submit until everything submitted is done", async () => {
  const settle = () => new Promise((resolve) => setTimeout(resolve));
  const { queue } = new GPUDevice();
  queue.submit();
  assert.equal(finishGpu.length, 0, "nobody watches, so the GPU is not asked");
  usage.watch();
  queue.submit();
  queue.submit();
  queue.submit();
  assert.equal(queue.submitted, 4);
  assert.equal(finishGpu.length, 1, "one question at a time");
  finishGpu[0]();
  await settle();
  assert.equal(finishGpu.length, 2, "more was submitted, so it asks again");
  const open = usage.read().gpu!.spans;
  assert.equal(open.length, 1);
  finishGpu[1]();
  await settle();
  const [[from, to]] = usage.read().gpu!.spans;
  assert.equal(from, open[0][0]);
  assert.ok(to >= open[0][1]);
  assert.equal(finishGpu.length, 2);
});

test("a tap that has to wait found the thread at work", () => {
  usage.watch();
  const { all, busy } = usage.read().taps!;
  FakeWorker.clock.tap(0);
  FakeWorker.clock.tap(12);
  FakeWorker.clock.tap(0.1);
  assert.deepEqual(usage.read().taps, { all: all + 3, busy: busy + 1 });
  assert.equal(FakeWorker.clock.messages.at(-1), true);
});

test("photos count until they are closed, and WebAssembly memory by what it is for", async () => {
  const photo = await createImageBitmap(null as never);
  await createImageBitmap(null as never);
  assert.equal(usage.read().photos, 2 * 10 * 5 * 4);
  photo.close();
  assert.equal(usage.read().photos, 200);

  // (module (memory (export "m") 2))
  const module = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 0, 2, 7, 5, 1, 1, 109, 2, 0);
  const { instance } = await WebAssembly.instantiate(module);
  assert.deepEqual(usage.read().wasm, { trainer: 0, mapper: 2 * 65536 });
  (instance.exports.m as WebAssembly.Memory).grow(1);
  assert.equal(usage.read().wasm.mapper, 3 * 65536);
});

// ---- Putting threads together -----------------------------------------------------------------

const reading = (patch: Partial<ThreadUsage> = {}): ThreadUsage => ({
  taps: { all: 0, busy: 0 },
  gpu: { bytes: 0, spans: [] },
  wasm: { trainer: 0, mapper: 0 },
  script: null,
  photos: 0,
  video: false,
  ...patch,
});
const machine = { cores: 8, memory: 16 * 1024 ** 3, pressure: null };

test("while a video is decoded nobody knows how busy the GPU is", () => {
  assert.equal(usage.read().video, false);
  const [front, back] = [new VideoDecoder(), new VideoDecoder()];
  front.configure();
  back.configure();
  front.close();
  assert.equal(usage.read().video, true);
  back.close();
  assert.equal(usage.read().video, false);

  const page = new Thread(reading({}));
  const video = new Thread(reading({ video: true }));
  assert.equal(makeSample([page, video], [0, 1000], machine).gpu.busy, null);
  assert.equal(makeSample([page], [0, 1000], machine).gpu.busy, 0);
});

test("overlapping work of two threads keeps the GPU busy once", () => {
  assert.equal(covered([[0, 10], [5, 15], [40, 60]], 2, 50), 13 + 10);
  assert.equal(covered([[0, 100], [10, 20]], 0, 50), 50);
  assert.equal(covered([], 0, 50), 0);
});

test("a thread's share is what its clock saw since the last sample", () => {
  const thread = new Thread(reading({ taps: { all: 20, busy: 10 } }));
  thread.update();
  assert.equal(thread.share, 0.5);
  thread.usage = reading({ taps: { all: 40, busy: 28 } });
  thread.update();
  assert.equal(thread.share, 0.9);
  thread.silent = 1;
  thread.update();
  assert.equal(thread.share, 0.9, "one late answer says nothing");
  thread.silent = 2;
  thread.update();
  assert.equal(thread.share, 1, "it did not get to its messages for a whole second");
});

test("what a browser does not tell is null, not zero", () => {
  const thread = new Thread(reading({ taps: null, gpu: null }));
  thread.update();
  const sample = makeSample([thread], [0, 1000], { cores: null, memory: null, pressure: null });
  assert.deepEqual(sample, {
    cpu: { cores: null, total: null, pressure: null },
    gpu: { busy: null, bytes: null },
    ram: { bytes: 0, total: null, parts: [] },
  });
});

test("a sample adds up the threads", () => {
  const page = new Thread(reading({ taps: { all: 10, busy: 1 }, script: 5e6, photos: 2e6 }));
  const trainer = new Thread(
    reading({ taps: { all: 10, busy: 6 }, gpu: { bytes: 7e8, spans: [[500, 1700], [1800, 1900]] }, wasm: { trainer: 3e8, mapper: 0 } })
  );
  for (const thread of [page, trainer]) thread.update();
  const { cpu, gpu, ram } = makeSample([page, trainer], [1000, 2000], machine);
  assert.ok(Math.abs(cpu.cores! - 0.7) < 1e-9);
  assert.deepEqual(gpu, { busy: 0.8, bytes: 7e8 });
  assert.equal(ram.bytes, 3.07e8);
  assert.deepEqual(ram.parts.map((p) => p.part), ["trainer", "script", "photos"]);

  assert.equal(makeSample([page, trainer], null, machine).gpu.busy, null, "the first sample has no past");
  trainer.silent = 2;
  assert.equal(makeSample([page, trainer], [2000, 3000], machine).gpu.busy, null, "its GPU work is not known");
});

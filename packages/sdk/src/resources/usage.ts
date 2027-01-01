// SPDX-License-Identifier: MIT
/// <reference types="@webgpu/types" />
/**
 * What this thread uses. Browsers do not tell, so it is measured from the inside: a clock thread
 * taps this one to find out whether it is at work, and calls that take GPU time, GPU memory,
 * WebAssembly memory or memory for photos are noted as they pass. Import this before anything that
 * makes such calls.
 */
export interface ThreadUsage {
  /** Taps of the clock so far, and how many found the thread at work; null where no clock can run. */
  taps: { all: number; busy: number } | null;
  /** Null where the browser has no WebGPU. */
  gpu: {
    bytes: number;
    /** When the GPU had work of this thread, in ms since the epoch; only the last seconds. */
    spans: Array<[from: number, to: number]>;
  } | null;
  /** Bytes of WebAssembly memory. */
  wasm: { trainer: number; mapper: number };
  /** Bytes of the JavaScript heap with its arrays; null where the browser does not tell. */
  script: number | null;
  /** Bytes of decoded photos. */
  photos: number;
  /** Whether a video is being decoded. The GPU works for that, too, but no browser tells how much. */
  video: boolean;
}

/** Taps at random moments, 25 a second: work that comes in steps would hide from a regular beat. */
const CLOCK = `let next;
const tap = () => {
  postMessage(performance.timeOrigin + performance.now());
  next = setTimeout(tap, 20 + 40 * Math.random());
};
onmessage = ({ data }) => {
  clearTimeout(next);
  if (data) tap();
};`;
/** A free thread takes a tap within 0.3 ms. */
const BUSY_AFTER_MS = 0.5;
/** Measuring ends when nobody has asked for this long. */
const WATCH_MS = 5000;
const KEEP_SPANS_MS = 2500;

/** The same clock in all threads. */
const now = () => performance.timeOrigin + performance.now();

/** Bytes of a texture. Compressed formats, which this app does not use, would count too much. */
function textureBytes(t: GPUTexture): number {
  const [, channels, bits] = /^(r|rg|rgba|bgra)(8|16|32)/.exec(t.format) ?? [];
  const texel = channels ? (channels.length * Number(bits)) / 8 : 4;
  let texels = 0;
  for (let level = 0; level < t.mipLevelCount; level++) {
    const side = (length: number) => Math.max(1, length >> level);
    texels += side(t.width) * side(t.height) * (t.dimension === "3d" ? side(t.depthOrArrayLayers) : t.depthOrArrayLayers);
  }
  return texels * texel * t.sampleCount;
}

interface QueueWork {
  since: number;
  /** More was submitted since the GPU was last asked to say when it is done. */
  more: boolean;
}

interface Held {
  bytes: number;
  device: { bytes: number };
}

class Usage {
  /** Bytes of all GPU buffers and textures destroyed so far. */
  destroyed = 0;
  private watching = false;
  private asked = 0;
  private clock: Worker | null = null;
  private taps: ThreadUsage["taps"] = { all: 0, busy: 0 };

  private working = new Map<GPUQueue, QueueWork>();
  private spans: Array<[number, number]> = [];
  private devices = new WeakMap<GPUDevice, { bytes: number }>();
  private open = new Set<{ bytes: number }>();
  private held = new WeakMap<object, Held>();
  // The trainer lets go of its buffers without `destroy`; the browser frees them when it collects them.
  private collected = new FinalizationRegistry<Held>((held) => this.letGo(held));

  private memories: Array<{ part: "trainer" | "mapper"; memory: WeakRef<WebAssembly.Memory> }> = [];
  private bitmaps: Array<WeakRef<ImageBitmap>> = [];
  private decoders: Array<WeakRef<VideoDecoder>> = [];

  constructor() {
    if (typeof GPUDevice !== "undefined") this.followGpu();
    if (typeof WebAssembly !== "undefined") this.followWasm();
    if (typeof createImageBitmap !== "undefined") this.followBitmaps();
    if (typeof VideoDecoder !== "undefined") this.followVideo();
  }

  /** Measure time for the next few seconds. */
  watch(): void {
    this.asked = now();
    if (this.watching) return;
    this.watching = true;
    if (!this.clock && this.taps) {
      const failed = () => {
        this.clock = this.taps = null;
      };
      try {
        this.clock = new Worker(URL.createObjectURL(new Blob([CLOCK], { type: "text/javascript" })));
        this.clock.onerror = failed;
        this.clock.onmessage = ({ data }: MessageEvent<number>) => this.tapped(data);
      } catch {
        failed();
      }
    }
    this.clock?.postMessage(true);
  }

  private tapped(at: number): void {
    const time = now();
    const busy = time - at > BUSY_AFTER_MS;
    if (this.taps) {
      this.taps.all++;
      if (busy) this.taps.busy++;
    }
    // While the thread was at work it could not hear anyone ask.
    if (!busy && time - this.asked > WATCH_MS) {
      this.watching = false;
      this.clock?.postMessage(false);
    }
  }

  read(): ThreadUsage {
    const time = now();
    this.spans = this.spans.filter(([, to]) => to > time - KEEP_SPANS_MS);
    let bytes = 0;
    for (const device of this.open) bytes += device.bytes;
    const wasm = { trainer: 0, mapper: 0 };
    for (const { part, memory } of this.memories) wasm[part] += memory.deref()?.buffer.byteLength ?? 0;
    return {
      taps: this.taps && { ...this.taps },
      gpu:
        typeof GPUDevice === "undefined"
          ? null
          : { bytes, spans: [...this.spans, ...[...this.working.values()].map(({ since }): [number, number] => [since, time])] },
      wasm,
      script: (performance as { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? null,
      photos: this.photoBytes(),
      video: this.decoders.some((ref) => ref.deref()?.state === "configured"),
    };
  }

  // ---- GPU ---------------------------------------------------------------------------

  private followGpu(): void {
    const usage = this;
    const { submit } = GPUQueue.prototype;
    GPUQueue.prototype.submit = function (buffers) {
      submit.call(this, buffers);
      if (usage.watching) usage.submitted(this);
    };
    const { createBuffer, createTexture } = GPUDevice.prototype;
    GPUDevice.prototype.createBuffer = function (descriptor) {
      const buffer = createBuffer.call(this, descriptor);
      usage.hold(this, buffer, buffer.size);
      return buffer;
    };
    GPUDevice.prototype.createTexture = function (descriptor) {
      const texture = createTexture.call(this, descriptor);
      usage.hold(this, texture, textureBytes(texture));
      return texture;
    };
    for (const { prototype } of [GPUBuffer, GPUTexture]) {
      const { destroy } = prototype;
      prototype.destroy = function (this: GPUBuffer & GPUTexture) {
        const held = usage.held.get(this);
        if (held) {
          usage.destroyed += held.bytes;
          usage.letGo(held);
        }
        return destroy.call(this);
      };
    }
  }

  private hold(device: GPUDevice, resource: object, bytes: number): void {
    let total = this.devices.get(device);
    if (!total) {
      const opened = (total = { bytes: 0 });
      this.devices.set(device, opened);
      this.open.add(opened);
      // A device that is lost or destroyed takes all its memory with it.
      void device.lost.then(() => this.open.delete(opened));
    }
    const held = { bytes, device: total };
    total.bytes += bytes;
    this.held.set(resource, held);
    this.collected.register(resource, held);
  }

  private letGo(held: Held): void {
    held.device.bytes -= held.bytes;
    held.bytes = 0;
  }

  /** Asking the GPU about every submit would cost more than it tells: one question at a time will do. */
  private submitted(queue: GPUQueue): void {
    const work = this.working.get(queue);
    if (work) {
      work.more = true;
      return;
    }
    this.working.set(queue, { since: now(), more: false });
    this.askWhenDone(queue);
  }

  private askWhenDone(queue: GPUQueue): void {
    const done = () => {
      const work = this.working.get(queue)!;
      if (work.more && this.watching) {
        work.more = false;
        return this.askWhenDone(queue);
      }
      this.working.delete(queue);
      this.spans.push([work.since, now()]);
    };
    queue.onSubmittedWorkDone().then(done, done);
  }

  // ---- Memory ------------------------------------------------------------------------

  private followWasm(): void {
    const { instantiate, instantiateStreaming } = WebAssembly;
    const note = (instance: WebAssembly.Instance, imports: WebAssembly.Imports = {}) => {
      const part = "webtrainer_step" in instance.exports ? "trainer" : "mapper";
      for (const value of [instance.exports, ...Object.values(imports)].flatMap((group) => Object.values(group))) {
        if (!(value instanceof WebAssembly.Memory) || this.memories.some(({ memory }) => memory.deref() === value)) continue;
        this.memories.push({ part, memory: new WeakRef(value) });
      }
    };
    WebAssembly.instantiate = (async (source: WebAssembly.Module, imports?: WebAssembly.Imports) => {
      // An instance for a compiled module, or both for its bytes.
      const result = (await instantiate(source, imports)) as WebAssembly.Instance | WebAssembly.WebAssemblyInstantiatedSource;
      note("exports" in result ? result : result.instance, imports);
      return result;
    }) as typeof WebAssembly.instantiate;
    if (!instantiateStreaming) return;
    WebAssembly.instantiateStreaming = async (source, imports) => {
      const result = await instantiateStreaming(source, imports);
      note(result.instance, imports);
      return result;
    };
  }

  private followVideo(): void {
    const { decoders } = this;
    const { configure } = VideoDecoder.prototype;
    VideoDecoder.prototype.configure = function (config) {
      configure.call(this, config);
      decoders.push(new WeakRef(this));
    };
  }

  private followBitmaps(): void {
    const create = globalThis.createImageBitmap as (...args: unknown[]) => Promise<ImageBitmap>;
    globalThis.createImageBitmap = (async (...args: unknown[]) => {
      const bitmap = await create(...args);
      if (this.bitmaps.length >= 1000) this.photoBytes();
      this.bitmaps.push(new WeakRef(bitmap));
      return bitmap;
    }) as typeof createImageBitmap;
  }

  /** Also forgets the bitmaps that were closed or sent to another thread: those have no size. */
  private photoBytes(): number {
    let bytes = 0;
    this.bitmaps = this.bitmaps.filter((ref) => {
      const bitmap = ref.deref();
      const size = bitmap ? bitmap.width * bitmap.height * 4 : 0;
      bytes += size;
      return size > 0;
    });
    return bytes;
  }
}

// One for the thread, also when a development server loads this file again.
const shared = globalThis as { po3dgsUsage?: Pick<Usage, "watch" | "read" | "destroyed"> };
export const usage = (shared.po3dgsUsage ??= new Usage());

// SPDX-License-Identifier: MIT
/**
 * SIFT from the WebAssembly module that `npm run build:blood` makes of `blood/sift`. It finds what
 * the one inside the mapper's module finds, in less time and memory. An experiment: the language it
 * is written in, Blood, is not stable yet, so it only runs where asked to.
 */
import type { SiftEngine } from "./sift";

/** Slices are an address and a number of values, see `blood/sift/exports.blood`. */
interface Exports {
  memory: WebAssembly.Memory;
  blood_alloc(bytes: number, align: number): number;
  blood_free(address: number, bytes: number): void;
  __wasm_call_ctors?(): void;
  sift_extract(
    rgba: number, bytes: number, width: number, height: number, keypoints: number, keypointValues: number, scores: number, limit: number,
    descriptors: number, descriptorValues: number, rgb: number, rgbBytes: number
  ): number;
  sift_match(a: number, aValues: number, b: number, bValues: number, ratio: number, out: number, outValues: number): number;
}

const DESCRIPTOR = 128;

/** The engine of a compiled module, which needs nothing from outside. */
export function bloodSift(module: WebAssembly.Module): SiftEngine {
  const wasm = new WebAssembly.Instance(module).exports as unknown as Exports;
  wasm.__wasm_call_ctors?.();

  /** Runs `work`, which takes memory of the module with `room`, and gives that back afterwards. */
  function withRoom<R>(work: (room: (bytes: number) => number, put: (from: Uint8Array | Float32Array) => number) => R): R {
    const taken: [number, number][] = [];
    const room = (bytes: number) => {
      const size = Math.max(16, bytes);
      const at = wasm.blood_alloc(size, 16) >>> 0;
      if (at === 0) throw new Error("Not enough memory for the features of a photo");
      taken.push([at, size]);
      return at;
    };
    const put = (from: Uint8Array | Float32Array) => {
      const at = room(from.byteLength);
      new Uint8Array(wasm.memory.buffer, at).set(new Uint8Array(from.buffer, from.byteOffset, from.byteLength));
      return at;
    };
    const result = work(room, put);
    // Not after an exception: the module has stopped in the middle of something then.
    for (const [at, bytes] of taken) wasm.blood_free(at, bytes);
    return result;
  }

  // The memory has another buffer whenever it has grown, so these ask for it every time.
  const floats = (at: number, length: number) => new Float32Array(wasm.memory.buffer, at, length).slice();

  return {
    extract: (rgba, width, height, limit) =>
      withRoom((room, put) => {
        const pixels = put(rgba);
        const [keypoints, scores, descriptors, rgb] = [room(8 * limit), room(4 * limit), room(4 * DESCRIPTOR * limit), room(3 * limit)];
        const count = wasm.sift_extract(
          pixels, rgba.length, width, height, keypoints, 2 * limit, scores, limit, descriptors, DESCRIPTOR * limit, rgb, 3 * limit
        );
        if (count < 0) throw new Error(`A photo of ${width} x ${height} pixels does not have ${rgba.length} bytes`);
        return {
          keypoints: floats(keypoints, 2 * count),
          scores: floats(scores, count),
          descriptors: floats(descriptors, DESCRIPTOR * count),
          rgb: new Uint8Array(wasm.memory.buffer, rgb, 3 * count).slice(),
        };
      }),
    match: (a, b, ratio) =>
      withRoom((room, put) => {
        const [left, right] = [put(a), put(b)];
        const most = 2 * Math.floor(a.length / DESCRIPTOR);
        const matches = room(4 * most);
        const count = wasm.sift_match(left, a.length, right, b.length, ratio, matches, most);
        if (count < 0) throw new Error("SIFT descriptors must have unit length");
        return new Uint32Array(wasm.memory.buffer, matches, 2 * count).slice();
      }),
  };
}

/**
 * The engine of the module at `url`. When that does not load, or stops in the middle, `other` does
 * the work from there on and `failed` hears why.
 */
export async function loadBloodSift(url: string, other: SiftEngine, failed: (reason: string) => void): Promise<SiftEngine> {
  const giveUp = (err: unknown) => {
    failed(err instanceof Error ? err.message : String(err));
    return other;
  };
  let engine = await fetch(url)
    .then(async (response) => {
      if (!response.ok) throw new Error(`${url}: ${response.status}`);
      return bloodSift(await WebAssembly.compile(await response.arrayBuffer()));
    })
    .catch(giveUp);
  function run<R>(work: (engine: SiftEngine) => R): R {
    try {
      return work(engine);
    } catch (err) {
      if (engine === other) throw err;
      engine = giveUp(err);
      return work(engine);
    }
  }
  return {
    extract: (rgba, width, height, limit) => run((sift) => sift.extract(rgba, width, height, limit)),
    match: (a, b, ratio) => run((sift) => sift.match(a, b, ratio)),
  };
}

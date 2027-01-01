// SPDX-License-Identifier: Apache-2.0
import type * as ort from "onnxruntime-web/webgpu";
import { LomaGpu } from "../loma/gpu";
import { loadFiles, type ModelFile } from "../loma/models";
import { LomaUnsupportedError } from "../loma/types";
import { HANDHELD } from "../resources/device";
import { eomt, type MaskModel, type Output } from "./models";
import type { NetworkInput } from "./photo";
import { MaskUnsupportedError, type Findings } from "./types";

export interface NetworkOptions {
  /** Folder that serves `manifest.json` and the model file it names. */
  modelUrl: string | URL;
  /** Folder that serves onnxruntime-web's .wasm file; by default the bundler's copy is used. */
  wasmUrl?: string;
  /** Bytes of the model download; a cached file counts at once. */
  onProgress?: (loadedBytes: number, totalBytes: number) => void;
}

/**
 * ONNX Runtime. The usual build makes Safari compile code that takes 2 GB of memory and more, which ends
 * the page on a phone. Since version 27 Safari can run the build that lets WebAssembly wait for promises:
 * half the memory, and as fast. The build for the Safari before that is slower, and opens the GPU itself.
 */
const runtime = (): Promise<typeof ort> => {
  if (!HANDHELD) return import("onnxruntime-web/webgpu");
  return "Suspending" in WebAssembly ? import("onnxruntime-web/jspi") : import("onnxruntime-web/all");
};

/** ONNX Runtime makes its buffers anew for every photo: pieces for `sweep`. */
const WASTE = 16;

/** The GPU helpers are shared with the feature networks; only the name of the error differs. */
async function supported<T>(work: () => Promise<T>): Promise<T> {
  try {
    return await work();
  } catch (error) {
    if (error instanceof LomaUnsupportedError) throw new MaskUnsupportedError(error.message, { cause: error });
    throw error;
  }
}

/** The network that looks for people, vehicles, animals and sky, on WebGPU. For use in a worker. */
export class MaskNetwork {
  private queue: Promise<unknown> = Promise.resolve();

  private constructor(
    private readonly ort: typeof import("onnxruntime-web/webgpu"),
    private readonly gpu: LomaGpu,
    private readonly session: ort.InferenceSession,
    private readonly model: MaskModel
  ) {}

  /** Checks the GPU before anything is downloaded. */
  static create({ modelUrl, wasmUrl, onProgress }: NetworkOptions): Promise<MaskNetwork> {
    return supported(async () => {
      const gpu = await LomaGpu.open();
      try {
        const ort = await runtime();
        ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages cannot send
        ort.env.logLevel = "error";
        if (wasmUrl) ort.env.wasm.wasmPaths = wasmUrl;
        const base = new URL(modelUrl, globalThis.location?.href);
        if (!base.pathname.endsWith("/")) base.pathname += "/";
        const load = (graph: Uint8Array<ArrayBuffer>) =>
          gpu.run("load the mask network", () =>
            ort.InferenceSession.create(graph, {
              executionProviders: [{ name: "webgpu", device: gpu.device as never, storageBufferCacheMode: "lazyRelease" }],
              graphOptimizationLevel: "all",
              logSeverityLevel: 3,
            })
          );
        const [session] = (await loadFiles<{ network: ModelFile }, ort.InferenceSession>(base, ({ network }) => [network], onProgress, undefined, load)).data;
        return new MaskNetwork(ort, gpu, session, eomt);
      } catch (error) {
        gpu.device.destroy();
        throw error;
      }
    });
  }

  /** What the network sees in the photo. Calls may overlap; the GPU does one after the other. */
  async look({ planes, used }: NetworkInput): Promise<Findings> {
    const { side } = this.model;
    const feeds = { [this.session.inputNames[0]]: new this.ort.Tensor("float16", planes, [1, 3, side, side]) };
    const result = this.queue.then(() => supported(() => this.gpu.run("look at the photo", () => this.session.run(feeds), WASTE)));
    this.queue = result.catch(() => undefined);
    return this.model.read((await result) as Record<string, Output>, used);
  }
}

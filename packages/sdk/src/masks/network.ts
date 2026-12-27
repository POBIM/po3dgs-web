// SPDX-License-Identifier: Apache-2.0
import * as ort from "onnxruntime-web/webgpu";
import { LomaGpu } from "../loma/gpu";
import { loadFiles, type ModelFile } from "../loma/models";
import { LomaUnsupportedError } from "../loma/types";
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
    private readonly gpu: LomaGpu,
    private readonly session: ort.InferenceSession,
    private readonly model: MaskModel
  ) {}

  /** Checks the GPU before anything is downloaded. */
  static create({ modelUrl, wasmUrl, onProgress }: NetworkOptions): Promise<MaskNetwork> {
    return supported(async () => {
      const gpu = await LomaGpu.open();
      try {
        ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages cannot send
        ort.env.logLevel = "error";
        if (wasmUrl) ort.env.wasm.wasmPaths = wasmUrl;
        const base = new URL(modelUrl, globalThis.location?.href);
        if (!base.pathname.endsWith("/")) base.pathname += "/";
        const [graph] = (await loadFiles<{ network: ModelFile }>(base, ({ network }) => [network], onProgress)).data;
        const session = await gpu.run("load the mask network", () =>
          ort.InferenceSession.create(graph, {
            executionProviders: [{ name: "webgpu", device: gpu.device as never, storageBufferCacheMode: "lazyRelease" }],
            graphOptimizationLevel: "all",
            logSeverityLevel: 3,
          })
        );
        return new MaskNetwork(gpu, session, eomt);
      } catch (error) {
        gpu.device.destroy();
        throw error;
      }
    });
  }

  /** What the network sees in the photo. Calls may overlap; the GPU does one after the other. */
  async look({ planes, used }: NetworkInput): Promise<Findings> {
    const { side } = this.model;
    const feeds = { [this.session.inputNames[0]]: new ort.Tensor("float16", planes, [1, 3, side, side]) };
    const result = this.queue.then(() => supported(() => this.gpu.run("look at the photo", () => this.session.run(feeds))));
    this.queue = result.catch(() => undefined);
    return this.model.read((await result) as Record<string, Output>, used);
  }
}

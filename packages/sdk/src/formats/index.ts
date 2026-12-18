// SPDX-License-Identifier: MIT
import { SplatFormatError } from "./errors";
import type { FormatRequest, FormatResponse } from "./formats.worker";
import type { Bytes } from "./ply";
import type { ConvertSplats, ReadSplats, ViewSplats } from "./types";
import { workerName } from "../resources/names";

export { SplatFormatError, type SplatFormatErrorCode } from "./errors";
export { DUST_MIN_OPACITY } from "./ply";
export type { ConvertOptions, ConvertSplats, ReadSplats, SplatFormat, ViewSplats } from "./types";

type Result = Extract<FormatResponse, { type: "result" }>;

/** One worker per call: ending it gives all of its memory back, also after a cancel. */
function run(request: FormatRequest, transfer: Transferable[], signal?: AbortSignal, onProgress?: (progress: number) => void): Promise<Result> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const worker = new Worker(new URL("./formats.worker.ts", import.meta.url), { type: "module", name: workerName("formats") });
    const abort = () => settle(() => reject(signal?.reason));
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      worker.terminate();
      act();
    };
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (event) => settle(() => reject(new Error(event.message || "The model worker stopped")));
    worker.onmessage = ({ data }: MessageEvent<FormatResponse>) => {
      if (data.type === "progress") onProgress?.(data.progress);
      else if (data.type === "result") settle(() => resolve(data));
      else settle(() => reject(data.code ? new SplatFormatError(data.code, data.message) : new Error(data.message)));
    };
    worker.postMessage(request, transfer);
  });
}

export const convertSplats: ConvertSplats = async (ply, to, options = {}) => {
  const { minOpacity, signal, onProgress } = options;
  // Memory shared with others, such as that of a WASM module, cannot be handed over.
  const own = ply.buffer instanceof ArrayBuffer && ply.byteLength === ply.buffer.byteLength;
  const bytes = (own ? ply : ply.slice()) as Bytes;
  const result = await run({ type: "convert", ply: bytes, to, minOpacity }, [bytes.buffer], signal, onProgress);
  return { bytes: result.bytes, splats: result.splats };
};

export const readSplats: ReadSplats = async (file) => (await run({ type: "read", file }, [])).bytes;

export const viewSplats: ViewSplats = async (file, { minOpacity, signal } = {}) => {
  const { bytes, splats } = await run({ type: "view", file, minOpacity }, [], signal);
  return { count: splats, step: 0, data: bytes };
};

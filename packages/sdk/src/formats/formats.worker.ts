// SPDX-License-Identifier: MIT
import "../resources/probe";
import { packCloud } from "./cloud";
import { convert, read } from "./convert";
import { SplatFormatError, type SplatFormatErrorCode } from "./errors";
import { openTable, type Bytes } from "./ply";
import type { SplatFormat } from "./types";

export type FormatRequest =
  | { type: "convert"; ply: Bytes; to: SplatFormat; minOpacity?: number }
  | { type: "read"; file: Blob }
  | { type: "view"; file: Blob; minOpacity?: number };

export type FormatResponse =
  | { type: "progress"; progress: number }
  | { type: "result"; bytes: Bytes; splats: number }
  | { type: "error"; code: SplatFormatErrorCode | null; message: string };

const post = (message: FormatResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });

let told = 0;
const progress = (done: number) => {
  // A message per percent is plenty.
  if (done < told + 0.01) return;
  told = done;
  post({ type: "progress", progress: Math.min(1, done) });
};

async function answer(request: FormatRequest): Promise<{ bytes: Bytes; splats: number }> {
  if (request.type === "convert") return convert(request.ply, request.to, request.minOpacity, progress);
  const bytes = await read(request.file, progress);
  if (request.type === "read") return { bytes, splats: 0 };
  const cloud = packCloud(openTable(bytes), request.minOpacity);
  return { bytes: cloud.data, splats: cloud.count };
}

self.onmessage = async ({ data }: MessageEvent<FormatRequest>) => {
  try {
    const result = await answer(data);
    post({ type: "result", ...result }, [result.bytes.buffer]);
  } catch (error) {
    if (error instanceof SplatFormatError) return post({ type: "error", code: error.code, message: error.message });
    // Browsers report an allocation that failed as a RangeError.
    const memory = error instanceof RangeError && /alloc|memory|array (buffer )?length/i.test(error.message);
    const message = error instanceof Error ? error.message : String(error);
    post({ type: "error", code: memory ? "too-large" : null, message: memory ? "There is not enough memory for this model" : message });
  }
};

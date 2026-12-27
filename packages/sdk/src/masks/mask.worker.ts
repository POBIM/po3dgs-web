// SPDX-License-Identifier: Apache-2.0
/** Runs the network that looks at the photos. What the processor has to do for them is in `photo.ts`. */
import "../resources/probe";
import { MaskNetwork } from "./network";
import type { NetworkInput } from "./photo";
import { MaskUnsupportedError, type Findings } from "./types";

export interface MaskRequest {
  start?: { modelUrl: string; wasmUrl?: string };
  look?: { id: number; input: NetworkInput };
}

export type MaskResponse =
  | { type: "progress"; loadedBytes: number; totalBytes: number }
  | { type: "ready" }
  | { type: "found"; id: number; found: Findings; networkMs: number }
  /** Without `id` the network could not be started. */
  | { type: "error"; id?: number; unsupported: boolean; message: string };

const post = (message: MaskResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });

let network: Promise<MaskNetwork>;
/** When the photo before was done: until then the next one waits. */
let free = 0;

self.onmessage = async ({ data: { start, look } }: MessageEvent<MaskRequest>) => {
  try {
    if (start) {
      network = MaskNetwork.create({ ...start, onProgress: (loadedBytes, totalBytes) => post({ type: "progress", loadedBytes, totalBytes }) });
      await network;
      post({ type: "ready" });
    }
    if (look) {
      const asked = performance.now();
      const found = await (await network).look(look.input);
      const networkMs = performance.now() - Math.max(asked, free);
      free = performance.now();
      const maps = [...found.objects.map((o) => o.shape), ...(found.sky ? [found.sky] : [])];
      post({ type: "found", id: look.id, found, networkMs }, maps.map((map) => map.data.buffer as ArrayBuffer));
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    post({ type: "error", id: look?.id, unsupported: error instanceof MaskUnsupportedError, message });
  }
};

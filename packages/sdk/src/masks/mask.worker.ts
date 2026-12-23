// SPDX-License-Identifier: Apache-2.0
import "../resources/probe";
import { encodeMask } from "./apply";
import { buildMask, chooseObjects } from "./clean";
import { MaskNetwork } from "./network";
import { MaskUnsupportedError, type MaskStats, type MaskTargets, type ObjectKind, type RgbaImage } from "./types";

export interface MaskRequest {
  start?: { modelUrl: string; wasmUrl?: string; targets: MaskTargets; maxDim: number };
  photo?: { id: number; file: Blob };
}

export interface MaskedPhoto {
  /** Grey PNG of `width` x `height`; null when the whole photo can be used. */
  mask: Blob | null;
  width: number;
  height: number;
  stats: MaskStats;
}

export type MaskResponse =
  | { type: "progress"; loadedBytes: number; totalBytes: number }
  | { type: "ready" }
  | { type: "masked"; id: number; result: MaskedPhoto }
  /** Without `id` the network could not be started. */
  | { type: "error"; id?: number; unsupported: boolean; message: string };

const post = (message: MaskResponse) => self.postMessage(message);

let network: Promise<MaskNetwork>;
let kinds: Set<ObjectKind>;
let sky = false;
let maxDim = 0;

self.onmessage = async ({ data: { start, photo } }: MessageEvent<MaskRequest>) => {
  try {
    if (start) {
      const { people, vehicles, animals } = start.targets;
      kinds = new Set<ObjectKind>([...(people ? (["person"] as const) : []), ...(vehicles ? (["vehicle"] as const) : []), ...(animals ? (["animal"] as const) : [])]);
      sky = start.targets.sky === true;
      maxDim = start.maxDim;
      network = MaskNetwork.create({ ...start, onProgress: (loadedBytes, totalBytes) => post({ type: "progress", loadedBytes, totalBytes }) });
      await network;
      post({ type: "ready" });
    }
    if (photo) post({ type: "masked", id: photo.id, result: await maskPhoto(photo.file) });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    post({ type: "error", id: photo?.id, unsupported: error instanceof MaskUnsupportedError, message });
  }
};

async function maskPhoto(file: Blob): Promise<MaskedPhoto> {
  const started = performance.now();
  const photo = await readPhoto(file);
  const read = performance.now();
  const found = await (await network).look(photo);
  const looked = performance.now();
  const objects = chooseObjects(found.objects, photo.width, photo.height, kinds);
  const { mask, removed, sky: skyShare } = buildMask(photo, { objects, sky: sky ? found.sky : null });
  const blob = await encodeMask(mask);
  return {
    mask: blob,
    width: mask.width,
    height: mask.height,
    stats: {
      objects: objects.filter((o) => o.kind !== "carried").length,
      removed,
      sky: skyShare,
      readMs: read - started,
      networkMs: looked - read,
      maskMs: performance.now() - looked,
    },
  };
}

/** The photo, upright, with a long side of at most `maxDim`. */
async function readPhoto(file: Blob): Promise<RgbaImage> {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const [width, height] = [Math.max(1, Math.round(bitmap.width * scale)), Math.max(1, Math.round(bitmap.height * scale))];
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("2D canvas context unavailable");
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return context.getImageData(0, 0, width, height);
}

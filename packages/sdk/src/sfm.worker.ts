import initSfmWasm, {
  reconstructFromImages,
  reconstructFromExternalFeatures,
} from "../pkg-sfm/sfm_wasm.js";
import type { ExternalFeaturesPayload, SfmConfig, SfmStats, CameraPoseExport } from "./types.js";

export type SfmWorkerRequest =
  | {
      id: number;
      kind: "images";
      imageNames: string[];
      imageBlobs: ArrayBuffer[];
      config?: SfmConfig;
    }
  | {
      id: number;
      kind: "external";
      payload: ExternalFeaturesPayload;
      config?: SfmConfig;
    };

export type SfmWorkerResponse =
  | { id: number; type: "progress"; stage: string; progress: number }
  | {
      id: number;
      type: "result";
      camerasBin: ArrayBuffer;
      imagesBin: ArrayBuffer;
      points3dBin: ArrayBuffer;
      stats: SfmStats;
      cameras: CameraPoseExport[];
    }
  | { id: number; type: "error"; message: string };

let sfmReady: Promise<void> | null = null;

async function ensureReady(): Promise<void> {
  if (!sfmReady) {
    sfmReady = initSfmWasm().then(() => undefined);
  }
  await sfmReady;
}

function toArrayBuffer(u8: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(u8.byteLength);
  copy.set(u8);
  return copy.buffer;
}

self.onmessage = async (event: MessageEvent<SfmWorkerRequest>) => {
  const req = event.data;
  try {
    await ensureReady();
    const cfg = req.config ? JSON.stringify(req.config) : undefined;
    const onProgress = (stage: string, progress: number) => {
      const msg: SfmWorkerResponse = { id: req.id, type: "progress", stage, progress };
      self.postMessage(msg);
    };

    const output =
      req.kind === "images"
        ? reconstructFromImages(
            req.imageNames,
            req.imageBlobs.map((buf) => new Uint8Array(buf)),
            cfg,
            onProgress
          )
        : reconstructFromExternalFeatures(JSON.stringify(req.payload), cfg, onProgress);

    try {
      const camerasBin = toArrayBuffer(output.camerasBin());
      const imagesBin = toArrayBuffer(output.imagesBin());
      const points3dBin = toArrayBuffer(output.points3dBin());
      const stats = output.stats() as SfmStats;
      const cameras = output.cameras() as CameraPoseExport[];

      const res: SfmWorkerResponse = {
        id: req.id,
        type: "result",
        camerasBin,
        imagesBin,
        points3dBin,
        stats,
        cameras,
      };
      self.postMessage(res, { transfer: [camerasBin, imagesBin, points3dBin] });
    } finally {
      output.free();
    }
  } catch (err) {
    const res: SfmWorkerResponse = {
      id: req.id,
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(res);
  }
};

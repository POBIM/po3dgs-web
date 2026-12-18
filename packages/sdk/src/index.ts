import initSplatWasm, {
  initWebGpu as wasmInitWebGpu,
  runSmokeTest as wasmRunSmokeTest,
  WebTrainer as WasmWebTrainer,
} from "../pkg/splat_wasm.js";
import initSfmWasm, {
  reconstructFromImages as wasmReconstructFromImages,
  reconstructFromExternalFeatures as wasmReconstructFromExternalFeatures,
} from "../pkg-sfm/sfm_wasm.js";
import type { SfmWorkerRequest, SfmWorkerResponse } from "./sfm.worker.js";
import type {
  AdapterSummary,
  CameraPoseExport,
  ExternalFeaturesPayload,
  SfmConfig,
  SfmReconstruction,
  SfmStats,
  StepStats,
  TrainConfig,
} from "./types.js";
import { extractSharpFramesFromVideo, type VideoExtractOptions } from "./video.js";
import type { FeatureMatcherFrontend } from "./onnx-frontend.js";

export * from "./types.js";
export * from "./video.js";
export * from "./opfs.js";
export * from "./profile.js";
export * from "./onnx-frontend.js";

let splatWasmReady: Promise<void> | null = null;
let sfmWasmReady: Promise<void> | null = null;
let nextWorkerReqId = 1;

export async function ensureWasmInitialized(): Promise<void> {
  if (!splatWasmReady) {
    splatWasmReady = initSplatWasm().then(() => undefined);
  }
  await splatWasmReady;
}

export async function ensureSfmWasmInitialized(): Promise<void> {
  if (!sfmWasmReady) {
    sfmWasmReady = initSfmWasm().then(() => undefined);
  }
  await sfmWasmReady;
}

export async function initWebGpu(): Promise<AdapterSummary> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    throw new Error(
      "WebGPU is not available in this browser. Use Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled."
    );
  }
  await ensureWasmInitialized();
  return (await wasmInitWebGpu()) as AdapterSummary;
}

export async function runSmokeTest(): Promise<void> {
  await ensureWasmInitialized();
  await wasmRunSmokeTest();
}

function runSfmInWorker(
  req: SfmWorkerRequest,
  transfers: Transferable[],
  options?: {
    signal?: AbortSignal;
    onProgress?: (stage: string, progress: number) => void;
  }
): Promise<{
  camerasBin: Uint8Array;
  imagesBin: Uint8Array;
  points3dBin: Uint8Array;
  stats: SfmStats;
  cameras: CameraPoseExport[];
}> {
  return new Promise((resolve, reject) => {
    if (options?.signal?.aborted) {
      reject(new DOMException("SfM cancelled", "AbortError"));
      return;
    }

    const worker = new Worker(new URL("./sfm.worker.ts", import.meta.url), {
      type: "module",
    });

    const cleanup = () => {
      options?.signal?.removeEventListener("abort", onAbort);
      worker.terminate();
    };

    const onAbort = () => {
      cleanup();
      reject(new DOMException("SfM cancelled by user", "AbortError"));
    };

    options?.signal?.addEventListener("abort", onAbort, { once: true });

    worker.onmessage = (event: MessageEvent<SfmWorkerResponse>) => {
      const msg = event.data;
      if (msg.id !== req.id) return;
      if (msg.type === "progress") {
        options?.onProgress?.(msg.stage, msg.progress);
      } else if (msg.type === "result") {
        cleanup();
        resolve({
          camerasBin: new Uint8Array(msg.camerasBin),
          imagesBin: new Uint8Array(msg.imagesBin),
          points3dBin: new Uint8Array(msg.points3dBin),
          stats: msg.stats,
          cameras: msg.cameras,
        });
      } else if (msg.type === "error") {
        cleanup();
        reject(new Error(msg.message));
      }
    };

    worker.onerror = (err) => {
      cleanup();
      reject(new Error(err.message || "SfM Web Worker crashed"));
    };

    worker.postMessage(req, transfers);
  });
}

/**
 * Run in-browser Structure-from-Motion (SIFT-128 + 5-point RANSAC + P3P + Schur Bundle Adjustment)
 * directly on raw photo files (JPG/PNG/WebP). Runs in a Dedicated Web Worker by default so the UI
 * stays responsive and cancellable.
 */
export async function reconstructFromPhotoFiles(
  files: FileList | File[],
  options?: {
    sfmConfig?: SfmConfig;
    useWorker?: boolean;
    frontend?: FeatureMatcherFrontend;
    signal?: AbortSignal;
    onProgress?: (stage: string, progress: number) => void;
  }
): Promise<SfmReconstruction> {
  const imageExt = /\.(jpe?g|png|webp)$/i;
  const imgFiles = Array.from(files)
    .filter((f) => imageExt.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name));

  if (imgFiles.length < 2) {
    throw new Error("Please select at least 2 photos (JPG, PNG, or WebP) with overlapping views.");
  }

  options?.onProgress?.(`Reading ${imgFiles.length} photo files…`, 0.02);
  const imageNames: string[] = [];
  const imageBlobs: Uint8Array[] = [];
  for (const file of imgFiles) {
    if (options?.signal?.aborted) {
      throw new DOMException("SfM cancelled", "AbortError");
    }
    imageNames.push(file.name);
    imageBlobs.push(new Uint8Array(await file.arrayBuffer()));
  }

  // Optional external ONNX / neural feature frontend (e.g. XFeat / LightGlue / LoMa).
  if (options?.frontend) {
    const payload = await options.frontend.extractAndMatch(
      imageNames,
      imageBlobs,
      (stage, p) => options.onProgress?.(`[${options.frontend!.name}] ${stage}`, p * 0.55)
    );
    return await reconstructFromExternalFeatures(payload, imageNames, imageBlobs, {
      sfmConfig: options.sfmConfig,
      useWorker: options.useWorker,
      signal: options.signal,
      onProgress: (stage, p) => options.onProgress?.(stage, 0.55 + p * 0.45),
    });
  }

  const useWorker = (options?.useWorker ?? true) && typeof Worker !== "undefined";
  if (useWorker) {
    // Send cloned buffers to the worker so we keep `imageBlobs` intact for 3DGS training.
    const workerBuffers = imageBlobs.map((u8) => {
      const copy = new Uint8Array(u8.byteLength);
      copy.set(u8);
      return copy.buffer;
    });
    const res = await runSfmInWorker(
      {
        id: nextWorkerReqId++,
        kind: "images",
        imageNames,
        imageBlobs: workerBuffers,
        config: options?.sfmConfig,
      },
      workerBuffers,
      { signal: options?.signal, onProgress: options?.onProgress }
    );
    return { ...res, imageNames, imageBlobs };
  }

  await ensureSfmWasmInitialized();
  const cfg = options?.sfmConfig ? JSON.stringify(options.sfmConfig) : undefined;
  const output = wasmReconstructFromImages(imageNames, imageBlobs, cfg, options?.onProgress);
  try {
    return {
      camerasBin: output.camerasBin(),
      imagesBin: output.imagesBin(),
      points3dBin: output.points3dBin(),
      stats: output.stats() as SfmStats,
      cameras: output.cameras() as CameraPoseExport[],
      imageNames,
      imageBlobs,
    };
  } finally {
    output.free();
  }
}

/**
 * Run in-browser SfM from externally extracted features & matches
 * (e.g. `onnxruntime-web` running LoMa, XFeat, or SuperPoint+LightGlue).
 */
export async function reconstructFromExternalFeatures(
  payload: ExternalFeaturesPayload,
  imageNames: string[],
  imageBlobs: Uint8Array[],
  options?: {
    sfmConfig?: SfmConfig;
    useWorker?: boolean;
    signal?: AbortSignal;
    onProgress?: (stage: string, progress: number) => void;
  }
): Promise<SfmReconstruction> {
  const useWorker = (options?.useWorker ?? true) && typeof Worker !== "undefined";
  if (useWorker) {
    const res = await runSfmInWorker(
      {
        id: nextWorkerReqId++,
        kind: "external",
        payload,
        config: options?.sfmConfig,
      },
      [],
      { signal: options?.signal, onProgress: options?.onProgress }
    );
    return { ...res, imageNames, imageBlobs };
  }

  await ensureSfmWasmInitialized();
  const cfg = options?.sfmConfig ? JSON.stringify(options.sfmConfig) : undefined;
  const output = wasmReconstructFromExternalFeatures(
    JSON.stringify(payload),
    cfg,
    options?.onProgress
  );
  try {
    return {
      camerasBin: output.camerasBin(),
      imagesBin: output.imagesBin(),
      points3dBin: output.points3dBin(),
      stats: output.stats() as SfmStats,
      cameras: output.cameras() as CameraPoseExport[],
      imageNames,
      imageBlobs,
    };
  } finally {
    output.free();
  }
}

export class GaussianTrainer {
  private inner: WasmWebTrainer;

  private constructor(inner: WasmWebTrainer) {
    this.inner = inner;
  }

  static async createSynthetic(options?: {
    numViews?: number;
    width?: number;
    height?: number;
    config?: TrainConfig;
  }): Promise<GaussianTrainer> {
    await ensureWasmInitialized();
    const numViews = options?.numViews ?? 16;
    const width = options?.width ?? 256;
    const height = options?.height ?? 256;
    const cfg = options?.config ? JSON.stringify(options.config) : undefined;
    const inner = await WasmWebTrainer.createSynthetic(numViews, width, height, cfg);
    return new GaussianTrainer(inner);
  }

  static async createFromSfm(
    sfm: SfmReconstruction,
    options?: {
      maxDim?: number;
      config?: TrainConfig;
    }
  ): Promise<GaussianTrainer> {
    await ensureWasmInitialized();
    const cfg = options?.config ? JSON.stringify(options.config) : undefined;
    const inner = await WasmWebTrainer.createFromColmap(
      sfm.camerasBin,
      false,
      sfm.imagesBin,
      false,
      sfm.points3dBin,
      false,
      sfm.imageNames,
      sfm.imageBlobs,
      options?.maxDim ?? 512,
      cfg
    );
    return new GaussianTrainer(inner);
  }

  /**
   * Full Photo-to-3DGS Pipeline in 1 call:
   * Raw Photos -> SfM Web Worker (sfm-wasm) -> WebGPU 3DGS Trainer (splat-wasm).
   */
  static async createFromPhotos(
    files: FileList | File[],
    options?: {
      maxDim?: number;
      sfmConfig?: SfmConfig;
      trainConfig?: TrainConfig;
      useWorker?: boolean;
      frontend?: FeatureMatcherFrontend;
      signal?: AbortSignal;
      onProgress?: (stage: string, progress: number) => void;
    }
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const sfm = await reconstructFromPhotoFiles(files, {
      sfmConfig: options?.sfmConfig,
      useWorker: options?.useWorker,
      frontend: options?.frontend,
      signal: options?.signal,
      onProgress: options?.onProgress,
    });
    options?.onProgress?.("Uploading views & seeds to WebGPU…", 0.98);
    const trainer = await GaussianTrainer.createFromSfm(sfm, {
      maxDim: options?.maxDim ?? 512,
      config: options?.trainConfig,
    });
    options?.onProgress?.("Ready to train on WebGPU!", 1.0);
    return { trainer, sfm };
  }

  /**
   * Full Video-to-3DGS Pipeline in 1 call:
   * Local MP4/MOV/WebM -> Sharp Frame Sampling -> SfM Web Worker -> WebGPU 3DGS Trainer.
   */
  static async createFromVideo(
    videoFile: File,
    options?: {
      video?: Omit<VideoExtractOptions, "signal" | "onProgress">;
      maxDim?: number;
      sfmConfig?: SfmConfig;
      trainConfig?: TrainConfig;
      useWorker?: boolean;
      frontend?: FeatureMatcherFrontend;
      signal?: AbortSignal;
      onProgress?: (stage: string, progress: number) => void;
    }
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const extracted = await extractSharpFramesFromVideo(videoFile, {
      ...options?.video,
      signal: options?.signal,
      onProgress: (stage, p) => options?.onProgress?.(stage, p * 0.25),
    });

    return await GaussianTrainer.createFromPhotos(extracted.files, {
      maxDim: options?.maxDim ?? 512,
      sfmConfig: options?.sfmConfig,
      trainConfig: options?.trainConfig,
      useWorker: options?.useWorker,
      frontend: options?.frontend,
      signal: options?.signal,
      onProgress: (stage, p) => options?.onProgress?.(stage, 0.25 + p * 0.75),
    });
  }

  static async createFromColmapFiles(
    files: FileList | File[],
    options?: {
      maxDim?: number;
      config?: TrainConfig;
    }
  ): Promise<GaussianTrainer> {
    await ensureWasmInitialized();
    const list = Array.from(files);

    const findColmap = (stem: string): { file: File; isText: boolean } | null => {
      const bin = list.find((f) => f.name.toLowerCase() === `${stem}.bin`);
      if (bin) return { file: bin, isText: false };
      const txt = list.find((f) => f.name.toLowerCase() === `${stem}.txt`);
      if (txt) return { file: txt, isText: true };
      return null;
    };

    const cameras = findColmap("cameras");
    const images = findColmap("images");
    const points3d = findColmap("points3d");

    if (!cameras || !images || !points3d) {
      throw new Error(
        "Missing COLMAP files: expected cameras.(bin|txt), images.(bin|txt), and points3D.(bin|txt) inside the selected folder."
      );
    }

    const imageExt = /\.(jpe?g|png|webp)$/i;
    const imgFiles = list.filter((f) => imageExt.test(f.name));
    if (imgFiles.length === 0) {
      throw new Error("No JPG/PNG/WebP images found in the selected folder.");
    }

    const [camBuf, imgBuf, ptsBuf] = await Promise.all([
      cameras.file.arrayBuffer(),
      images.file.arrayBuffer(),
      points3d.file.arrayBuffer(),
    ]);

    const imageNames: string[] = [];
    const imageBlobs: Uint8Array[] = [];
    for (const file of imgFiles) {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      const parts = rel.split("/images/");
      const key = parts.length > 1 ? parts[parts.length - 1] : file.name;
      imageNames.push(key);
      imageBlobs.push(new Uint8Array(await file.arrayBuffer()));
    }

    const cfg = options?.config ? JSON.stringify(options.config) : undefined;
    const inner = await WasmWebTrainer.createFromColmap(
      new Uint8Array(camBuf),
      cameras.isText,
      new Uint8Array(imgBuf),
      images.isText,
      new Uint8Array(ptsBuf),
      points3d.isText,
      imageNames,
      imageBlobs,
      options?.maxDim ?? 512,
      cfg
    );
    return new GaussianTrainer(inner);
  }

  get numViews(): number {
    return this.inner.numViews();
  }

  get numSplats(): number {
    return this.inner.numSplats();
  }

  get stepCount(): number {
    return this.inner.stepCount();
  }

  viewSize(viewIndex: number): { width: number; height: number } {
    return {
      width: this.inner.viewWidth(viewIndex),
      height: this.inner.viewHeight(viewIndex),
    };
  }

  viewGroundTruthRgba(viewIndex: number): Uint8Array {
    return this.inner.viewGroundTruthRgba(viewIndex);
  }

  async step(): Promise<StepStats> {
    return (await this.inner.step()) as StepStats;
  }

  async renderViewRgba(viewIndex: number): Promise<Uint8Array> {
    return await this.inner.renderViewRgba(viewIndex);
  }

  async renderOrbitRgba(
    yaw: number,
    pitch: number,
    radiusScale: number,
    width: number,
    height: number
  ): Promise<Uint8Array> {
    return await this.inner.renderOrbitRgba(yaw, pitch, radiusScale, width, height);
  }

  async exportPly(): Promise<Uint8Array> {
    return await this.inner.exportPly();
  }

  dispose(): void {
    this.inner.free();
  }
}

export function drawRgbaToCanvas(
  canvas: HTMLCanvasElement,
  rgba: Uint8Array,
  width: number,
  height: number
): void {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const clamped = new Uint8ClampedArray(rgba);
  ctx.putImageData(new ImageData(clamped, width, height), 0, 0);
}

export function downloadBytes(bytes: Uint8Array, filename: string): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

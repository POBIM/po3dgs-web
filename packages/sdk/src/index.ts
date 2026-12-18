import initSplatWasm, {
  initWebGpu as wasmInitWebGpu,
  runSmokeTest as wasmRunSmokeTest,
  WebTrainer as WasmWebTrainer,
} from "../pkg/splat_wasm.js";
import type {
  AdapterSummary,
  Evaluation,
  SfmReconstruction,
  StepStats,
  TrainConfig,
  TrainPlan,
} from "./types";
import { reconstructFromPhotoFiles, type SfmOptions } from "./sfm";
import { extractSharpFramesFromVideo, type VideoExtractOptions } from "./video";
import { DEVICE_PROFILES, unsupportedReason } from "./profile";
import type { PipelineListener } from "./pipeline";
import type { SplatCloud } from "./viewer/types";

export * from "./types";
export * from "./video";
export * from "./opfs";
export * from "./profile";
export * from "./pipeline";
export * from "./formats/types";
export * from "./projects/types";
export * from "./resources/types";
export * from "./viewer/types";
export { reconstructFromPhotoFiles, type SfmOptions } from "./sfm";

/** Long side of the training photos when the caller does not choose one. */
const DEFAULT_MAX_DIM = DEVICE_PROFILES.balanced.trainMaxDim;

let splatWasmReady: Promise<void> | null = null;

export async function ensureWasmInitialized(): Promise<void> {
  if (!splatWasmReady) {
    splatWasmReady = initSplatWasm().then(() => undefined);
  }
  await splatWasmReady;
}

export async function initWebGpu(): Promise<AdapterSummary> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    throw new Error(
      "WebGPU is not available in this browser. Use Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled."
    );
  }
  // Without a graphics adapter the WASM start-up stops for good instead of failing, so ask first.
  const gpu = navigator.gpu as { requestAdapter(): Promise<unknown> };
  if (!(await gpu.requestAdapter())) {
    throw new Error(
      "This browser found no graphics card that it can use. Turn on hardware acceleration in the browser settings, or update the graphics driver."
    );
  }
  await ensureWasmInitialized();
  const adapter = (await wasmInitWebGpu()) as AdapterSummary;
  const reason = unsupportedReason(adapter);
  if (reason) throw new Error(reason);
  return adapter;
}

export async function runSmokeTest(): Promise<void> {
  await ensureWasmInitialized();
  await wasmRunSmokeTest();
}

export interface PhotoPipelineOptions {
  /** Long edge of the training photos. */
  maxDim?: number;
  trainConfig?: TrainConfig;
  /** How the cameras are placed, e.g. where the LoMa models are. */
  sfm?: Pick<SfmOptions, "lomaModelUrl" | "photoMaxDim">;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  /** What each step finds: features, pairs, cameras and points. */
  onEvents?: PipelineListener;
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
      options?.maxDim ?? DEFAULT_MAX_DIM,
      cfg,
      sfm.maskNames ?? [],
      sfm.maskBlobs ?? []
    );
    return new GaussianTrainer(inner);
  }

  /** Photos to a trainer that is ready to step: places the cameras, then uploads everything. */
  static async createFromPhotos(
    files: FileList | File[],
    options: PhotoPipelineOptions = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const { maxDim, trainConfig, signal, onProgress, onEvents, sfm: sfmOptions } = options;
    const sfm = await reconstructFromPhotoFiles(files, {
      photoMaxDim: Math.max(1920, maxDim ?? 0),
      ...sfmOptions,
      signal,
      onEvents,
      onProgress: (stage, p) => onProgress?.(stage, p * 0.98),
    });
    onProgress?.("Uploading photos and points to the GPU…", 0.98);
    const trainer = await GaussianTrainer.createFromSfm(sfm, { maxDim, config: trainConfig });
    onProgress?.("Ready to train", 1);
    return { trainer, sfm };
  }

  /** A video to a trainer: takes sharp photos from the clip, then goes on as with photos. */
  static async createFromVideo(
    videoFile: File,
    options: PhotoPipelineOptions & { video?: Omit<VideoExtractOptions, "signal" | "onProgress"> } = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const { video, signal, onProgress } = options;
    const share = 0.06;
    const { files } = await extractSharpFramesFromVideo(videoFile, {
      ...video,
      signal,
      onProgress: (stage, p) => onProgress?.(stage, p * share),
    });
    return GaussianTrainer.createFromPhotos(files, {
      ...options,
      onProgress: (stage, p) => onProgress?.(stage, share + p * (1 - share)),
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
    const path = (f: File) => (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
    const masks = list.filter((f) => imageExt.test(f.name) && path(f).includes("/masks/"));
    const imgFiles = list.filter((f) => imageExt.test(f.name) && !path(f).includes("/masks/"));
    if (imgFiles.length === 0) {
      throw new Error("No JPG/PNG/WebP images found in the selected folder.");
    }

    const [camBuf, imgBuf, ptsBuf] = await Promise.all([
      cameras.file.arrayBuffer(),
      images.file.arrayBuffer(),
      points3d.file.arrayBuffer(),
    ]);

    // COLMAP names photos relative to the images folder, and masks follow the same names.
    const read = async (files: File[], folder: string) => {
      const names: string[] = [];
      const blobs: Uint8Array[] = [];
      for (const file of files) {
        const parts = path(file).split(folder);
        names.push(parts.length > 1 ? parts[parts.length - 1] : file.name);
        blobs.push(new Uint8Array(await file.arrayBuffer()));
      }
      return { names, blobs };
    };
    const photos = await read(imgFiles, "/images/");
    const masked = await read(masks, "/masks/");

    const cfg = options?.config ? JSON.stringify(options.config) : undefined;
    const inner = await WasmWebTrainer.createFromColmap(
      new Uint8Array(camBuf),
      cameras.isText,
      new Uint8Array(imgBuf),
      images.isText,
      new Uint8Array(ptsBuf),
      points3d.isText,
      photos.names,
      photos.blobs,
      options?.maxDim ?? DEFAULT_MAX_DIM,
      cfg,
      masked.names,
      masked.blobs
    );
    return new GaussianTrainer(inner);
  }

  /** The options this run trains with, and where they differ from the settings. */
  plan(): TrainPlan {
    return this.inner.plan() as TrainPlan;
  }

  /** The step this run ends at; earlier than planned once growth has saturated. */
  get totalSteps(): number {
    return this.inner.totalSteps();
  }

  /** Score the photos kept out of training by `advanced.holdout_every`. */
  async evaluate(): Promise<Evaluation> {
    return (await this.inner.evaluate()) as Evaluation;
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

  /** The splats as they are now, packed for a `SceneViewer`; far cheaper than `exportPly`. */
  async splatCloud(): Promise<SplatCloud | null> {
    // `splatCloud` joins the WASM package with the 3D viewer.
    const inner = this.inner as WasmWebTrainer & { splatCloud?: () => Promise<Uint8Array> };
    const data = await inner.splatCloud?.();
    return data ? { count: data.length / 32, step: this.stepCount, data } : null;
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

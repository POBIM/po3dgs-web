import initWasm, {
  initWebGpu as wasmInitWebGpu,
  runSmokeTest as wasmRunSmokeTest,
  WebTrainer as WasmWebTrainer,
} from "../pkg/splat_wasm.js";

export interface AdapterSummary {
  name: string;
  backend: string;
  device_type: string;
  driver: string;
  max_buffer_size: number;
  max_storage_buffer_binding_size: number;
}

export interface TrainConfig {
  total_steps?: number;
  max_splats?: number;
  sh_degree?: number;
  lr_mean?: number;
  lr_mean_end?: number;
  lr_rotation?: number;
  lr_scale?: number;
  lr_sh?: number;
  lr_opacity?: number;
  ssim_weight?: number;
  refine_every?: number;
  seed?: number;
}

export interface StepStats {
  step: number;
  loss: number;
  num_splats: number;
  view_index: number;
  step_ms: number;
}

let wasmReady: Promise<void> | null = null;

export async function ensureWasmInitialized(): Promise<void> {
  if (!wasmReady) {
    wasmReady = initWasm().then(() => undefined);
  }
  await wasmReady;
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

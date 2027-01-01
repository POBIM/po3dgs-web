// SPDX-License-Identifier: MIT
import { prepareLenses, preparePanoramas, type LensOptions, type PanoramaOptions } from "../cameras";
import { webGlCardName } from "../gpu-choice";
import type { PipelineListener } from "../pipeline";
import { DEVICE_PROFILES, unsupportedReason } from "../profile";
import { HANDHELD } from "../resources/device";
import { PHOTO_MEMORY, pictureRoom } from "../resources/room";
import { reconstructFromLenses, reconstructFromPanoramas, reconstructFromPhotoFiles, type SfmOptions } from "../sfm";
import type { AdapterSummary, Evaluation, ImageFile, SfmReconstruction, StepStats, TrainConfig, TrainPlan } from "../types";
import { extractSharpFramesFromVideo, type Sampling, type VideoExtractOptions } from "../video";
import type { SplatCloud } from "../viewer/types";
import type { Model, ModelFile } from "./engine";
import { borrowLink, prepareLink, takeLink, type TrainerLink } from "./link";

/** Long side of the training photos when the caller does not choose one. */
const DEFAULT_MAX_DIM = DEVICE_PROFILES.balanced.trainMaxDim;

/** Load the trainer ahead of its first use. */
export async function ensureWasmInitialized(): Promise<void> {
  await prepareLink();
}

export async function initWebGpu(): Promise<AdapterSummary> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    throw new Error(
      "WebGPU is not available in this browser. Use Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled."
    );
  }
  // Without a graphics adapter the WASM start-up stops for good instead of failing, so ask first.
  const gpu = navigator.gpu as { requestAdapter(options: { powerPreference: string }): Promise<{ info?: { vendor: string; architecture: string } } | null> };
  const found = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!found) {
    throw new Error(
      "This browser found no graphics card that it can use. Turn on hardware acceleration in the browser settings, or update the graphics driver."
    );
  }
  const adapter = await borrowLink((link) => link.call("adapter", []));
  const reason = unsupportedReason(adapter);
  if (reason) throw new Error(reason);
  if (adapter.name) return adapter;
  // WebGPU keeps the name of the graphics card to itself and tells its maker and family only.
  const name = webGlCardName(found.info?.vendor) ?? [found.info?.vendor, found.info?.architecture].filter(Boolean).join(" ");
  return { ...adapter, name: name && name[0].toUpperCase() + name.slice(1) };
}

export async function runSmokeTest(): Promise<void> {
  await borrowLink((link) => link.call("smokeTest", []));
}

export interface TrainerOptions {
  /** Long edge of the training photos. */
  maxDim?: number;
  config?: TrainConfig;
  /** Memory for the decoded photos in bytes (default 2 GB); the rest waits in the browser's storage. */
  photoMemory?: number;
  /** Stops the photos from being loaded. */
  signal?: AbortSignal;
  /** Tells how many photos are loaded. */
  onPhoto?: (done: number, total: number) => void;
}

export interface PhotoPipelineOptions {
  /** Long edge of the training photos. */
  maxDim?: number;
  trainConfig?: TrainConfig;
  /** Memory for the decoded photos in bytes (default 2 GB); the rest waits in the browser's storage. */
  photoMemory?: number;
  /** How the cameras are placed, e.g. where the LoMa models are. */
  sfm?: Pick<SfmOptions, "lomaModelUrl" | "bloodSiftUrl" | "photoMaxDim" | "denseFeatures" | "masks" | "depth" | "focal35mm" | "fieldOfView">;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  /** What each step finds: features, pairs, cameras and points. */
  onEvents?: PipelineListener;
  /** Tells, before photos are taken from a video, how many there will be. */
  onSampling?: (sampling: Sampling) => void;
}

type CaptureSettings<T> = Omit<T, "maxDim" | "roomBytes" | "signal" | "onProgress" | "onEvents" | "onSampling">;

/** The least long edge of the pictures of a 360 degree capture: the cameras are placed with them too. */
const CAPTURE_MIN_DIM = HANDHELD ? 1024 : 1280;

/** The options for taking the pictures, which is `share` of the whole, and those for all that follows. */
async function inTwoParts(options: PhotoPipelineOptions, share: number) {
  const { maxDim = DEFAULT_MAX_DIM, photoMemory = PHOTO_MEMORY, signal, onProgress, onEvents, onSampling } = options;
  const roomBytes = pictureRoom(photoMemory, await borrowLink((link) => link.call("photoStorage", [])));
  return [
    { maxDim: Math.max(CAPTURE_MIN_DIM, maxDim), roomBytes, signal, onEvents, onSampling, onProgress: (stage: string, p: number) => onProgress?.(stage, p * share) },
    { ...options, onProgress: (stage: string, p: number) => onProgress?.(stage, share + p * (1 - share)) },
  ] as const;
}

/** What the user should know of a video in the result, next to what the cameras had to say. */
function withDropped<T extends { sfm: SfmReconstruction }>(made: T, dropped: number): T {
  if (dropped) made.sfm.stats.warnings.unshift(`${dropped} blurred photos of the video were left out.`);
  return made;
}

export interface TrainRunOptions {
  /** Steps to train; without it, to the end of the run. */
  steps?: number;
  /** Ends the training after the step it is at; `train` then resolves as usual. */
  signal?: AbortSignal;
  /** The steps since the last call, about ten times a second. */
  onSteps?: (steps: StepStats[]) => void;
}

const configJson = (config?: TrainConfig) => (config ? JSON.stringify(config) : undefined);

/**
 * A model and its training. The work happens in a worker, so the page stays smooth; browsers whose
 * workers have no WebGPU train on the page. Calls may overlap: they run one after the other.
 */
export class GaussianTrainer {
  private readonly link: TrainerLink;
  /** What the trainer last said about itself, for the properties that answer at once. */
  private readonly model: Model;
  private photo: { view: number; rgba: Promise<Uint8Array> } | null = null;
  private training: Promise<unknown> = Promise.resolve();

  private constructor(link: TrainerLink, model: Model) {
    this.link = link;
    this.model = model;
  }

  private static async create(
    make: (link: TrainerLink) => Promise<Model>,
    { signal, onPhoto }: Pick<TrainerOptions, "signal" | "onPhoto"> = {}
  ): Promise<GaussianTrainer> {
    signal?.throwIfAborted();
    const link = await takeLink();
    const abort = () => link.close(signal?.reason);
    if (signal?.aborted) abort();
    signal?.addEventListener("abort", abort);
    link.onPhoto = onPhoto ?? null;
    try {
      return new GaussianTrainer(link, await make(link));
    } catch (err) {
      link.close();
      throw err;
    } finally {
      link.onPhoto = null;
      signal?.removeEventListener("abort", abort);
    }
  }

  static async createSynthetic(options?: {
    numViews?: number;
    width?: number;
    height?: number;
    config?: TrainConfig;
  }): Promise<GaussianTrainer> {
    const { numViews = 16, width = 256, height = 256, config } = options ?? {};
    return GaussianTrainer.create((link) => link.call("createSynthetic", [numViews, width, height, configJson(config)]));
  }

  static async createFromSfm(sfm: SfmReconstruction, options: TrainerOptions = {}): Promise<GaussianTrainer> {
    const { maxDim = DEFAULT_MAX_DIM, config, photoMemory = PHOTO_MEMORY } = options;
    return GaussianTrainer.create(async (link) => {
      // A blob is only a reference, and the trainer reads it when it needs it. Of bytes it gets a copy,
      // one photo at a time, as they stay with the caller.
      const add = async (kind: "photo" | "mask", names: string[], blobs: ImageFile[]) => {
        for (const [i, name] of names.entries()) {
          const picture = blobs[i];
          if (picture instanceof Blob) await link.call("addFile", [kind, name, picture]);
          else {
            const bytes = picture.slice();
            await link.call("addFile", [kind, name, bytes], [bytes.buffer]);
          }
        }
      };
      await add("photo", sfm.imageNames, sfm.imageBlobs);
      await add("mask", sfm.maskNames ?? [], sfm.maskBlobs ?? []);
      const file = (data: Uint8Array): ModelFile => ({ data, isText: false });
      return link.call("createFromColmap", [
        file(sfm.camerasBin),
        file(sfm.imagesBin),
        file(sfm.points3dBin),
        maxDim,
        photoMemory,
        configJson(config),
      ]);
    }, options);
  }

  /** Photos to a trainer that is ready to step: places the cameras, then uploads everything. */
  static async createFromPhotos(
    files: FileList | File[],
    options: PhotoPipelineOptions = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    return GaussianTrainer.createFromCameras((sfm) => reconstructFromPhotoFiles(files, sfm), options);
  }

  /** Places the cameras with `place`, then uploads everything. */
  private static async createFromCameras(
    place: (options: SfmOptions) => Promise<SfmReconstruction>,
    { maxDim, trainConfig, photoMemory, signal, onProgress, onEvents, sfm: sfmOptions }: PhotoPipelineOptions
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const sfm = await place({
      photoMaxDim: Math.max(HANDHELD ? CAPTURE_MIN_DIM : 1920, maxDim ?? 0),
      ...sfmOptions,
      signal,
      onEvents,
      onProgress: (stage, p) => onProgress?.(stage, p * 0.95),
    });
    onProgress?.("Loading the photos…", 0.95);
    const trainer = await GaussianTrainer.createFromSfm(sfm, {
      maxDim,
      config: trainConfig,
      photoMemory,
      signal,
      onPhoto: (done, total) => {
        onProgress?.(`Loading photo ${done}/${total}…`, 0.95 + (0.05 * done) / total);
        onEvents?.([{ type: "loading", what: "photos", done, total }]);
      },
    });
    onProgress?.("Ready to train", 1);
    return { trainer, sfm };
  }

  /** A video to a trainer: takes photos from the clip, then goes on as with photos. */
  static async createFromVideo(
    videoFile: File,
    options: PhotoPipelineOptions & { video?: Omit<VideoExtractOptions, "signal" | "onProgress" | "onEvents" | "onSampling"> } = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const { video, signal, onProgress, onEvents, onSampling } = options;
    const share = 0.06;
    const { files, dropped } = await extractSharpFramesFromVideo(videoFile, {
      ...video,
      signal,
      onEvents,
      onSampling,
      onProgress: (stage, p) => onProgress?.(stage, p * share),
    });
    const made = await GaussianTrainer.createFromPhotos(files, {
      ...options,
      onProgress: (stage, p) => onProgress?.(stage, share + p * (1 - share)),
    });
    return withDropped(made, dropped);
  }

  /** A stitched 360 degree video, or panoramas (2:1), to a trainer. */
  static async createFromPanoramas(
    source: File | File[],
    options: PhotoPipelineOptions & { capture?: CaptureSettings<PanoramaOptions> } = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const [taking, placing] = await inTwoParts(options, 0.15);
    const capture = await preparePanoramas(source, { ...options.capture, ...taking });
    return withDropped(await GaussianTrainer.createFromCameras((sfm) => reconstructFromPanoramas(capture, sfm), placing), capture.dropped);
  }

  /** The .osv file of a DJI Osmo 360 or the .insv files of an Insta360, with both fisheye lenses, to a trainer. */
  static async createFromLenses(
    source: File | readonly File[],
    options: PhotoPipelineOptions & { capture?: CaptureSettings<LensOptions> } = {}
  ): Promise<{ trainer: GaussianTrainer; sfm: SfmReconstruction }> {
    const [taking, placing] = await inTwoParts(options, 0.3);
    const capture = await prepareLenses(source, { ...options.capture, ...taking });
    return withDropped(await GaussianTrainer.createFromCameras((sfm) => reconstructFromLenses(capture, sfm), placing), capture.dropped);
  }

  static async createFromColmapFiles(files: FileList | File[], options: TrainerOptions = {}): Promise<GaussianTrainer> {
    const { maxDim = DEFAULT_MAX_DIM, config, photoMemory = PHOTO_MEMORY } = options;
    const list = Array.from(files);

    const findColmap = (stem: string): ModelFile | null => {
      const named = (name: string) => list.find((f) => f.name.toLowerCase() === name);
      const bin = named(`${stem}.bin`);
      const data = bin ?? named(`${stem}.txt`);
      return data ? { data, isText: !bin } : null;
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

    return GaussianTrainer.create(async (link) => {
      // COLMAP names photos relative to the images folder, and masks follow the same names.
      const add = (kind: "photo" | "mask", files: File[], folder: string) =>
        Promise.all(
          files.map((file) => {
            const parts = path(file).split(folder);
            return link.call("addFile", [kind, parts.length > 1 ? parts[parts.length - 1] : file.name, file]);
          })
        );
      await add("photo", imgFiles, "/images/");
      await add("mask", masks, "/masks/");
      return link.call("createFromColmap", [cameras, images, points3d, maxDim, photoMemory, configJson(config)]);
    }, options);
  }

  /** The options this run trains with, and where they differ from the settings. */
  plan(): TrainPlan {
    return this.model.plan;
  }

  /** The step this run ends at; earlier than planned once growth has saturated. */
  get totalSteps(): number {
    return this.model.total;
  }

  /** Score the photos kept out of training by `advanced.holdout_every`. */
  evaluate(): Promise<Evaluation> {
    return this.link.call("evaluate", []);
  }

  get numViews(): number {
    return this.model.views.length;
  }

  get numSplats(): number {
    return this.model.splats;
  }

  get stepCount(): number {
    return this.model.step;
  }

  viewSize(viewIndex: number): { width: number; height: number } {
    const size = this.model.views[viewIndex];
    if (!size) throw new Error(`Invalid view index ${viewIndex}`);
    return { ...size };
  }

  /**
   * The photo of a view as training sees it. The photos are in the trainer's thread, so they take a
   * moment. Do not change the bytes: the last photo is kept for the next call.
   */
  viewGroundTruthRgba(viewIndex: number): Promise<Uint8Array> {
    if (this.photo?.view !== viewIndex) {
      const photo = { view: viewIndex, rgba: this.link.call("photo", [viewIndex]) };
      this.photo = photo;
      photo.rgba.catch(() => {
        if (this.photo === photo) this.photo = null;
      });
    }
    return this.photo!.rgba;
  }

  private took(stats: StepStats): void {
    this.model.step = stats.step;
    this.model.total = stats.total;
    this.model.splats = stats.num_splats;
  }

  async step(): Promise<StepStats> {
    const stats = await this.link.call("step", []);
    this.took(stats);
    return stats;
  }

  /**
   * Train many steps without asking for each: the trainer never waits for the page, and the page
   * hears of the steps in batches. Previews and exports meanwhile run between two steps.
   */
  train({ steps = Infinity, signal, onSteps }: TrainRunOptions = {}): Promise<void> {
    const run = this.training.then(async () => {
      if (signal?.aborted) return;
      const stop = () => void this.link.call("stop", []).catch(() => undefined);
      signal?.addEventListener("abort", stop, { once: true });
      this.link.onSteps = (batch) => {
        this.took(batch[batch.length - 1]);
        onSteps?.(batch);
      };
      try {
        await this.link.call("train", [steps]);
      } finally {
        this.link.onSteps = null;
        signal?.removeEventListener("abort", stop);
      }
    });
    this.training = run.catch(() => undefined);
    return run;
  }

  renderViewRgba(viewIndex: number): Promise<Uint8Array> {
    return this.link.call("renderView", [viewIndex]);
  }

  renderOrbitRgba(yaw: number, pitch: number, radiusScale: number, width: number, height: number): Promise<Uint8Array> {
    return this.link.call("renderOrbit", [yaw, pitch, radiusScale, width, height]);
  }

  /** The splats as they are now, packed for a `SceneViewer`; far cheaper than `exportPly`. */
  splatCloud(): Promise<SplatCloud | null> {
    return this.link.call("splatCloud", []);
  }

  exportPly(): Promise<Uint8Array> {
    return this.link.call("exportPly", []);
  }

  dispose(): void {
    this.photo = null;
    this.link.close();
  }
}

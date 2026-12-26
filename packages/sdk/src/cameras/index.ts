// SPDX-License-Identifier: MIT
import type { LensRequest, LensResult } from "./lenses.worker";
import type { PanoramaRequest, PanoramaResult } from "./panoramas.worker";
import { workerName } from "../resources/names";
import { PHOTO_MEMORY } from "../resources/room";
import type { Sampling } from "../video/select";
import type { PipelineListener } from "../pipeline";
import { reportTaking } from "../video/taking";
import type { LensModel } from "./insta360";
import { DEFAULT_VIEWS, type ViewPlan, type ViewSettings } from "./layout";
import { lensName, momentsOf } from "./lenses";
import { CameraInputError, type CameraProblem } from "./problems";

export { recognizePhotos, recognizeVideo, type CameraKind, type Recognized } from "./detect";
export { CameraInputError, type CameraProblem } from "./problems";
export type { LensModel } from "./insta360";
export { previewVideo } from "./preview";
export { isInsv, lensPair } from "./sources";
export { DEFAULT_VIEWS, planPanoramas, planViews, viewCount, viewName, type PanoramaBudget, type ViewAspect, type ViewLayout, type ViewPlan, type ViewSettings } from "./layout";

interface CaptureOptions {
  /** Longest edge of a training picture in pixels (default 1920). */
  maxDim?: number;
  /**
   * Room for the decoded pictures in training (default 2 GB); with too little of it there are
   * smaller and fewer pictures. `GaussianTrainer` counts the free storage in.
   */
  roomBytes?: number;
  /**
   * Moments compared for sharpness per one that is taken (default 1: none, moments are evenly spread).
   * Comparing leaves blurred ones out, but takes several times longer.
   */
  candidates?: number;
  /** JPEG quality 0..1 (default 0.95). */
  jpegQuality?: number;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  /** The step `frames` and its newest pictures. */
  onEvents?: PipelineListener;
  /** Tells, before the pictures are taken from a video, how many there will be. */
  onSampling?: (sampling: Sampling) => void;
}

export interface PanoramaOptions extends CaptureOptions {
  /** How each panorama is cut into training views; the desktop's six by default. */
  views?: Partial<ViewSettings>;
  /** Most panoramas; long videos are sampled more sparsely (default 600). */
  maxPanoramas?: number;
  /** Panoramas per second of video (default 3). */
  fps?: number;
}

export interface LensOptions extends CaptureOptions {
  /** Most photos, those of both lenses together; long videos are sampled more sparsely (default 600). */
  maxPhotos?: number;
  /** Moments per second of video (default 1, as in the desktop app). */
  fps?: number;
}

/** A 360 degree capture, ready for `reconstructFromPanoramas`. */
export interface PanoramaCapture {
  /** The whole panoramas in capture order, at the size that features are looked for. */
  photos: File[];
  /** Where each comes from: its time in the video in seconds, or the number of the photo file. */
  sources: number[];
  /** The training views of each. */
  views: Blob[][];
  plan: ViewPlan;
  /** Size of the panoramas in the source. */
  width: number;
  height: number;
  /** Of a video. */
  durationSec: number | null;
  /** Blurred panoramas that were left out. */
  dropped: number;
}

/** A capture of a camera with two fisheye lenses, ready for `reconstructFromLenses`. */
export interface LensCapture {
  /** All frames of the front lens in capture order, then those of the back lens. */
  photos: File[];
  /** Time of every moment in the video, in seconds. */
  sources: number[];
  /** White where a lens sees something; the same for every frame. */
  mask: Blob;
  /** Edge of the square frames, and of those in the file. */
  size: number;
  lensSize: number;
  /** Radius of what the lenses see, as a share of the frame, and how they see where the file tells it. */
  radius: number;
  models: [LensModel, LensModel] | null;
  durationSec: number;
  /** Blurred photos that were left out, of both lenses together. */
  dropped: number;
}

type WorkerAnswer<T> = { type: "sampling"; sampling: Sampling } | { type: "progress"; done: number; total: number; picture: Blob } | { type: "result"; result: T } | { type: "error"; message: string; code?: CameraProblem };

function runWorker<T>(worker: Worker, request: PanoramaRequest | LensRequest, stage: string, { signal, onProgress, onEvents, onSampling }: CaptureOptions): Promise<T> {
  const taking = reportTaking(onEvents);
  return new Promise((resolve, reject) => {
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      worker.terminate();
      act();
    };
    const abort = () => settle(() => reject(signal?.reason));
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (err) => settle(() => reject(new Error(err.message || "The video worker stopped")));
    worker.onmessage = ({ data }: MessageEvent<WorkerAnswer<T>>) => {
      if (data.type === "progress") {
        onProgress?.(`${stage} ${data.done}/${data.total}…`, data.done / data.total);
        taking.taken(data.done, data.total, data.picture);
      }
      else if (data.type === "sampling") onSampling?.(data.sampling);
      else if (data.type === "result") {
        taking.end();
        settle(() => resolve(data.result));
      }
      else settle(() => reject(data.code ? new CameraInputError(data.code, data.message) : new Error(data.message)));
    };
    worker.postMessage(request);
  });
}

const settings = (options: CaptureOptions & { fps?: number }, fps: number) => ({
  budget: { maxSize: options.maxDim ?? 1920, bytes: options.roomBytes ?? PHOTO_MEMORY },
  fps: Math.min(Math.max(options.fps ?? fps, 0.1), 30),
  candidates: Math.min(Math.max(Math.round(options.candidates ?? 1), 1), 50),
  jpegQuality: Math.min(Math.max(options.jpegQuality ?? 0.95, 0.5), 1),
});

/**
 * Takes panoramas from a 360 degree video, or photos (2:1, all of one size), and cuts them into flat
 * views for training. Throws a `CameraInputError` when the input is not 360.
 */
export async function preparePanoramas(source: File | File[], options: PanoramaOptions = {}): Promise<PanoramaCapture> {
  const { signal, onProgress } = options;
  signal?.throwIfAborted();
  const video = !Array.isArray(source);
  const files = video ? [source] : [...source].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!video && files.length < 3) throw new Error("Choose at least 3 panoramas that overlap.");
  onProgress?.(video ? "Reading the video…" : "Reading the photos…", 0);
  const { panoramas, plan, width, height, durationSec, dropped } = await runWorker<PanoramaResult>(
    new Worker(new URL("./panoramas.worker.ts", import.meta.url), { type: "module", name: workerName("video") }),
    {
      files,
      video,
      views: { ...DEFAULT_VIEWS, ...options.views },
      maxPanoramas: Math.max(3, Math.round(options.maxPanoramas ?? 600)),
      ...settings(options, 3),
    },
    "Cutting panoramas into views",
    options
  );
  if (panoramas.length < 3) throw new Error("The video is too short to build a model from.");
  const name = (source: number, i: number) => (video ? `frame_${String(i + 1).padStart(4, "0")}.jpg` : files[source].name.replace(/\.[^.]*$/, ".jpg"));
  return {
    photos: panoramas.map((p, i) => new File([p.small], name(p.source, i), { type: "image/jpeg" })),
    sources: panoramas.map((p) => p.source),
    views: panoramas.map((p) => p.views),
    plan,
    width,
    height,
    durationSec,
    dropped,
  };
}

/**
 * Takes frames of both lenses from the .osv file of a DJI Osmo 360 or the .insv file of an Insta360 (or
 * its two files, one for each lens), always two of one moment. Throws a `CameraInputError` when there
 * are no two lenses.
 */
export async function prepareLenses(source: File | readonly File[], options: LensOptions = {}): Promise<LensCapture> {
  options.signal?.throwIfAborted();
  options.onProgress?.("Reading the video…", 0);
  const { moments, ...about } = await runWorker<LensResult>(
    new Worker(new URL("./lenses.worker.ts", import.meta.url), { type: "module", name: workerName("video") }),
    { files: source instanceof File ? [source] : [...source], maxMoments: momentsOf(options.maxPhotos ?? 600), ...settings(options, 1) },
    "Taking pictures of both lenses",
    options
  );
  if (moments.length < 6) throw new Error("The video is too short to build a model from.");
  return {
    photos: ([0, 1] as const).flatMap((lens) => moments.map(({ frames }, i) => new File([frames[lens]], lensName(lens, i), { type: "image/jpeg" }))),
    sources: moments.map(({ time }) => time),
    mask: about.mask,
    size: about.size,
    lensSize: about.lensSize,
    radius: about.radius,
    models: about.models,
    durationSec: about.durationSec,
    dropped: 2 * about.dropped,
  };
}

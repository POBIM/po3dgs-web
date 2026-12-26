// SPDX-License-Identifier: MIT
import type { ExtractRequest, ExtractResponse } from "./extract.worker";
import { extractBySeeking } from "./seek";
import type { Sampling } from "./select";
import { reportTaking } from "./taking";
import type { PipelineListener } from "../pipeline";
import { workerName } from "../resources/names";

export type { Sampling } from "./select";

export interface VideoExtractOptions {
  /** Photos per second of video (default 3, like the desktop app). */
  fps?: number;
  /** Most photos to take; longer clips are sampled more sparsely (default 600). */
  maxFrames?: number;
  /** Downscale the longest edge to at most this many pixels (default 1920). */
  maxDim?: number;
  /**
   * Frames compared for sharpness per photo (default 1: none, photos are evenly spread). Comparing
   * leaves blurred photos out, but takes several times longer.
   */
  candidates?: number;
  /** JPEG quality 0..1 (default 0.95). */
  jpegQuality?: number;
  /** Optional abort signal to cancel extraction cleanly. */
  signal?: AbortSignal;
  /** Progress callback `(stage, 0..1)`. */
  onProgress?: (stage: string, progress: number) => void;
  /** The step `frames` and its newest photos. */
  onEvents?: PipelineListener;
  /** Tells, before the photos are taken, how many there will be. */
  onSampling?: (sampling: Sampling) => void;
}

export interface ExtractedVideoResult {
  files: File[];
  durationSec: number;
  width: number;
  height: number;
  /** Blurred photos that were left out. */
  dropped: number;
}

type Extracted = Omit<Extract<ExtractResponse, { type: "result" }>, "type">;

/** Null when WebCodecs cannot take the file. */
function extractInWorker(
  req: ExtractRequest,
  onPhoto: (done: number, total: number, picture: Blob) => void,
  { signal, onSampling }: VideoExtractOptions
): Promise<Extracted | null> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./extract.worker.ts", import.meta.url), { type: "module", name: workerName("video") });
    const abort = () => settle(() => reject(signal?.reason));
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      worker.terminate();
      act();
    };
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (err) => settle(() => reject(new Error(err.message || "The video worker stopped")));
    worker.onmessage = ({ data }: MessageEvent<ExtractResponse>) => {
      if (data.type === "progress") onPhoto(data.photos, data.slots, data.picture);
      else if (data.type === "sampling") onSampling?.(data.sampling);
      else if (data.type === "result") settle(() => resolve(data));
      else if (data.type === "unsupported") settle(() => resolve(null));
      else settle(() => reject(new Error(data.message)));
    };
    worker.postMessage(req);
  });
}

/**
 * Take evenly spread photos from a video, all inside the browser: `fps` photos a second. With
 * `candidates` each is the sharpest of the frames around it.
 */
export async function extractSharpFramesFromVideo(
  videoFile: File,
  options: VideoExtractOptions = {}
): Promise<ExtractedVideoResult> {
  const { signal, onProgress } = options;
  signal?.throwIfAborted();
  const req: ExtractRequest = {
    file: videoFile,
    fps: Math.min(Math.max(options.fps ?? 3, 0.1), 30),
    maxFrames: Math.max(4, Math.round(options.maxFrames ?? 600)),
    maxDim: Math.max(256, options.maxDim ?? 1920),
    candidates: Math.min(Math.max(Math.round(options.candidates ?? 1), 1), 50),
    jpegQuality: Math.min(Math.max(options.jpegQuality ?? 0.95, 0.5), 1),
  };
  const taking = reportTaking(options.onEvents);
  const onPhoto = (done: number, total: number, picture: Blob) => {
    onProgress?.(`Taking photos from the video ${done}/${total}…`, done / total);
    taking.taken(done, total, picture);
  };
  onProgress?.("Reading the video…", 0);

  const { photos, durationSec, width, height, dropped } =
    (await extractInWorker(req, onPhoto, options)) ?? (await extractBySeeking(req, onPhoto, signal, options.onSampling));
  taking.end();
  if (photos.length < 2) throw new Error("The video is too short to build a model from.");
  const files = photos.map(
    (photo, i) => new File([photo], `frame_${String(i + 1).padStart(4, "0")}.jpg`, { type: "image/jpeg" })
  );
  return { files, durationSec, width, height, dropped };
}

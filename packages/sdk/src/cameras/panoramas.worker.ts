// SPDX-License-Identifier: MIT
/**
 * Panoramas from a 360 degree video or from photos, cut into views for training. The full size
 * picture lives on the GPU only.
 */
import "../resources/probe";
import { ANALYSIS_WIDTH, NOT_SCORED, SlotPicker, decodingRuns, keepSharp, laplacianVariance, planSampling, samplingOf, type Picked, type Sampling } from "../video/select";
import { readContainer } from "./container";
import { decodeTrack, decoderFor, trackDuration } from "./decode";
import { checkPanoramas } from "./detect";
import { planPanoramas, type PanoramaBudget, type ViewPlan, type ViewSettings } from "./layout";
import { CameraInputError, type CameraProblem } from "./problems";
import { PanoramaProjector, type ProjectedPanorama } from "./projector";

export interface PanoramaRequest {
  /** One video, or photos in capture order. */
  files: File[];
  video: boolean;
  views: ViewSettings;
  budget: PanoramaBudget;
  /** Panoramas a second, the frames compared for each, and the most panoramas to make. */
  fps: number;
  candidates: number;
  maxPanoramas: number;
  jpegQuality: number;
}

export interface PanoramaResult {
  plan: ViewPlan;
  /** For a photo: which of the files. For a video: the time in seconds. */
  panoramas: (ProjectedPanorama & { source: number })[];
  width: number;
  height: number;
  durationSec: number | null;
  /** Blurred panoramas that were left out. */
  dropped: number;
}

export type PanoramaResponse =
  | { type: "sampling"; sampling: Sampling }
  | { type: "progress"; done: number; total: number; picture: Blob }
  | { type: "result"; result: PanoramaResult }
  | { type: "error"; message: string; code?: CameraProblem };

const post = (message: PanoramaResponse) => self.postMessage(message);

async function fromVideo(req: PanoramaRequest): Promise<PanoramaResult> {
  const [file] = req.files;
  const video = (await readContainer(file))?.tracks[0];
  if (!video) throw new Error("This video is not an MP4 or MOV that can be read here.");
  const { width, height } = video;
  checkPanoramas([{ name: file.name, width, height }]);
  const config = await decoderFor(video);
  if (!config) throw new Error(`This browser cannot decode ${width}x${height} video in ${video.codec}. Export it as H.265 or at 5.7K, or use another browser.`);

  const durationSec = trackDuration(video);
  const wanted = planSampling(durationSec, req.fps, req.candidates, req.maxPanoramas).slots;
  const { views: plan, panoramas } = planPanoramas(width, wanted, req.views, req.budget);
  const sampling = planSampling(durationSec, req.fps, req.candidates, panoramas);
  post({ type: "sampling", sampling: samplingOf(durationSec, req.fps, wanted, panoramas) });
  const projector = await PanoramaProjector.open(width, height, plan);
  const analysis = new OffscreenCanvas(ANALYSIS_WIDTH, ANALYSIS_WIDTH / 2).getContext("2d", { willReadFrequently: true, alpha: false });
  if (!analysis) throw new Error("2D canvas context unavailable");
  analysis.imageSmoothingQuality = "medium";

  const sharpness = (frame: VideoFrame) => {
    const { width: w, height: h } = analysis.canvas;
    analysis.drawImage(frame, 0, 0, w, h);
    return laplacianVariance(analysis.getImageData(0, 0, w, h).data, w, h);
  };

  const made: Picked<ProjectedPanorama>[] = [];
  const picker = new SlotPicker<VideoFrame>(sampling, (frame) => frame.close());
  let writing: Promise<void> | null = null;
  // One panorama is cut while the next is looked for; with a second one waiting, decoding pauses.
  let waiting = 0;
  const write = (picked: Picked<VideoFrame> | null) => {
    if (!picked) return;
    waiting++;
    const task = (writing ?? Promise.resolve()).then(async () => {
      try {
        const done = projector.project(picked.item, req.jpegQuality);
        picked.item.close();
        made.push({ ...picked, item: await done });
      } finally {
        picked.item.close();
        waiting--;
      }
      post({ type: "progress", done: made.length, total: sampling.slots, picture: made[made.length - 1].item.small });
    });
    task.catch(() => undefined);
    writing = task;
  };
  try {
    await decodeTrack(
      file,
      video,
      config,
      decodingRuns(video.frames, sampling),
      (frame) => {
        const time = frame.timestamp / 1e6;
        if (!picker.wants(time)) return frame.close();
        write(picker.offer(time, req.candidates > 1 ? sharpness(frame) : NOT_SCORED, frame));
      },
      () => (waiting > 1 ? writing : null)
    );
    write(picker.finish());
    await writing;
  } finally {
    picker.finish()?.item.close();
    projector.close();
  }
  const kept = keepSharp(made);
  return { plan, panoramas: kept.map((p) => ({ ...p.item, source: p.time })), width, height, durationSec, dropped: made.length - kept.length };
}

async function fromPhotos(req: PanoramaRequest): Promise<PanoramaResult> {
  // The values in the file, as the desktop app reads them, whatever the colour profile.
  const open = (file: File) => createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  let projector: PanoramaProjector | null = null;
  let plan: ViewPlan | null = null;
  let first: { name: string; width: number; height: number } | null = null;
  const panoramas: PanoramaResult["panoramas"] = [];
  try {
    // With too many photos for the memory, every second, third, ... is taken.
    let taken = req.files.map((_, i) => i);
    for (let k = 0; k < taken.length; k++) {
      const file = req.files[taken[k]];
      const bitmap = await open(file);
      try {
        const size = { name: file.name, width: bitmap.width, height: bitmap.height };
        checkPanoramas([first ?? size, size]);
        if (!projector) {
          first = size;
          const fit = planPanoramas(size.width, Math.min(taken.length, req.maxPanoramas), req.views, req.budget);
          plan = fit.views;
          const all = taken.length;
          taken = Array.from({ length: fit.panoramas }, (_, i) => Math.floor((i * all) / fit.panoramas));
          projector = await PanoramaProjector.open(size.width, size.height, plan);
        }
        panoramas.push({ ...(await projector.project(bitmap, req.jpegQuality)), source: taken[k] });
      } finally {
        bitmap.close();
      }
      post({ type: "progress", done: k + 1, total: taken.length, picture: panoramas[k].small });
    }
  } finally {
    projector?.close();
  }
  if (!plan || !first) throw new Error("There are no photos.");
  return { plan, panoramas, width: first.width, height: first.height, durationSec: null, dropped: 0 };
}

self.onmessage = async ({ data }: MessageEvent<PanoramaRequest>) => {
  try {
    post({ type: "result", result: await (data.video ? fromVideo(data) : fromPhotos(data)) });
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err), code: err instanceof CameraInputError ? err.code : undefined });
  }
};

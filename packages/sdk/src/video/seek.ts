// SPDX-License-Identifier: MIT
/** Frame sampling through a <video> element, for files WebCodecs cannot take (WebM, MKV). */
import { ANALYSIS_WIDTH, NOT_SCORED, keepSharp, laplacianVariance, planSampling, samplingOf, type Picked, type Sampling } from "./select";
import type { ExtractRequest } from "./extract.worker";

/** Each candidate costs a seek, so at most this many are tried. */
const MOST_CANDIDATES = 3;

function once(video: HTMLVideoElement, event: "loadedmetadata" | "seeked", what: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const done = (act: () => void) => () => {
      video.removeEventListener(event, ok);
      video.removeEventListener("error", bad);
      act();
    };
    const ok = done(resolve);
    const bad = done(() => reject(new Error(what)));
    video.addEventListener(event, ok);
    video.addEventListener("error", bad);
  });
}

export async function extractBySeeking(
  req: ExtractRequest,
  onPhoto: (done: number, total: number, picture: Blob) => void,
  signal?: AbortSignal,
  onSampling?: (sampling: Sampling) => void
): Promise<{ photos: Blob[]; durationSec: number; width: number; height: number; dropped: number }> {
  const video = document.createElement("video");
  const url = URL.createObjectURL(req.file);
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  try {
    const ready = once(video, "loadedmetadata", "This browser cannot read the video. Try an MP4 (H.264) file.");
    video.src = url;
    await ready;
    const { duration, videoWidth, videoHeight } = video;
    if (!Number.isFinite(duration) || duration <= 0) throw new Error("The video has no known length.");
    if (videoWidth < 16 || videoHeight < 16) throw new Error("The file has no picture to decode.");

    const canvas = (scale: number, willReadFrequently: boolean) => {
      const el = document.createElement("canvas");
      el.width = Math.max(2, Math.round((videoWidth * scale) / 2) * 2);
      el.height = Math.max(2, Math.round((videoHeight * scale) / 2) * 2);
      const ctx = el.getContext("2d", { willReadFrequently });
      if (!ctx) throw new Error("2D canvas context unavailable");
      return ctx;
    };
    const out = canvas(Math.min(1, req.maxDim / Math.max(videoWidth, videoHeight)), false);
    const analysis = canvas(Math.min(1, ANALYSIS_WIDTH / videoWidth), true);
    const show = async (time: number) => {
      const seeked = once(video, "seeked", `The video cannot be read at ${time.toFixed(1)} s.`);
      video.currentTime = time;
      await seeked;
    };

    const candidates = Math.min(req.candidates, MOST_CANDIDATES);
    const plan = planSampling(duration, req.fps, candidates, req.maxFrames);
    onSampling?.(samplingOf(duration, req.fps, plan.slots, plan.slots));
    const picked: Picked<Blob>[] = [];
    for (let slot = 0; slot < plan.slots; slot++) {
      signal?.throwIfAborted();
      const timeOf = (c: number) => Math.min(Math.max((slot + (c - (candidates - 1) / 2) / candidates) / plan.fps, 0), duration - 0.01);
      let best = candidates > 1 ? { time: 0, score: -1 } : { time: timeOf(0), score: NOT_SCORED };
      for (let c = 0; candidates > 1 && c < candidates; c++) {
        const time = timeOf(c);
        await show(time);
        const { width, height } = analysis.canvas;
        analysis.drawImage(video, 0, 0, width, height);
        const score = laplacianVariance(analysis.getImageData(0, 0, width, height).data, width, height);
        if (score > best.score) best = { time, score };
      }
      await show(best.time);
      out.drawImage(video, 0, 0, out.canvas.width, out.canvas.height);
      const item = await new Promise<Blob | null>((resolve) => out.canvas.toBlob(resolve, "image/jpeg", req.jpegQuality));
      if (!item) throw new Error("The browser could not write a video frame as JPEG.");
      picked.push({ slot, ...best, item });
      onPhoto(slot + 1, plan.slots, item);
    }
    const { width, height } = out.canvas;
    const photos = keepSharp(picked).map((p) => p.item);
    return { photos, durationSec: duration, width, height, dropped: picked.length - photos.length };
  } finally {
    video.removeAttribute("src");
    URL.revokeObjectURL(url);
  }
}

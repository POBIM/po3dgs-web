// SPDX-License-Identifier: MIT
/**
 * Decode what a clip's photos need with WebCodecs and write them as JPEG files. Runs in its own
 * worker so the page stays responsive.
 */
import "../resources/probe";
import { decodeTrack, decoderFor, trackDuration } from "../cameras/decode";
import { drawUpright } from "./draw";
import { JpegWriters } from "./jpeg";
import type { Mp4Video } from "./mp4";
import { readMp4Video } from "./mp4";
import { ANALYSIS_WIDTH, NOT_SCORED, SlotPicker, decodingRuns, keepSharp, laplacianVariance, planSampling, samplingOf, type Picked, type Sampling } from "./select";

export interface ExtractRequest {
  file: File;
  fps: number;
  candidates: number;
  maxFrames: number;
  maxDim: number;
  jpegQuality: number;
}

export type ExtractResponse =
  | { type: "sampling"; sampling: Sampling }
  | { type: "progress"; photos: number; slots: number; picture: Blob }
  | { type: "unsupported"; reason: string }
  | { type: "result"; photos: Blob[]; durationSec: number; width: number; height: number; dropped: number }
  | { type: "error"; message: string };

const post = (message: ExtractResponse) => self.postMessage(message);
const even = (n: number) => Math.max(2, Math.round(n / 2) * 2);

function canvas2d(width: number, height: number, willReadFrequently: boolean): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently, alpha: false });
  if (!ctx) throw new Error("2D canvas context unavailable");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  return ctx;
}

async function extract(req: ExtractRequest, video: Mp4Video, config: VideoDecoderConfig): Promise<void> {
  const durationSec = trackDuration(video);
  const plan = planSampling(durationSec, req.fps, req.candidates, req.maxFrames);
  post({ type: "sampling", sampling: samplingOf(durationSec, req.fps, plan.slots, plan.slots) });

  const sideways = video.rotation % 180 !== 0;
  const upright = sideways ? [video.height, video.width] : [video.width, video.height];
  const scale = Math.min(1, req.maxDim / Math.max(...upright));
  const [width, height] = upright.map((side) => even(side * scale));
  const output = canvas2d(width, height, false);
  const small = Math.min(1, ANALYSIS_WIDTH / upright[0]);
  const analysis = canvas2d(Math.round(upright[0] * small), Math.round(upright[1] * small), true);
  const sharpness = (frame: VideoFrame) => {
    drawUpright(analysis, frame, video.rotation);
    const { width: w, height: h } = analysis.canvas;
    return laplacianVariance(analysis.getImageData(0, 0, w, h).data, w, h);
  };

  const picker = new SlotPicker<VideoFrame>(plan, (frame) => frame.close());
  const writers = new JpegWriters();
  const photos: Promise<Picked<Blob>>[] = [];
  const open = new Set<Promise<unknown>>();
  const write = (picked: Picked<VideoFrame> | null) => {
    if (!picked) return;
    // Draw at once, so the decoder gets its frame back; encoding can take its time.
    drawUpright(output, picked.item, video.rotation);
    picked.item.close();
    const photo: Promise<Picked<Blob>> = writers.write(output.canvas.transferToImageBitmap(), req.jpegQuality).then((item) => {
      open.delete(photo);
      post({ type: "progress", photos: photos.length - open.size, slots: plan.slots, picture: item });
      return { ...picked, item };
    });
    // A failure shows when the photos are collected, or stops the wait for room.
    photo.catch(() => undefined);
    open.add(photo);
    photos.push(photo);
  };

  try {
    await decodeTrack(
      req.file,
      video,
      config,
      decodingRuns(video.frames, plan),
      (frame) => {
        const time = frame.timestamp / 1e6;
        if (!picker.wants(time)) return frame.close();
        write(picker.offer(time, req.candidates > 1 ? sharpness(frame) : NOT_SCORED, frame));
      },
      () => (open.size >= writers.room ? Promise.race(open) : null)
    );
    write(picker.finish());
    const all = await Promise.all(photos);
    const kept = keepSharp(all);
    post({ type: "result", photos: kept.map((p) => p.item), durationSec, width, height, dropped: all.length - kept.length });
  } finally {
    writers.close();
  }
}

self.onmessage = async (event: MessageEvent<ExtractRequest>) => {
  try {
    if (typeof VideoDecoder === "undefined") return post({ type: "unsupported", reason: "this browser has no WebCodecs" });
    const video = await readMp4Video(event.data.file);
    if (!video) return post({ type: "unsupported", reason: "not an MP4 or MOV this reader knows" });
    const config = await decoderFor(video);
    if (!config) return post({ type: "unsupported", reason: `this browser cannot decode ${video.codec}` });
    await extract(event.data, video, config);
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

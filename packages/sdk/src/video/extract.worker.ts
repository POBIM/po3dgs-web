// SPDX-License-Identifier: MIT
/**
 * Decode every frame of a clip once with WebCodecs, keep the sharpest of each slot, and
 * write those as JPEG photos. Runs in its own worker so the page stays responsive.
 */
import "../resources/probe";
import type { Mp4Video } from "./mp4";
import { readMp4Video } from "./mp4";
import { ANALYSIS_WIDTH, SlotPicker, keepSharp, laplacianVariance, planSampling, samplingOf, type Picked, type Sampling } from "./select";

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

const READ_BYTES = 8 * 1024 * 1024;
const MAX_QUEUED_CHUNKS = 12;
const MAX_OPEN_PHOTOS = 4;

const post = (message: ExtractResponse) => self.postMessage(message);
const even = (n: number) => Math.max(2, Math.round(n / 2) * 2);

/** Draw a decoded frame upright, filling the canvas. */
function drawUpright(ctx: OffscreenCanvasRenderingContext2D, frame: VideoFrame, rotation: number): void {
  const { width, height } = ctx.canvas;
  const sideways = rotation % 180 !== 0;
  const w = sideways ? height : width;
  const h = sideways ? width : height;
  ctx.setTransform(1, 0, 0, 1, width / 2, height / 2);
  ctx.rotate((rotation * Math.PI) / 180);
  ctx.drawImage(frame, -w / 2, -h / 2, w, h);
}

function canvas2d(width: number, height: number, willReadFrequently: boolean): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently, alpha: false });
  if (!ctx) throw new Error("2D canvas context unavailable");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  return ctx;
}

async function extract(req: ExtractRequest, video: Mp4Video, config: VideoDecoderConfig): Promise<void> {
  const times = video.frames.map((f) => f.time).sort((a, b) => a - b);
  const frameStep = times.length > 1 ? times[times.length - 1] / (times.length - 1) : 1 / 30;
  const durationSec = times[times.length - 1] + frameStep;
  const plan = planSampling(durationSec, req.fps, req.candidates, req.maxFrames);
  post({ type: "sampling", sampling: samplingOf(durationSec, req.fps, plan.slots, plan.slots) });

  const sideways = video.rotation % 180 !== 0;
  const upright = sideways ? [video.height, video.width] : [video.width, video.height];
  const scale = Math.min(1, req.maxDim / Math.max(...upright));
  const [width, height] = upright.map((side) => even(side * scale));
  const small = Math.min(1, ANALYSIS_WIDTH / upright[0]);
  const analysis = canvas2d(Math.round(upright[0] * small), Math.round(upright[1] * small), true);

  const picker = new SlotPicker<VideoFrame>(plan, (frame) => frame.close());
  const photos: Promise<Picked<Blob>>[] = [];
  let open = 0;
  let failure: unknown = null;
  let wake: (() => void) | null = null;
  const signal = () => wake?.();

  const write = (picked: Picked<VideoFrame> | null) => {
    if (!picked) return;
    // Draw at once, so the decoder gets its frame back; encoding can take its time.
    const ctx = canvas2d(width, height, false);
    drawUpright(ctx, picked.item, video.rotation);
    picked.item.close();
    open++;
    photos.push(
      ctx.canvas.convertToBlob({ type: "image/jpeg", quality: req.jpegQuality }).then((item) => {
        open--;
        post({ type: "progress", photos: photos.length - open, slots: plan.slots, picture: item });
        signal();
        return { ...picked, item };
      })
    );
  };

  const decoder = new VideoDecoder({
    output: (frame) => {
      try {
        const time = frame.timestamp / 1e6;
        if (failure || !picker.wants(time)) {
          frame.close();
          return;
        }
        drawUpright(analysis, frame, video.rotation);
        const { width: w, height: h } = analysis.canvas;
        write(picker.offer(time, laplacianVariance(analysis.getImageData(0, 0, w, h).data, w, h), frame));
      } catch (err) {
        failure ??= err;
        frame.close();
      }
    },
    error: (err) => {
      failure ??= err;
      signal();
    },
  });
  decoder.addEventListener("dequeue", signal);
  decoder.configure(config);

  const { frames } = video;
  const start = Math.max(0, frames.findIndex((f) => f.key));
  for (let i = start; i < frames.length && !failure; ) {
    // Frames of one read lie close together; sound is in the gaps.
    const from = frames[i].offset;
    let to = from;
    let end = i;
    while (end < frames.length && frames[end].offset >= from) {
      const last = frames[end].offset + frames[end].size;
      if (end > i && last - from > READ_BYTES) break;
      to = Math.max(to, last);
      end++;
    }
    const bytes = new Uint8Array(await req.file.slice(from, to).arrayBuffer());
    for (; i < end && !failure; i++) {
      while (!failure && (decoder.decodeQueueSize > MAX_QUEUED_CHUNKS || open > MAX_OPEN_PHOTOS)) {
        await new Promise<void>((resolve) => (wake = resolve));
      }
      const f = frames[i];
      if (failure) break;
      decoder.decode(
        new EncodedVideoChunk({
          type: f.key ? "key" : "delta",
          timestamp: Math.round(f.time * 1e6),
          data: bytes.subarray(f.offset - from, f.offset - from + f.size),
        })
      );
    }
  }
  if (!failure) await decoder.flush();
  write(picker.finish());
  if (decoder.state !== "closed") decoder.close();
  if (failure) throw failure;

  const all = await Promise.all(photos);
  const kept = keepSharp(all);
  post({ type: "result", photos: kept.map((p) => p.item), durationSec, width, height, dropped: all.length - kept.length });
}

self.onmessage = async (event: MessageEvent<ExtractRequest>) => {
  try {
    if (typeof VideoDecoder === "undefined") return post({ type: "unsupported", reason: "this browser has no WebCodecs" });
    const video = await readMp4Video(event.data.file);
    if (!video) return post({ type: "unsupported", reason: "not an MP4 or MOV this reader knows" });
    const config: VideoDecoderConfig = {
      codec: video.codec,
      description: video.description,
      codedWidth: video.width,
      codedHeight: video.height,
    };
    if (!(await VideoDecoder.isConfigSupported(config)).supported) {
      return post({ type: "unsupported", reason: `this browser cannot decode ${video.codec}` });
    }
    await extract(event.data, video, config);
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

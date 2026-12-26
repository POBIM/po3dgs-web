// SPDX-License-Identifier: MIT
/**
 * Frames of both lenses of a DJI Osmo 360 or an Insta360, taken at the same moments. The round
 * pictures are in two video tracks with one clock, or side by side in one; nothing is stitched.
 */
import "../resources/probe";
import { ANALYSIS_WIDTH, NOT_SCORED, SlotPicker, decodingRuns, keepSharp, planSampling, samplingOf, type Picked, type Sampling } from "../video/select";
import { decodeTrack, decoderFor, trackDuration } from "./decode";
import type { LensModel } from "./insta360";
import { Pairing, lensDisc, lensSharpness, planLenses, usedRadius, type LensBudget } from "./lenses";
import { CameraInputError, type CameraProblem } from "./problems";
import { openLenses } from "./sources";

export interface LensRequest {
  /** One file, or two of an Insta360 that writes one for each lens. */
  files: File[];
  budget: LensBudget;
  /** Moments a second, the moments compared for each, and the most moments to take. */
  fps: number;
  candidates: number;
  maxMoments: number;
  jpegQuality: number;
}

export interface LensResult {
  /** Front and back lens, with the time in the video in seconds. */
  moments: { time: number; frames: [front: Blob, back: Blob] }[];
  /** White where the lenses see something; the same for every frame. */
  mask: Blob;
  /** Edge of the frames, and of those in the file. */
  size: number;
  lensSize: number;
  /** Radius of what the lenses see, as a share of the frame, and how they see where the file tells it. */
  radius: number;
  models: [LensModel, LensModel] | null;
  durationSec: number;
  /** Blurred moments that were left out. */
  dropped: number;
}

export type LensResponse =
  | { type: "sampling"; sampling: Sampling }
  | { type: "progress"; done: number; total: number; picture: Blob }
  | { type: "result"; result: LensResult }
  | { type: "error"; message: string; code?: CameraProblem };

const post = (message: LensResponse) => self.postMessage(message);

function square(size: number): OffscreenCanvasRenderingContext2D {
  const context = new OffscreenCanvas(size, size).getContext("2d", { alpha: false });
  if (!context) throw new Error("2D canvas context unavailable");
  context.imageSmoothingQuality = "high";
  return context;
}

async function maskFile(size: number, radius: number): Promise<Blob> {
  const context = square(size);
  const pixels = context.createImageData(size, size);
  lensDisc(size, radius).forEach((value, i) => pixels.data.set([value, value, value, 255], 4 * i));
  context.putImageData(pixels, 0, 0);
  return context.canvas.convertToBlob({ type: "image/png" });
}

type Moment = [front: VideoFrame, back: VideoFrame];
const close = (moment: Moment) => moment.forEach((frame) => frame.close());

/** Both halves of a frame that has the pictures side by side. */
function halves(frame: VideoFrame, size: number): Moment {
  const half = (x: number) => new VideoFrame(frame, { visibleRect: { x, y: 0, width: size, height: size } });
  try {
    return [half(0), half(size)];
  } finally {
    frame.close();
  }
}

async function takeMoments({ files, ...req }: LensRequest): Promise<LensResult> {
  const source = await openLenses(files);
  if (!source) throw new CameraInputError("not-osv", "An OSV file needs two square fisheye video tracks of equal size.");
  const { videos, sideBySide, models, size: lensSize } = source;
  const configs = await Promise.all(videos.map(({ video }) => decoderFor(video)));
  const radius = usedRadius(models);

  const durationSec = Math.min(...videos.map(({ video }) => trackDuration(video)));
  const wanted = planSampling(durationSec, req.fps, req.candidates, req.maxMoments).slots;
  const { size, moments } = planLenses(lensSize, wanted, req.budget);
  const sampling = planSampling(durationSec, req.fps, req.candidates, moments);
  post({ type: "sampling", sampling: samplingOf(durationSec, req.fps, wanted, moments, 2) });

  const analysis = new OffscreenCanvas(ANALYSIS_WIDTH, ANALYSIS_WIDTH).getContext("2d", { willReadFrequently: true, alpha: false });
  if (!analysis) throw new Error("2D canvas context unavailable");
  analysis.imageSmoothingQuality = "medium";
  const sharpness = (frame: VideoFrame) => {
    analysis.drawImage(frame, 0, 0, ANALYSIS_WIDTH, ANALYSIS_WIDTH);
    return lensSharpness(analysis.getImageData(0, 0, ANALYSIS_WIDTH, ANALYSIS_WIDTH).data, ANALYSIS_WIDTH, radius);
  };
  const canvases = [square(size), square(size)];
  const draw = (frame: VideoFrame, lens: number) => {
    canvases[lens].drawImage(frame, 0, 0, size, size);
    frame.close();
    return canvases[lens].canvas.convertToBlob({ type: "image/jpeg", quality: req.jpegQuality });
  };

  const made: Picked<[Blob, Blob]>[] = [];
  let writing: Promise<void> | null = null;
  // One moment is written while the next is looked for; with a second one waiting, decoding pauses.
  let waiting = 0;
  const write = (picked: Picked<Moment> | null) => {
    if (!picked) return;
    waiting++;
    const task = (writing ?? Promise.resolve()).then(async () => {
      const [front, back] = await Promise.all(picked.item.map(draw));
      made.push({ ...picked, item: [front, back] });
      waiting--;
      post({ type: "progress", done: 2 * made.length, total: 2 * sampling.slots, picture: front });
    });
    task.catch(() => undefined);
    writing = task;
  };

  const picker = new SlotPicker<Moment>(sampling, close);
  const seconds = (frame: VideoFrame) => frame.timestamp / 1e6;
  // The weaker lens counts, so that one sharp picture cannot hide a blurred one.
  const score = (moment: Moment) => (req.candidates > 1 ? Math.min(...moment.map(sharpness)) : NOT_SCORED);
  const offer = (moment: Moment) => write(picker.offer(seconds(moment[0]), score(moment), moment));
  const pairing = new Pairing<VideoFrame>(
    seconds,
    (front, back) => offer([front, back]),
    (frame) => frame.close()
  );
  await Promise.all(
    videos.map(async ({ file, video }, i) => {
      const lens = i as 0 | 1;
      const config = configs[lens];
      if (!config) {
        throw new Error(`This browser cannot decode the ${video.width}x${video.height} video of this camera (${video.codec}). Try Chrome or Edge on a computer whose graphics chip decodes 10-bit H.265.`);
      }
      const pool = new SlotPicker<never>(sampling, () => undefined);
      await decodeTrack(
        file,
        video,
        config,
        decodingRuns(video.frames, sampling),
        (frame) => {
          if (!pool.wants(seconds(frame))) frame.close();
          else if (sideBySide) offer(halves(frame, lensSize));
          else pairing.add(lens, frame);
        },
        () => (waiting > 1 ? writing : pairing.ahead(lens))
      );
      pairing.end(lens);
    })
  );
  write(picker.finish());
  await writing;

  const kept = keepSharp(made);
  return {
    moments: kept.map(({ time, item }) => ({ time, frames: item })),
    mask: await maskFile(size, radius),
    size,
    lensSize,
    radius,
    models,
    durationSec,
    dropped: made.length - kept.length,
  };
}

self.onmessage = async ({ data }: MessageEvent<LensRequest>) => {
  try {
    post({ type: "result", result: await takeMoments(data) });
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err), code: err instanceof CameraInputError ? err.code : undefined });
  }
};

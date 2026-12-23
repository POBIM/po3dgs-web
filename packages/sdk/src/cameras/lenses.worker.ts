// SPDX-License-Identifier: MIT
/**
 * Frames of both lenses of a DJI Osmo 360, taken at the same moments. The file holds the two round
 * pictures as two video tracks with one clock; nothing is stitched.
 */
import "../resources/probe";
import { ANALYSIS_WIDTH, SlotPicker, keepSharp, planSampling, samplingOf, type Picked, type Sampling } from "../video/select";
import { readContainer } from "./container";
import { decodeTrack, decoderFor, trackDuration } from "./decode";
import { CameraInputError, lensTracks, type CameraProblem } from "./detect";
import { Pairing, lensDisc, lensSharpness, planLenses, type LensBudget } from "./lenses";

export interface LensRequest {
  file: File;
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

async function maskFile(size: number): Promise<Blob> {
  const context = square(size);
  const pixels = context.createImageData(size, size);
  lensDisc(size).forEach((value, i) => pixels.data.set([value, value, value, 255], 4 * i));
  context.putImageData(pixels, 0, 0);
  return context.canvas.convertToBlob({ type: "image/png" });
}

type Moment = [front: VideoFrame, back: VideoFrame];
const close = (moment: Moment) => moment.forEach((frame) => frame.close());

async function takeMoments({ file, ...req }: LensRequest): Promise<LensResult> {
  const container = await readContainer(file);
  const lenses = container && lensTracks(container);
  if (!lenses) throw new CameraInputError("not-osv", "An OSV file needs two square fisheye video tracks of equal size.");
  const tracks = lenses.map((i) => container.tracks[i]);
  const configs = await Promise.all(tracks.map(decoderFor));
  const lensSize = tracks[0].width;

  const durationSec = Math.min(...tracks.map(trackDuration));
  const wanted = planSampling(durationSec, req.fps, req.candidates, req.maxMoments).slots;
  const { size, moments } = planLenses(lensSize, wanted, req.budget);
  const sampling = planSampling(durationSec, req.fps, req.candidates, moments);
  post({ type: "sampling", sampling: samplingOf(durationSec, req.fps, wanted, moments, 2) });

  const analysis = new OffscreenCanvas(ANALYSIS_WIDTH, ANALYSIS_WIDTH).getContext("2d", { willReadFrequently: true, alpha: false });
  if (!analysis) throw new Error("2D canvas context unavailable");
  analysis.imageSmoothingQuality = "medium";
  const sharpness = (frame: VideoFrame) => {
    analysis.drawImage(frame, 0, 0, ANALYSIS_WIDTH, ANALYSIS_WIDTH);
    return lensSharpness(analysis.getImageData(0, 0, ANALYSIS_WIDTH, ANALYSIS_WIDTH).data, ANALYSIS_WIDTH);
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
  const pairing = new Pairing<VideoFrame>(
    seconds,
    // The weaker lens counts, so that one sharp picture cannot hide a blurred one.
    (front, back) => write(picker.offer(seconds(front), Math.min(sharpness(front), sharpness(back)), [front, back])),
    (frame) => frame.close()
  );
  await Promise.all(
    ([0, 1] as const).map(async (lens) => {
      const config = configs[lens];
      if (!config) {
        throw new Error(`This browser cannot decode the ${lensSize}x${lensSize} video of this camera (${tracks[lens].codec}). Try Chrome or Edge on a computer whose graphics chip decodes 10-bit H.265.`);
      }
      const pool = new SlotPicker<never>(sampling, () => undefined);
      await decodeTrack(
        file,
        tracks[lens],
        config,
        (frame) => (pool.wants(seconds(frame)) ? pairing.add(lens, frame) : frame.close()),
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
    mask: await maskFile(size),
    size,
    lensSize,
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

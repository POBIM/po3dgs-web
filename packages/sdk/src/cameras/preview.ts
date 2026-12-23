// SPDX-License-Identifier: MIT
/** One picture of a video, to show what was chosen. */
import { drawUpright } from "../video/draw";
import type { Mp4Frame, Mp4Video } from "../video/mp4";
import { readContainer } from "./container";
import { decoderFor, trackDuration } from "./decode";
import { lensTracks } from "./detect";

/** Longest edge of the preview in pixels. */
const PREVIEW_SIZE = 640;

/** The frame closest to `time` that can be decoded without any other. */
export function keyFrameNear(frames: readonly Mp4Frame[], time: number): Mp4Frame | null {
  let best: Mp4Frame | null = null;
  for (const frame of frames) {
    if (frame.key && (!best || Math.abs(frame.time - time) < Math.abs(best.time - time))) best = frame;
  }
  return best;
}

async function decodeNear(file: Blob, video: Mp4Video, time: number): Promise<VideoFrame | null> {
  const key = keyFrameNear(video.frames, time);
  const config = key && (await decoderFor(video));
  if (!key || !config) return null;
  const data = new Uint8Array(await file.slice(key.offset, key.offset + key.size).arrayBuffer());
  return new Promise((resolve) => {
    const decoder = new VideoDecoder({ output: resolve, error: () => resolve(null) });
    decoder.configure(config);
    decoder.decode(new EncodedVideoChunk({ type: "key", timestamp: 0, data }));
    void decoder
      .flush()
      .then(() => decoder.close())
      .catch(() => undefined)
      .then(() => resolve(null));
  });
}

/**
 * A small JPEG of a moment in the middle of the video; of a DJI Osmo 360 both lenses side by side.
 * Null when the file cannot be read or decoded here.
 */
export async function previewVideo(file: Blob): Promise<Blob | null> {
  const container = await readContainer(file);
  if (!container || container.tracks.length === 0) return null;
  const lenses = lensTracks(container);
  const tracks = lenses ? lenses.map((i) => container.tracks[i]) : [container.tracks[0]];
  const middle = trackDuration(tracks[0]) / 2;
  const decoded = await Promise.all(tracks.map((track) => decodeNear(file, track, middle)));
  const frames = decoded.filter((frame) => frame !== null);
  try {
    if (frames.length < tracks.length) return null;
    const { width, height, rotation } = tracks[0];
    const [w, h] = rotation % 180 === 0 ? [width, height] : [height, width];
    const scale = Math.min(1, PREVIEW_SIZE / Math.max(w * tracks.length, h));
    const size = [w, h].map((side) => Math.max(1, Math.round(side * scale)));
    const canvas = new OffscreenCanvas(size[0] * tracks.length, size[1]);
    const whole = canvas.getContext("2d", { alpha: false });
    if (!whole) return null;
    for (const [i, frame] of frames.entries()) {
      const one = new OffscreenCanvas(size[0], size[1]).getContext("2d", { alpha: false });
      if (!one) return null;
      one.imageSmoothingQuality = "high";
      drawUpright(one, frame, rotation);
      whole.drawImage(one.canvas, i * size[0], 0);
    }
    return await canvas.convertToBlob({ type: "image/jpeg", quality: 0.85 });
  } finally {
    for (const frame of frames) frame.close();
  }
}

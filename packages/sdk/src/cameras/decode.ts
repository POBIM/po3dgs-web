// SPDX-License-Identifier: MIT
/** Decodes a video track with WebCodecs, on the graphics chip where that is possible. */
import type { Mp4Video } from "../video/mp4";

const READ_BYTES = 16 * 1024 * 1024;
const MAX_QUEUED_CHUNKS = 8;

/** The decoder settings for a track, or null when this browser cannot decode it. */
export async function decoderFor(video: Mp4Video): Promise<VideoDecoderConfig | null> {
  if (typeof VideoDecoder === "undefined") return null;
  const config = { codec: video.codec, description: video.description, codedWidth: video.width, codedHeight: video.height };
  return (await VideoDecoder.isConfigSupported(config)).supported ? config : null;
}

/**
 * Gives `onFrame` the frames of `runs` (see `decodingRuns`) in display order; it has to close them.
 * `ready` is asked before more is decoded and holds the decoder back while it waits.
 */
export async function decodeTrack(
  file: Blob,
  video: Mp4Video,
  config: VideoDecoderConfig,
  runs: readonly number[][],
  onFrame: (frame: VideoFrame) => void,
  ready: () => Promise<unknown> | null
): Promise<void> {
  const onChip: VideoDecoderConfig = { ...config, hardwareAcceleration: "prefer-hardware" };
  if ((await VideoDecoder.isConfigSupported(onChip)).supported) {
    let started = false;
    const first = (frame: VideoFrame) => {
      started = true;
      onFrame(frame);
    };
    try {
      return await decodeRuns(file, video, onChip, runs, first, ready);
    } catch (err) {
      // A chip can turn a video down that it claims to support; then the browser may choose.
      if (started) throw err;
    }
  }
  await decodeRuns(file, video, config, runs, onFrame, ready);
}

async function decodeRuns(
  file: Blob,
  { frames }: Mp4Video,
  config: VideoDecoderConfig,
  runs: readonly number[][],
  onFrame: (frame: VideoFrame) => void,
  ready: () => Promise<unknown> | null
): Promise<void> {
  let failure: unknown = null;
  let wake: (() => void) | null = null;
  const decoder = new VideoDecoder({
    output: (frame) => {
      if (failure) return frame.close();
      try {
        onFrame(frame);
      } catch (err) {
        failure = err;
      }
    },
    error: (err) => {
      failure ??= err;
      wake?.();
    },
  });
  decoder.addEventListener("dequeue", () => wake?.());
  try {
    decoder.configure(config);
    for (const [r, run] of runs.entries()) {
      // Between runs the decoder has to forget what it knows. It goes on by itself when that is done.
      if (r > 0 && !failure) void decoder.flush().catch(() => undefined);
      for (let k = 0; k < run.length && !failure; ) {
        // Frames of one read lie close together; sound and other tracks are in the gaps.
        const from = frames[run[k]].offset;
        let to = from;
        let end = k;
        while (end < run.length && frames[run[end]].offset >= from) {
          const last = frames[run[end]].offset + frames[run[end]].size;
          if (end > k && last - from > READ_BYTES) break;
          to = Math.max(to, last);
          end++;
        }
        const bytes = new Uint8Array(await file.slice(from, to).arrayBuffer());
        for (; k < end && !failure; k++) {
          for (let wait = ready(); wait && !failure; wait = ready()) await wait;
          while (!failure && decoder.decodeQueueSize > MAX_QUEUED_CHUNKS) await new Promise<void>((resolve) => (wake = resolve));
          if (failure) break;
          const { offset, size, time, key } = frames[run[k]];
          const data = bytes.subarray(offset - from, offset - from + size);
          decoder.decode(new EncodedVideoChunk({ type: key ? "key" : "delta", timestamp: Math.round(time * 1e6), data }));
        }
      }
    }
    if (!failure) await decoder.flush();
  } catch (err) {
    failure ??= err;
  } finally {
    if (decoder.state !== "closed") decoder.close();
  }
  if (failure) throw failure;
}

/** Length of a track in seconds, its last frame included. */
export function trackDuration(video: Mp4Video): number {
  const last = video.frames.reduce((max, f) => Math.max(max, f.time), 0);
  return last + (video.frames.length > 1 ? last / (video.frames.length - 1) : 1 / 30);
}

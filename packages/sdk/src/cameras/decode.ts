// SPDX-License-Identifier: MIT
/** Decodes a whole video track with WebCodecs. */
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
 * Gives `onFrame` every frame in display order; it has to close them. `ready` is asked before more
 * is decoded and holds the decoder back while it waits.
 */
export async function decodeTrack(
  file: Blob,
  video: Mp4Video,
  config: VideoDecoderConfig,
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
    const { frames } = video;
    for (let i = Math.max(0, frames.findIndex((f) => f.key)); i < frames.length && !failure; ) {
      // Frames of one read lie close together; sound and other tracks are in the gaps.
      const from = frames[i].offset;
      let to = from;
      let end = i;
      while (end < frames.length && frames[end].offset >= from) {
        const last = frames[end].offset + frames[end].size;
        if (end > i && last - from > READ_BYTES) break;
        to = Math.max(to, last);
        end++;
      }
      const bytes = new Uint8Array(await file.slice(from, to).arrayBuffer());
      for (; i < end && !failure; i++) {
        for (let wait = ready(); wait && !failure; wait = ready()) await wait;
        while (!failure && decoder.decodeQueueSize > MAX_QUEUED_CHUNKS) await new Promise<void>((resolve) => (wake = resolve));
        if (failure) break;
        const { offset, size, time, key } = frames[i];
        const data = bytes.subarray(offset - from, offset - from + size);
        decoder.decode(new EncodedVideoChunk({ type: key ? "key" : "delta", timestamp: Math.round(time * 1e6), data }));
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

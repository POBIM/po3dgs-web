export interface VideoExtractOptions {
  /** Number of sharp frames to sample across the clip (default: 20). */
  targetFrames?: number;
  /** Downscale longest edge to at most `maxDim` pixels (default: 1024). */
  maxDim?: number;
  /** Number of candidate frames checked per sample slot to pick the sharpest (default: 3). */
  sharpnessCandidates?: number;
  /** JPEG quality 0.1..1.0 (default: 0.90). */
  jpegQuality?: number;
  /** Optional abort signal to cancel extraction cleanly. */
  signal?: AbortSignal;
  /** Progress callback `(stage, 0..1)`. */
  onProgress?: (stage: string, progress: number) => void;
}

export interface ExtractedVideoResult {
  files: File[];
  durationSec: number;
  width: number;
  height: number;
}

/**
 * Compute a fast Laplacian-variance sharpness score on a small grayscale proxy
 * so blurry motion frames are automatically avoided during video sampling.
 */
function computeSharpnessScore(imageData: ImageData): number {
  const { width, height, data } = imageData;
  if (width < 4 || height < 4) return 0;
  const n = width * height;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    gray[i] = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      const lap =
        gray[idx - width] +
        gray[idx + width] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return sumSq / count - mean * mean;
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error(`Failed to seek video to ${timeSec.toFixed(2)}s`));
    };
    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
    };
    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onError, { once: true });
    video.currentTime = timeSec;
  });
}

function canvasToBlob(canvas: HTMLCanvasElement, quality: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Canvas failed to encode JPEG frame"));
      },
      "image/jpeg",
      quality
    );
  });
}

/**
 * Extract sharp, evenly distributed JPEG frames from a local MP4/MOV/WebM video file
 * directly in the browser (no FFmpeg or SharedArrayBuffer required).
 */
export async function extractSharpFramesFromVideo(
  videoFile: File,
  options?: VideoExtractOptions
): Promise<ExtractedVideoResult> {
  const targetFrames = Math.max(4, Math.min(80, options?.targetFrames ?? 20));
  const maxDim = Math.max(256, options?.maxDim ?? 1024);
  const candidatesPerSlot = Math.max(1, Math.min(5, options?.sharpnessCandidates ?? 3));
  const jpegQuality = Math.max(0.5, Math.min(0.98, options?.jpegQuality ?? 0.9));

  const url = URL.createObjectURL(videoFile);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;

  try {
    options?.onProgress?.("Loading video metadata…", 0.02);
    await new Promise<void>((resolve, reject) => {
      video.addEventListener("loadedmetadata", () => resolve(), { once: true });
      video.addEventListener(
        "error",
        () => reject(new Error("Unsupported or unreadable video file in this browser.")),
        { once: true }
      );
    });

    const duration = video.duration;
    if (!Number.isFinite(duration) || duration <= 0.1) {
      throw new Error("Video has invalid or zero duration.");
    }

    const srcW = video.videoWidth;
    const srcH = video.videoHeight;
    if (srcW < 16 || srcH < 16) {
      throw new Error("Video has no decodable visual track.");
    }

    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const outW = Math.max(16, Math.round((srcW * scale) / 2) * 2);
    const outH = Math.max(16, Math.round((srcH * scale) / 2) * 2);

    const outCanvas = document.createElement("canvas");
    outCanvas.width = outW;
    outCanvas.height = outH;
    const outCtx = outCanvas.getContext("2d", { willReadFrequently: false });
    if (!outCtx) throw new Error("2D canvas context unavailable");

    // Small 160px proxy canvas for instant sharpness scoring.
    const proxyScale = Math.min(1, 160 / Math.max(srcW, srcH));
    const proxyCanvas = document.createElement("canvas");
    proxyCanvas.width = Math.max(16, Math.round(srcW * proxyScale));
    proxyCanvas.height = Math.max(16, Math.round(srcH * proxyScale));
    const proxyCtx = proxyCanvas.getContext("2d", { willReadFrequently: true });
    if (!proxyCtx) throw new Error("Proxy 2D canvas context unavailable");

    const margin = Math.min(0.15, duration * 0.02);
    const usable = Math.max(0.05, duration - margin * 2);
    const slotStep = usable / Math.max(1, targetFrames - 1);
    const jitterWindow = Math.min(slotStep * 0.35, 0.25);

    const files: File[] = [];
    for (let i = 0; i < targetFrames; i++) {
      if (options?.signal?.aborted) {
        throw new DOMException("Video extraction cancelled", "AbortError");
      }

      const centerT = margin + (targetFrames === 1 ? usable * 0.5 : i * slotStep);
      let bestTime = centerT;
      let bestScore = -1;

      if (candidatesPerSlot > 1) {
        for (let c = 0; c < candidatesPerSlot; c++) {
          const offset =
            ((c / (candidatesPerSlot - 1)) - 0.5) * 2 * jitterWindow;
          const t = Math.max(0.01, Math.min(duration - 0.01, centerT + offset));
          await seekVideo(video, t);
          proxyCtx.drawImage(video, 0, 0, proxyCanvas.width, proxyCanvas.height);
          const score = computeSharpnessScore(
            proxyCtx.getImageData(0, 0, proxyCanvas.width, proxyCanvas.height)
          );
          if (score > bestScore) {
            bestScore = score;
            bestTime = t;
          }
        }
      }

      await seekVideo(video, bestTime);
      outCtx.drawImage(video, 0, 0, outW, outH);
      const blob = await canvasToBlob(outCanvas, jpegQuality);
      const name = `frame_${String(i).padStart(4, "0")}.jpg`;
      files.push(new File([blob], name, { type: "image/jpeg" }));

      options?.onProgress?.(
        `Extracted sharp frame ${i + 1}/${targetFrames} (${bestTime.toFixed(1)}s)…`,
        (i + 1) / targetFrames
      );
    }

    return { files, durationSec: duration, width: outW, height: outH };
  } finally {
    video.src = "";
    URL.revokeObjectURL(url);
  }
}

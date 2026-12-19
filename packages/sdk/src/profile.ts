import type { AdapterSummary, TrainConfig } from "./types";

/** Storage buffers one training kernel needs. WebGPU only guarantees 8. */
export const REQUIRED_STORAGE_BUFFERS = 10;

export type QualityId = "fast" | "balanced" | "detailed";

/** The desktop app's quality presets, in training steps. */
export const QUALITY_STEPS: Record<QualityId, number> = {
  fast: 10_000,
  balanced: 20_000,
  detailed: 40_000,
};

/** Photos taken per second of video, as in the desktop app. */
export const VIDEO_FPS = 3;

export type DeviceProfileId = "lite" | "balanced" | "high";

/** How much a device can hold. How long to train is the quality preset's job. */
export interface DeviceProfile {
  id: DeviceProfileId;
  label: string;
  description: string;
  trainMaxDim: number;
  /** Most photos taken from a video; short clips give `VIDEO_FPS` a second. */
  videoFrames: number;
  /** Memory for the decoded pictures of a 360 degree capture; decides their size and number. */
  pictureBytes: number;
  /** Features per photo for the points added after the cameras are placed; they take memory. */
  denseFeatures: number;
  trainConfig: Required<Pick<TrainConfig, "iterations" | "max_splats">>;
}

export const DEVICE_PROFILES: Record<DeviceProfileId, DeviceProfile> = {
  lite: {
    id: "lite",
    label: "Lite",
    description: "Integrated and mobile GPUs",
    trainMaxDim: 960,
    videoFrames: 80,
    pictureBytes: 800_000_000,
    denseFeatures: 8192,
    trainConfig: { iterations: QUALITY_STEPS.fast, max_splats: 400_000 },
  },
  balanced: {
    id: "balanced",
    label: "Balanced",
    description: "Laptops and Apple Silicon",
    trainMaxDim: 1280,
    videoFrames: 200,
    pictureBytes: 2_000_000_000,
    denseFeatures: 16384,
    trainConfig: { iterations: QUALITY_STEPS.balanced, max_splats: 1_500_000 },
  },
  high: {
    id: "high",
    label: "High",
    description: "Discrete GPUs and Apple Pro/Max chips, at the desktop app's settings",
    trainMaxDim: 1920,
    // Decoded photos stay in WebAssembly memory (4 GB at most): 240 at 1920 px take 2 GB.
    videoFrames: 240,
    pictureBytes: 2_000_000_000,
    denseFeatures: 16384,
    trainConfig: { iterations: QUALITY_STEPS.balanced, max_splats: 6_000_000 },
  },
};

/**
 * Pick a safe default profile from the limits the browser's WebGPU adapter reports.
 * Browsers do not say how much GPU memory there is, so "high" is never chosen for the user
 * unless the browser names a discrete GPU.
 */
export function recommendDeviceProfile(adapter: AdapterSummary): DeviceProfile {
  const storageMiB = adapter.max_storage_buffer_binding_size / (1024 * 1024);
  if (adapter.device_type.toLowerCase().includes("discrete") && storageMiB >= 2047) {
    return DEVICE_PROFILES.high;
  }
  return storageMiB >= 1023 ? DEVICE_PROFILES.balanced : DEVICE_PROFILES.lite;
}

/** Why this adapter cannot train, or null when it can. */
export function unsupportedReason(adapter: AdapterSummary): string | null {
  const buffers = adapter.max_storage_buffers_per_shader_stage;
  return buffers < REQUIRED_STORAGE_BUFFERS
    ? `This browser's WebGPU allows ${buffers} storage buffers per shader; training needs ${REQUIRED_STORAGE_BUFFERS}. Update the browser or graphics driver, or try Chrome or Edge on a computer.`
    : null;
}

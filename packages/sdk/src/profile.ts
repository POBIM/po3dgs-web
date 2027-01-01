import type { DepthSettings } from "./depth";
import { HANDHELD } from "./resources/device";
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

export type DeviceProfileId = "mobile" | "lite" | "balanced" | "high";

/** How much a device can hold. How long to train is the quality preset's job. */
export interface DeviceProfile {
  id: DeviceProfileId;
  label: string;
  description: string;
  trainMaxDim: number;
  /**
   * Most photos taken from a video, those of two lenses together; shorter clips give as many a second
   * as was asked for. Finding the cameras takes about 6 MB of memory and a second for each.
   */
  videoFrames: number;
  /** Memory for the decoded training photos; the rest waits in the browser's storage. */
  pictureBytes: number;
  /** Features per photo for the points added after the cameras are placed; they take memory. */
  denseFeatures: number;
  /** For the points a network adds on plain surfaces, where they are wanted. */
  depth: DepthSettings;
  trainConfig: Required<Pick<TrainConfig, "iterations" | "max_splats">>;
}

export const DEVICE_PROFILES: Record<DeviceProfileId, DeviceProfile> = {
  // A phone's browser ends a page that takes much memory, whatever the device has.
  mobile: {
    id: "mobile",
    label: "Mobile",
    description: "Phones and tablets",
    trainMaxDim: 800,
    videoFrames: 360,
    pictureBytes: 250_000_000,
    denseFeatures: 4096,
    depth: { long: 504, few: 0, group: 8, pictures: 100, points: 100_000 },
    trainConfig: { iterations: 7_000, max_splats: 250_000 },
  },
  lite: {
    id: "lite",
    label: "Lite",
    description: "Integrated GPUs",
    trainMaxDim: 960,
    videoFrames: 480,
    pictureBytes: 800_000_000,
    denseFeatures: 8192,
    depth: { long: 504, few: 0, group: 16, pictures: 200, points: 200_000 },
    trainConfig: { iterations: QUALITY_STEPS.fast, max_splats: 400_000 },
  },
  balanced: {
    id: "balanced",
    label: "Balanced",
    description: "Laptops and Apple Silicon",
    trainMaxDim: 1280,
    videoFrames: 600,
    pictureBytes: 2_000_000_000,
    denseFeatures: 16384,
    depth: { long: 504, few: 0, group: 32, pictures: 400, points: 600_000 },
    trainConfig: { iterations: QUALITY_STEPS.balanced, max_splats: 1_500_000 },
  },
  high: {
    id: "high",
    label: "High",
    description: "Discrete GPUs and Apple Pro/Max chips, at the desktop app's settings",
    trainMaxDim: 1920,
    videoFrames: 1000,
    // WebAssembly has 4 GB for everything.
    pictureBytes: 2_000_000_000,
    denseFeatures: 16384,
    depth: { long: 756, few: 60, group: 32, pictures: 600, points: 1_000_000 },
    trainConfig: { iterations: QUALITY_STEPS.balanced, max_splats: 6_000_000 },
  },
};

/**
 * Pick a safe default profile from the limits the browser's WebGPU adapter reports.
 * Browsers do not say how much GPU memory there is, so "high" is never chosen for the user
 * unless the browser names a discrete GPU.
 */
export function recommendDeviceProfile(adapter: AdapterSummary, handheld = HANDHELD): DeviceProfile {
  if (handheld) return DEVICE_PROFILES.mobile;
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

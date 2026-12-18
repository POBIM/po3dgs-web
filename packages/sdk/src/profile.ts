import type { AdapterSummary, SfmConfig, TrainConfig } from "./types.js";

export type DeviceProfileId = "lite" | "balanced" | "high";

export interface DeviceProfile {
  id: DeviceProfileId;
  label: string;
  description: string;
  trainMaxDim: number;
  videoFrames: number;
  sfmConfig: Required<Pick<SfmConfig, "max_image_dim" | "max_features">>;
  trainConfig: Required<Pick<TrainConfig, "total_steps" | "max_splats" | "sh_degree" | "refine_every">>;
}

export const DEVICE_PROFILES: Record<DeviceProfileId, DeviceProfile> = {
  lite: {
    id: "lite",
    label: "Lite",
    description: "Low-VRAM / integrated mobile GPUs (fast & safe)",
    trainMaxDim: 512,
    videoFrames: 16,
    sfmConfig: { max_image_dim: 640, max_features: 1400 },
    trainConfig: { total_steps: 600, max_splats: 100_000, sh_degree: 1, refine_every: 100 },
  },
  balanced: {
    id: "balanced",
    label: "Balanced",
    description: "Laptops & Apple Silicon (good detail / speed)",
    trainMaxDim: 768,
    videoFrames: 22,
    sfmConfig: { max_image_dim: 800, max_features: 1800 },
    trainConfig: { total_steps: 1200, max_splats: 250_000, sh_degree: 1, refine_every: 100 },
  },
  high: {
    id: "high",
    label: "High",
    description: "Discrete GPUs with >= 1 GiB WebGPU buffer limits",
    trainMaxDim: 1024,
    videoFrames: 28,
    sfmConfig: { max_image_dim: 1024, max_features: 2200 },
    trainConfig: { total_steps: 2400, max_splats: 500_000, sh_degree: 2, refine_every: 100 },
  },
};

/**
 * Pick a safe default training/SfM profile from the browser WebGPU adapter's reported limits.
 */
export function recommendDeviceProfile(adapter: AdapterSummary): DeviceProfile {
  const maxBufMiB = adapter.max_buffer_size / (1024 * 1024);
  const maxStorageMiB = adapter.max_storage_buffer_binding_size / (1024 * 1024);
  const isDiscrete = adapter.device_type.toLowerCase().includes("discrete");

  if (isDiscrete && maxBufMiB >= 1024 && maxStorageMiB >= 512) {
    return DEVICE_PROFILES.high;
  }
  if (maxBufMiB >= 256 && maxStorageMiB >= 128) {
    return DEVICE_PROFILES.balanced;
  }
  return DEVICE_PROFILES.lite;
}

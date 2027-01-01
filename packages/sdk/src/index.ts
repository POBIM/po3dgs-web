// SPDX-License-Identifier: MIT
export * from "./types";
export * from "./video";
export * from "./cameras";
export * from "./profile";
export { gpuKind, gpuSwitch, type GpuKind, type GpuSwitch } from "./gpu-choice";
export * from "./pipeline";
export * from "./formats";
export * from "./projects";
export * from "./resources/types";
export { resourceMonitor } from "./resources/monitor";
export { HANDHELD } from "./resources/device";
export * from "./trainer";
export * from "./viewer";
export type { DepthOptions, DepthSettings } from "./depth";
export { MaskUnsupportedError, type MaskTargets } from "./masks";
export { reconstructFromLenses, reconstructFromPanoramas, reconstructFromPhotoFiles, type SfmOptions } from "./sfm";
export { mapOfSaved } from "./sfm/saved";

export function downloadBytes(bytes: Uint8Array, filename: string): void {
  const url = URL.createObjectURL(new Blob([bytes as Uint8Array<ArrayBuffer>], { type: "application/octet-stream" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

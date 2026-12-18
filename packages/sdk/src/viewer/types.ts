// SPDX-License-Identifier: MIT
import type { MapSnapshot } from "../pipeline";

/** Splats as the trainer packs them for a viewer; see `layout` for what one splat holds. */
export interface SplatCloud {
  count: number;
  /** Training step they come from. */
  step: number;
  /**
   * 32 bytes per splat: position (3 x f32), scale (3 x f32, not the logarithm), colour without view
   * dependence and opacity (4 x u8), rotation w, x, y, z (4 x u8, (q + 1) * 127.5).
   */
  data: Uint8Array;
}

export type ViewerTool = "orbit" | "pick" | "fly";
export type ViewerPreset = "iso" | "front" | "back" | "left" | "right" | "top";

export interface ViewerOptions {
  /** Draw the points or the splats; splats only once there are some. */
  layer: "points" | "splats";
  showCameras: boolean;
  showHorizon: boolean;
  /** Point size in CSS pixels. */
  pointSize: number;
  backdrop: "studio" | "daylight" | "paper";
  tool: ViewerTool;
}

/** A 3D view on a canvas of any size. It only draws when something changes. */
export interface SceneViewer {
  setOptions(options: Partial<ViewerOptions>): void;
  setMap(map: MapSnapshot | null): void;
  setSplats(splats: SplatCloud | null): void;
  /** Move to a preset view of the whole scene, or to the place of a camera. */
  look(at: ViewerPreset | { camera: number }): void;
  reset(): void;
  /** The camera under the pointer was clicked; null for a click beside all cameras. */
  onPick: ((camera: number | null) => void) | null;
  /** The current view as a PNG. */
  capture(): Promise<Blob>;
  dispose(): void;
}

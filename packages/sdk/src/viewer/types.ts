// SPDX-License-Identifier: MIT
import type { MapSnapshot } from "../pipeline";
import type { Picture } from "./camera";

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
  /** Size of the splats, 0.1 to 1.5; 1 as they were trained. */
  splatScale: number;
  /** Size of the drawn cameras, 0.02 to 5; 1 fits their distances. */
  cameraScale: number;
  /** 0.1 to 10. */
  flySpeed: number;
  /** Turn around the scene until the user takes hold of it. */
  autoRotate: boolean;
}

export const VIEWER_DEFAULTS: Readonly<ViewerOptions> = {
  layer: "splats",
  showCameras: true,
  showHorizon: false,
  pointSize: 3,
  backdrop: "studio",
  tool: "orbit",
  splatScale: 1,
  cameraScale: 1,
  flySpeed: 1,
  autoRotate: false,
};

export interface CaptureOptions {
  /** A preset view of the whole scene instead of the current one, which stays as it is. */
  from?: ViewerPreset;
  /** In pixels; the size of the canvas when left out. */
  width?: number;
  height?: number;
}

/** The view through a placed camera: its picture, with the photo over the left part of the model. */
export interface CameraView {
  /** Index into the cameras of the map. */
  camera: number;
  /** In CSS pixels from the corner of the canvas. */
  picture: Picture;
  /** Share of the picture that shows the photo, from the left. */
  split: number;
  /** False while the view is still moving there. */
  arrived: boolean;
}

/** What to compare the model with. */
export interface CameraPhoto {
  /** Which photo it is, as in `MapSnapshot.photos`. */
  photo: number;
  /** Stays the caller's, who may close it once the viewer has another one or none. */
  image: ImageBitmap;
  /** Its radial distortion (COLMAP's SIMPLE_RADIAL), which is taken out; 0 for a straightened photo. */
  k?: number;
}

/**
 * `lost`: the graphics card dropped the view, which starts again by itself. `stopped`: that did
 * not work; `restart` tries once more. `ready`: all is shown again.
 */
export type DeviceState = "lost" | "stopped" | "ready";

/** A 3D view on a canvas of any size. It only draws when something changes. */
export interface SceneViewer {
  setOptions(options: Partial<ViewerOptions>): void;
  setMap(map: MapSnapshot | null): void;
  setSplats(splats: SplatCloud | null): void;
  /** Move to a preset view of the whole scene, or look through a camera, exactly as its photo was taken. */
  look(at: ViewerPreset | { camera: number }): void;
  /** From the camera looked through to the next (1) or the one before (-1), in the order of the photos. */
  step(by: 1 | -1): void;
  /** Stop looking through a camera; the normal view goes on from its place. */
  leaveCamera(): void;
  /** Move the divider between photo and model: the photo's share of the picture, 0 to 1. */
  setSplit(split: number): void;
  /** The photo for the camera looked through; it shows only while that camera does. */
  setPhoto(photo: CameraPhoto | null): void;
  /** The view goes through a camera, the picture or the divider moved, or null: it left the camera. */
  onCameraView: ((view: CameraView | null) => void) | null;
  reset(): void;
  /** The camera under the pointer was clicked; null for a click beside all cameras. */
  onPick: ((camera: number | null) => void) | null;
  /** The viewer changed its options itself, e.g. the flying speed with a key. */
  onOptions: ((options: Readonly<ViewerOptions>) => void) | null;
  /** The current view as a PNG: the scene and the shown cameras, without the helper lines. */
  capture(options?: CaptureOptions): Promise<Blob>;
  onDevice: ((state: DeviceState) => void) | null;
  /** Try again after `stopped`. */
  restart(): void;
  dispose(): void;
}

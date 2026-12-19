// SPDX-License-Identifier: Apache-2.0
// Adapted from PO3DGS src/engine/pomap.rs (cube_plan) and POMap src/projection.rs and src/scene.rs
// (f4d9086); see NOTICE.
/** How a panorama is cut into flat views for training. Cameras are placed with the whole panorama. */

/**
 * `interior`: a ring, one view up and one down. `exterior`: for something one walks around, the
 * ring tilted and one polar view, without the sky. `triple-ring`: three rings, above each other.
 */
export type ViewLayout = "interior" | "exterior" | "triple-ring";
export type ViewAspect = "1:1" | "3:4" | "9:16";

export interface ViewSettings {
  layout: ViewLayout;
  /** Vertical field of view of a view in degrees. */
  fov: 90 | 100 | 110 | 120;
  /** Views around the horizon. */
  horizontal: 4 | 6 | 8 | 10;
  aspect: ViewAspect;
}

/** The desktop app's: six square views of 110 degrees. */
export const DEFAULT_VIEWS: ViewSettings = { layout: "interior", fov: 110, horizontal: 4, aspect: "1:1" };

/** A finished plan, in the form that `PomapSession.outputViews` takes as JSON. */
export interface ViewPlan extends ViewSettings {
  /** Height of a view in pixels. */
  size: number;
  /** Tilt of the rings in degrees. */
  pitch: number;
}

/** One view of the rig, as COLMAP's PINHOLE with the principal point in the middle. */
export interface ViewCamera {
  width: number;
  height: number;
  focal: number;
  /** Rows of the rotation that turns a direction in the view into one in the panorama. */
  rotation: readonly [Row, Row, Row];
}
type Row = readonly [number, number, number];

const PITCH: Record<ViewLayout, number> = { interior: 0, exterior: 30, "triple-ring": 45 };
const SHAPES: Record<ViewAspect, { across: number; along: number; step: number }> = {
  "1:1": { across: 1, along: 1, step: 2 },
  "3:4": { across: 3, along: 4, step: 8 },
  "9:16": { across: 9, along: 16, step: 32 },
};
const radians = (degrees: number) => (degrees * Math.PI) / 180;

/** Panoramas per position, for the plan and for texts. */
export function viewCount({ layout, horizontal }: Pick<ViewSettings, "layout" | "horizontal">): number {
  return layout === "interior" ? horizontal + 2 : layout === "exterior" ? horizontal + 1 : 3 * horizontal;
}

/**
 * The views of a panorama `width` pixels wide: as large as the panorama has detail for, at most
 * `maxSize` (0: no limit). Throws when the views would leave gaps.
 */
export function planViews(width: number, settings: ViewSettings, maxSize: number): ViewPlan {
  const { across, along, step } = SHAPES[settings.aspect];
  let { horizontal } = settings;
  if (settings.aspect !== "1:1" && horizontal === 4) horizontal = settings.aspect === "3:4" ? 6 : 8;
  const sideFov = (2 * Math.atan((across / along) * Math.tan(radians(settings.fov) / 2)) * 180) / Math.PI;
  if (sideFov + 1e-8 < 360 / horizontal) {
    throw new Error("These views would leave gaps; use more views or a wider field of view.");
  }
  const limit = Math.min(4096, Math.floor((width * settings.fov) / 360));
  const size = maxSize === 0 ? limit : Math.min(maxSize, limit);
  return { layout: settings.layout, fov: settings.fov, aspect: settings.aspect, horizontal, size: size - (size % step), pitch: PITCH[settings.layout] };
}

/** Ry(yaw) * Rx(pitch), both in degrees. */
function turn(yaw: number, pitch: number): ViewCamera["rotation"] {
  const [sy, cy, sp, cp] = [Math.sin(radians(yaw)), Math.cos(radians(yaw)), Math.sin(radians(pitch)), Math.cos(radians(pitch))];
  return [
    [cy, sy * sp, sy * cp],
    [0, cp, -sp],
    [-sy, cy * sp, cy * cp],
  ];
}

/** The views of a plan, in the order that the mapper has them (`projection::ring_sensors_aspect`). */
export function viewCameras({ layout, fov, horizontal, aspect, size, pitch }: ViewPlan): ViewCamera[] {
  const { across, along } = SHAPES[aspect];
  const side = (size / along) * across;
  const focal = (degrees: number) => size / (2 * Math.tan(radians(degrees) / 2));
  return Array.from({ length: viewCount({ layout, horizontal }) }, (_, i) => {
    const yaw = ((i % horizontal) * 360) / horizontal;
    const ring = Math.floor(i / horizontal);
    const rotation =
      layout === "triple-ring" ? turn(yaw, [pitch, 0, -pitch][ring])
      : ring === 0 ? turn(yaw, layout === "exterior" ? -pitch : 0)
      : turn(0, layout === "interior" && i === horizontal ? 90 : -90);
    // Views beside a portrait ring are square, and wide enough to reach its curved edge.
    const square = aspect === "1:1" || i >= horizontal;
    return {
      width: square ? size : side,
      height: size,
      focal: focal(aspect !== "1:1" && square ? Math.max(fov, 110) : fov),
      rotation,
    };
  });
}

/** The name of a view in the model: panorama and view count from 0 here and from 1 in the name. */
export const viewName = (panorama: number, view: number) =>
  `body_${String(panorama + 1).padStart(6, "0")}_face_${view + 1}.jpg`;

/** Fewer panoramas than this leave gaps in most captures, so the views get smaller before that. */
const ENOUGH_PANORAMAS = 60;
/** Below this the views lose more than further panoramas bring. */
const SMALLEST_VIEW = 960;

export interface PanoramaBudget {
  /** Long edge the training allows. */
  maxSize: number;
  /** Room for the decoded views: the trainer holds them all, four bytes a pixel. */
  bytes: number;
}

/**
 * The views and the number of panoramas that fit into memory together, for `wanted` panoramas
 * `width` pixels wide. The desktop has no such limit: it reads its views from disk.
 */
export function planPanoramas(width: number, wanted: number, settings: ViewSettings, budget: PanoramaBudget): { views: ViewPlan; panoramas: number } {
  const bytes = (plan: ViewPlan) => viewCameras(plan).reduce((sum, v) => sum + 4 * v.width * v.height, 0);
  let views = planViews(width, settings, budget.maxSize);
  const enough = Math.min(wanted, ENOUGH_PANORAMAS);
  const room = (plan: ViewPlan) => Math.floor(budget.bytes / bytes(plan));
  if (room(views) < enough && views.size > SMALLEST_VIEW) {
    const fitting = Math.floor(views.size * Math.sqrt(budget.bytes / (enough * bytes(views))));
    views = planViews(width, settings, Math.max(SMALLEST_VIEW, fitting));
  }
  return { views, panoramas: Math.min(wanted, Math.max(3, room(views))) };
}

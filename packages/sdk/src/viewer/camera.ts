// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app, src/viewer/camera.rs (f4d9086); see NOTICE.
// The orbit and fly camera. Camera space follows COLMAP, as the photos and the trainer do: x right,
// y down, z forward.
import type { ViewerPreset } from "./types";

export type Vec3 = readonly [x: number, y: number, z: number];

export const add = (a: Vec3, b: Vec3, scale = 1): Vec3 => [a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const distance = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
export const mix = (a: Vec3, b: Vec3, t: number): Vec3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];
export const normalize = (a: Vec3, fallback: Vec3 = [0, 0, 1]): Vec3 => {
  const length = Math.hypot(a[0], a[1], a[2]);
  return length > 1e-12 ? [a[0] / length, a[1] / length, a[2] / length] : fallback;
};

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Columns of the rotation from a camera to the world: its right, down and forward directions. */
export function axesOf(x: number, y: number, z: number, w: number): { right: Vec3; down: Vec3; forward: Vec3 } {
  return {
    right: [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    down: [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    forward: [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  };
}

/** Where a view is seen from. */
export interface Pose {
  eye: Vec3;
  right: Vec3;
  down: Vec3;
  forward: Vec3;
  /** Focal length per pixel of the view's height. */
  focal: number;
}

/** Where the picture of a camera lies in a view, in the view's pixels. */
export interface Picture {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** The largest picture of a camera that fits into a view, in its middle. `slope`: see `photoPose`. */
export function pictureIn([across, down]: ArrayLike<number> & Iterable<number>, width: number, height: number): Picture {
  const w = Math.min(width, (height * across) / down);
  const h = Math.min(height, (width * down) / across);
  return { left: (width - w) / 2, top: (height - h) / 2, width: w, height: h };
}

/**
 * The view of a placed camera, tilt included, with its picture as `pictureIn` lays it. `placed`:
 * centre and rotation to the world (x, y, z, w). `slope`: half the picture's width and height at a
 * distance of 1. `aspect`: width of the view per height.
 */
export function photoPose(placed: ArrayLike<number>, slope: ArrayLike<number>, aspect: number): Pose {
  const share = Math.min(1, (aspect * slope[1]) / slope[0]);
  return {
    eye: [placed[0], placed[1], placed[2]],
    ...axesOf(placed[3], placed[4], placed[5], placed[6]),
    focal: (0.5 / slope[1]) * share,
  };
}

/** The view with the head tilted by an angle around where it looks. */
export function rolled(pose: Pose, angle: number): Pose {
  if (angle === 0) return pose;
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const { right, down } = pose;
  return { ...pose, right: add(add([0, 0, 0], right, c), down, s), down: add(add([0, 0, 0], down, c), right, -s) };
}

/** By how much a view is tilted against another one in the same direction: what `rolled` takes. */
export const rollOf = (pose: Pose, level: Pose): number => Math.atan2(dot(pose.right, level.down), dot(pose.right, level.right));

/** Pixels from the view's corner, and the depth; null for a point behind the eye. */
export function project(p: Vec3, pose: Pose, width: number, height: number): [x: number, y: number, depth: number] | null {
  const d = add(p, pose.eye, -1);
  const z = dot(d, pose.forward);
  if (z < 1e-3) return null;
  const f = (pose.focal * height) / z;
  return [width / 2 + f * dot(d, pose.right), height / 2 + f * dot(d, pose.down), z];
}

/** Direction in the world of the light that falls on a pixel. */
export function rayThrough(x: number, y: number, pose: Pose, width: number, height: number): Vec3 {
  const f = pose.focal * height;
  return normalize(add(add(pose.forward, pose.right, (x - width / 2) / f), pose.down, (y - height / 2) / f));
}

/**
 * The line of all view directions at right angles to `up`, from edge to edge of the view, or null
 * when the view looks straight up or down.
 */
export function horizonLine(up: Vec3, pose: Pose, width: number, height: number): [x0: number, y0: number, x1: number, y1: number] | null {
  const f = pose.focal * height;
  const a = dot(up, pose.forward);
  const b = dot(up, pose.right) / f;
  const c = dot(up, pose.down) / f;
  const [w, h] = [width / 2, height / 2];
  const line: [number, number, number, number] =
    Math.abs(c) >= Math.abs(b)
      ? [0, h - (a - b * w) / c, width, h - (a + b * w) / c]
      : [w - (a - c * h) / b, 0, w - (a + c * h) / b, height];
  return line.every((v) => Number.isFinite(v) && Math.abs(v) < 1e5) ? line : null;
}

export const FIELD_OF_VIEW = (50 * Math.PI) / 180;
/** COLMAP scenes have their y axis down. */
const DEFAULT_UP: Vec3 = [0, -1, 0];
const MAX_PITCH = 1.55;

const PRESETS: Record<ViewerPreset, [yaw: number, pitch: number]> = {
  iso: [0.6, 0.45],
  front: [0, 0],
  back: [Math.PI, 0],
  right: [Math.PI / 2, 0],
  left: [-Math.PI / 2, 0],
  top: [0, MAX_PITCH],
};

/** A camera that looks at `target` from `distance`. A value: every method returns a new one. */
export class OrbitCamera {
  readonly target: Vec3;
  readonly distance: number;
  /** Radians around the up direction. */
  readonly yaw: number;
  /** Radians above the horizon. */
  readonly pitch: number;
  /** Vertical, in radians. */
  readonly fov: number;
  readonly up: Vec3;

  constructor(v: Partial<Pick<OrbitCamera, "target" | "distance" | "yaw" | "pitch" | "fov" | "up">> = {}) {
    this.target = v.target ?? [0, 0, 0];
    this.distance = v.distance ?? 5;
    this.yaw = v.yaw ?? PRESETS.iso[0];
    this.pitch = v.pitch ?? PRESETS.iso[1];
    this.fov = v.fov ?? FIELD_OF_VIEW;
    this.up = v.up ?? DEFAULT_UP;
  }

  with(v: Partial<Pick<OrbitCamera, "target" | "distance" | "yaw" | "pitch" | "fov" | "up">>): OrbitCamera {
    return new OrbitCamera({ target: this.target, distance: this.distance, yaw: this.yaw, pitch: this.pitch, fov: this.fov, up: this.up, ...v });
  }

  /** Two level directions that complete a right-handed frame with the up direction. */
  private ground(): [Vec3, Vec3] {
    // The frame of the default up, turned by the smallest rotation that brings it upright, so that
    // a yaw faces the same way before and after the scene's own up direction is known.
    const up = this.up;
    const axis = cross(DEFAULT_UP, up);
    const c = dot(DEFAULT_UP, up);
    let e1: Vec3 = [1, 0, 0];
    if (c > -0.9999) {
      const along = dot(axis, e1) / (1 + c);
      e1 = add(add([c, 0, 0], cross(axis, e1)), axis, along);
    }
    e1 = normalize(add(e1, up, -dot(e1, up)));
    return [e1, cross(up, e1)];
  }

  /** From the target to the eye. */
  private back(): Vec3 {
    const [e1, e2] = this.ground();
    const level = Math.cos(this.pitch);
    return add(
      add([0, 0, 0], add(add([0, 0, 0], e1, Math.cos(this.yaw)), e2, Math.sin(this.yaw)), level),
      this.up,
      Math.sin(this.pitch)
    );
  }

  get eye(): Vec3 {
    return add(this.target, this.back(), this.distance);
  }

  get forward(): Vec3 {
    return add([0, 0, 0], this.back(), -1);
  }

  pose(): Pose {
    const forward = normalize(this.forward);
    const right = normalize(cross(forward, this.up), [1, 0, 0]);
    return { eye: this.eye, right, down: cross(forward, right), forward, focal: 0.5 / Math.tan(this.fov / 2) };
  }

  /** Look from `eye` along `forward`, turning around a point `distance` ahead. */
  lookAlong(eye: Vec3, forward: Vec3, distance = this.distance): OrbitCamera {
    const [e1, e2] = this.ground();
    const ahead = normalize(forward);
    const back = add([0, 0, 0], ahead, -1);
    const far = Math.max(distance, 0.02);
    return this.with({
      pitch: clamp(Math.asin(clamp(dot(back, this.up), -1, 1)), -MAX_PITCH, MAX_PITCH),
      yaw: Math.atan2(dot(back, e2), dot(back, e1)),
      distance: far,
      target: add(eye, ahead, far),
    });
  }

  /** The same view with the scene's vertical upright. */
  level(up: Vec3 | null): OrbitCamera {
    return this.with({ up: normalize(up ?? DEFAULT_UP, DEFAULT_UP) }).lookAlong(this.eye, this.forward);
  }

  orbit(dx: number, dy: number, speed = 0.008): OrbitCamera {
    return this.with({ yaw: this.yaw - dx * speed, pitch: clamp(this.pitch + dy * speed, -MAX_PITCH, MAX_PITCH) });
  }

  /** Turn the head: the eye stays where it is. */
  look(dx: number, dy: number): OrbitCamera {
    const turned = this.orbit(dx, dy, 0.006);
    return turned.with({ target: add(this.eye, turned.forward, this.distance) });
  }

  /** Move the scene with the pointer at the depth `reach`. */
  pan(dx: number, dy: number, height: number, reach = this.distance): OrbitCamera {
    const { right, down, focal } = this.pose();
    const perPixel = reach / (focal * height);
    return this.with({ target: add(add(this.target, right, -dx * perPixel), down, -dy * perPixel) });
  }

  /** `amount` > 0 comes closer; 1 comes closer by a factor e. */
  zoom(amount: number): OrbitCamera {
    return this.with({ distance: clamp(this.distance * Math.exp(-amount), 0.02, 1e5) });
  }

  fly(forward: number, right: number, up: number): OrbitCamera {
    const pose = this.pose();
    return this.with({ target: add(add(add(this.target, pose.forward, forward), pose.right, right), this.up, up) });
  }

  /** Show the whole box in a view of this width per height. */
  frame(lo: Vec3, hi: Vec3, aspect: number): OrbitCamera {
    const radius = Math.max(distance(lo, hi) / 2, 1e-3);
    const narrow = Math.atan(Math.tan(FIELD_OF_VIEW / 2) * Math.min(1, aspect));
    return this.with({ target: mix(lo, hi, 0.5), distance: Math.max(radius / Math.sin(narrow), 0.05), fov: FIELD_OF_VIEW });
  }

  preset(preset: ViewerPreset): OrbitCamera {
    const [yaw, pitch] = PRESETS[preset];
    return this.with({ yaw, pitch });
  }

  /** On the way to another camera, around the target or, for a step aside, straight with the eye. */
  toward(to: OrbitCamera, t: number, keep: "target" | "eye"): OrbitCamera {
    if (t >= 1) return to;
    const turn = to.yaw - this.yaw;
    const between = this.with({
      up: to.up,
      yaw: this.yaw + (turn - 2 * Math.PI * Math.round(turn / (2 * Math.PI))) * t,
      pitch: this.pitch + (to.pitch - this.pitch) * t,
      fov: this.fov + (to.fov - this.fov) * t,
      distance: this.distance * (to.distance / this.distance) ** t,
      target: mix(this.target, to.target, t),
    });
    return keep === "target" ? between : between.with({ target: add(mix(this.eye, to.eye, t), between.forward, between.distance) });
  }
}

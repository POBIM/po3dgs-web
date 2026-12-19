// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app, src/viewer/{splats,mod}.rs (f4d9086); see NOTICE.
import type { Pose, Vec3 } from "./camera";
import type { SplatCloud } from "./types";

export const BYTES_PER_SPLAT = 32;

/** The cloud's numbers as 32-bit words; copied only when the bytes do not start on a word. */
export function wordsOf({ data, count }: SplatCloud): Uint32Array<ArrayBuffer> {
  const bytes = data.byteOffset % 4 === 0 && data.buffer instanceof ArrayBuffer ? data : data.slice();
  return new Uint32Array(bytes.buffer as ArrayBuffer, bytes.byteOffset, count * (BYTES_PER_SPLAT / 4));
}

/** x, y and z of every splat, in an array of its own. */
export function positionsOf(words: Uint32Array): Float32Array<ArrayBuffer> {
  const count = words.length / 8;
  const out = new Uint32Array(count * 3);
  for (let i = 0, from = 0, to = 0; i < count; i++, from += 8, to += 3) {
    out[to] = words[from];
    out[to + 1] = words[from + 1];
    out[to + 2] = words[from + 2];
  }
  return new Float32Array(out.buffer);
}

export interface Bounds {
  lo: Vec3;
  hi: Vec3;
}

/**
 * The box around the middle 98% along each axis, so that a few far points do not push the first
 * view out to infinity. `stride` is the number of floats from one point to the next.
 */
export function robustBounds(points: Float32Array, stride: number): Bounds | null {
  const count = Math.floor(points.length / stride);
  if (count === 0) return null;
  const step = Math.max(1, Math.floor(count / 20_000)) * stride;
  const lo: number[] = [];
  const hi: number[] = [];
  for (let axis = 0; axis < 3; axis++) {
    const values = new Float32Array(Math.ceil((count * stride) / step));
    for (let i = 0; i < values.length; i++) values[i] = points[i * step + axis];
    values.sort();
    const cut = Math.floor(values.length / 100);
    lo.push(values[cut]);
    hi.push(values[values.length - 1 - cut]);
  }
  return { lo: [lo[0], lo[1], lo[2]], hi: [hi[0], hi[1], hi[2]] };
}

/** Radii around the pointer, in pixels, in which a point counts as clicked. */
const TIGHT = 12;
const WIDE = 28;

/**
 * The surface point under a pixel. Among the points near the click it takes one a little behind the
 * nearest, so that a single speck floating before the surface is not picked; where there are none,
 * the point that looks nearest in a wider circle. `visible` leaves out points nobody can see.
 */
export function pickPoint(
  points: Float32Array,
  stride: number,
  pose: Pose,
  width: number,
  height: number,
  x: number,
  y: number,
  visible?: (index: number) => boolean
): Vec3 | null {
  const { eye, right, down, forward } = pose;
  const focal = pose.focal * height;
  const [px, py] = [x - width / 2, y - height / 2];
  const hits: Array<[depth: number, index: number]> = [];
  let near = -1;
  let nearest = WIDE * WIDE;
  for (let i = 0, at = 0; at + 2 < points.length; i++, at += stride) {
    const dx = points[at] - eye[0];
    const dy = points[at + 1] - eye[1];
    const dz = points[at + 2] - eye[2];
    const depth = dx * forward[0] + dy * forward[1] + dz * forward[2];
    if (!(depth > 0.05)) continue;
    const u = (focal * (dx * right[0] + dy * right[1] + dz * right[2])) / depth - px;
    const v = (focal * (dx * down[0] + dy * down[1] + dz * down[2])) / depth - py;
    const r = u * u + v * v;
    if (r > WIDE * WIDE || (visible && !visible(i))) continue;
    if (r <= TIGHT * TIGHT) hits.push([depth, i]);
    else if (r < nearest) {
      nearest = r;
      near = i;
    }
  }
  if (hits.length > 0) {
    hits.sort((a, b) => a[0] - b[0]);
    near = hits[hits.length >= 8 ? Math.floor(hits.length * 0.15) : 0][1];
  }
  return near < 0 ? null : [points[near * stride], points[near * stride + 1], points[near * stride + 2]];
}

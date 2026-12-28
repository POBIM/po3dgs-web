// SPDX-License-Identifier: Apache-2.0
/** What the network looks at: flat pictures. A photo is one; the round picture of a fisheye lens is cut into some. */
import { OPENCV_FISHEYE, type Photo, PINHOLE, SIMPLE_PINHOLE } from "./model";

export interface View {
  /** Number of the photo it is taken from. */
  photo: number;
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  /** Turns the world into the view, row by row, and then shifts it. */
  rotation: Float64Array;
  shift: Float64Array;
  /** Where the camera stands. */
  center: Float64Array;
  /** For a cut: turns the view into the camera of the round picture, row by row. */
  turn?: Float64Array;
}

/** Sides of a patch in pixels: a picture is made of whole ones. */
const PATCH = 14;

/** The size of a picture for the network, `long` pixels along its longer side. The sides may be stretched a little against each other. */
export function sizeFor(width: number, height: number, long: number): [number, number] {
  const scale = long / Math.max(width, height) / PATCH;
  return [Math.max(1, Math.round(width * scale)) * PATCH, Math.max(1, Math.round(height * scale)) * PATCH];
}

/**
 * The cuts of a round picture, as yaw and pitch in degrees, and how far each reaches to its sides and
 * up and down from there. Together they show what the lens sees up to its rim; of the rim they show both sides.
 */
const CUTS = { turns: [[-42, -36], [42, -36], [-42, 36], [42, 36]], across: 50, down: 42 };

const product = (a: ArrayLike<number>, b: ArrayLike<number>) =>
  Float64Array.from({ length: 9 }, (_, i) => a[i - (i % 3)] * b[i % 3] + a[i - (i % 3) + 1] * b[(i % 3) + 3] + a[i - (i % 3) + 2] * b[(i % 3) + 6]);
const transposed = (a: ArrayLike<number>) => Float64Array.of(a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]);
const times = (a: ArrayLike<number>, v: ArrayLike<number>) => Float64Array.from({ length: 3 }, (_, i) => a[3 * i] * v[0] + a[3 * i + 1] * v[1] + a[3 * i + 2] * v[2]);

/** Turns a view into the camera it is cut from: up or down first, then sideways. */
function turned(yaw: number, pitch: number): Float64Array {
  const [y, p] = [yaw, pitch].map((degrees) => (degrees * Math.PI) / 180);
  const [sy, cy, sp, cp] = [Math.sin(y), Math.cos(y), Math.sin(p), Math.cos(p)];
  return Float64Array.of(cy, sy * sp, sy * cp, 0, cp, -sp, -sy, cy * sp, cy * cp);
}

/** The flat pictures of a photo, `long` pixels along their longer side. */
export function viewsOf(photo: Photo, number: number, long: number): View[] {
  const { kind, params, rotation, shift } = photo;
  const center = times(transposed(rotation), shift).map((x) => -x);
  if (kind === PINHOLE || kind === SIMPLE_PINHOLE) {
    const [width, height] = sizeFor(photo.width, photo.height, long);
    const [x, y] = [width / photo.width, height / photo.height];
    const [fx, fy, cx, cy] = kind === PINHOLE ? params : [params[0], ...params];
    return [{ photo: number, width, height, fx: fx * x, fy: fy * y, cx: cx * x, cy: cy * y, rotation, shift, center }];
  }
  if (kind !== OPENCV_FISHEYE) throw new Error("The photos were not straightened.");
  const [across, down] = [CUTS.across, CUTS.down].map((degrees) => Math.tan((degrees * Math.PI) / 180));
  const [width, height] = sizeFor(across, down, long);
  return CUTS.turns.map(([yaw, pitch]) => {
    const turn = turned(yaw, pitch);
    const back = transposed(turn);
    return {
      photo: number, width, height, fx: width / 2 / across, fy: height / 2 / down, cx: width / 2, cy: height / 2,
      rotation: product(back, rotation), shift: times(back, shift), center, turn,
    };
  });
}

/** How much smaller than the round picture a cut is where it is largest: the picture may be made so much smaller first. */
export const reduction = (photo: Photo, view: View) => Math.min(1, (1.5 * view.fx) / photo.params[0]);

/**
 * Cuts a view from the round picture `from` of the photo, which may be smaller than the photo was.
 * `channels` bytes a pixel; with `nearest` each is taken as it is. What lies outside the picture stays 0.
 */
export function cutView(from: { data: ArrayLike<number>; width: number; height: number }, photo: Photo, view: View, channels: number, nearest = false): Uint8Array<ArrayBuffer> {
  const { width, height, fx, fy, cx, cy } = view;
  const turn = view.turn!;
  const [px, py, mx, my, k1, k2, k3, k4] = photo.params;
  const [sx, sy] = [from.width / photo.width, from.height / photo.height];
  const out = new Uint8Array(width * height * channels);
  for (let v = 0, o = 0; v < height; v++) {
    for (let u = 0; u < width; u++, o += channels) {
      const a = (u + 0.5 - cx) / fx;
      const b = (v + 0.5 - cy) / fy;
      const x = turn[0] * a + turn[1] * b + turn[2];
      const y = turn[3] * a + turn[4] * b + turn[5];
      const z = turn[6] * a + turn[7] * b + turn[8];
      const off = Math.hypot(x, y);
      const t = Math.atan2(off, z);
      const t2 = t * t;
      const bent = off > 1e-12 ? (t * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))) / off : 1;
      const p = (px * bent * x + mx) * sx - 0.5;
      const q = (py * bent * y + my) * sy - 0.5;
      if (!(p > -0.5 && q > -0.5 && p < from.width - 0.5 && q < from.height - 0.5)) continue;
      if (nearest) {
        const at = (Math.round(q) * from.width + Math.round(p)) * channels;
        for (let c = 0; c < channels; c++) out[o + c] = from.data[at + c];
        continue;
      }
      const [x0, y0] = [Math.max(0, Math.floor(p)), Math.max(0, Math.floor(q))];
      const [x1, y1] = [Math.min(x0 + 1, from.width - 1), Math.min(y0 + 1, from.height - 1)];
      const [f, g] = [Math.max(0, p - x0), Math.max(0, q - y0)];
      const [i, j] = [y0 * from.width, y1 * from.width];
      for (let c = 0; c < channels; c++) {
        const top = from.data[(i + x0) * channels + c] * (1 - f) + from.data[(i + x1) * channels + c] * f;
        const bottom = from.data[(j + x0) * channels + c] * (1 - f) + from.data[(j + x1) * channels + c] * f;
        out[o + c] = top * (1 - g) + bottom * g + 0.5;
      }
    }
  }
  return out;
}

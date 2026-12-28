// SPDX-License-Identifier: Apache-2.0
/** The files of a COLMAP model, read as far as the depth needs them. */

export interface Photo {
  name: string;
  width: number;
  height: number;
  /** COLMAP's number of the camera model, and its numbers: focal lengths, middle, distortion. */
  kind: number;
  params: number[];
  /** Turns the world into the camera, row by row, and then shifts it. */
  rotation: Float64Array;
  shift: Float64Array;
}

export interface Model {
  photos: Photo[];
  /** Three numbers for each point. */
  points: Float64Array;
  /** Where the photos that see point `i` begin in `seen`; one more than there are points. */
  first: Uint32Array;
  /** Numbers of photos in `photos`. */
  seen: Uint32Array;
}

type Files = Record<"camerasBin" | "imagesBin" | "points3dBin", Uint8Array>;

export const SIMPLE_PINHOLE = 0;
export const PINHOLE = 1;
export const OPENCV_FISHEYE = 5;
/** Numbers that each of the camera models we write has. */
const PARAMS: Record<number, number> = { [SIMPLE_PINHOLE]: 3, [PINHOLE]: 4, 2: 4, [OPENCV_FISHEYE]: 8 };

/** Bytes of a point without its track: id, position, colour, error, length of the track. */
const POINT = 51;

const viewOf = (bytes: Uint8Array) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

function rotationOf(w: number, x: number, y: number, z: number): Float64Array {
  return Float64Array.of(
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
  );
}

export function readModel({ camerasBin, imagesBin, points3dBin }: Files): Model {
  const cameras = new Map<number, Pick<Photo, "kind" | "width" | "height" | "params">>();
  let view = viewOf(camerasBin);
  for (let left = Number(view.getBigUint64(0, true)), at = 8; left > 0; left--) {
    const kind = view.getInt32(at + 4, true);
    const count = PARAMS[kind];
    if (count === undefined) throw new Error(`Cameras of kind ${kind} are not known here.`);
    const params = Array.from({ length: count }, (_, i) => view.getFloat64(at + 24 + 8 * i, true));
    cameras.set(view.getInt32(at, true), { kind, width: Number(view.getBigUint64(at + 8, true)), height: Number(view.getBigUint64(at + 16, true)), params });
    at += 24 + 8 * count;
  }

  const photos: Photo[] = [];
  const numbers = new Map<number, number>();
  view = viewOf(imagesBin);
  for (let left = Number(view.getBigUint64(0, true)), at = 8; left > 0; left--) {
    numbers.set(view.getInt32(at, true), photos.length);
    const pose = Array.from({ length: 7 }, (_, i) => view.getFloat64(at + 4 + 8 * i, true));
    const end = imagesBin.indexOf(0, at + 64);
    const [w, x, y, z] = pose;
    photos.push({
      name: new TextDecoder().decode(imagesBin.subarray(at + 64, end)),
      ...cameras.get(view.getInt32(at + 60, true))!,
      rotation: rotationOf(w, x, y, z),
      shift: Float64Array.from(pose.slice(4)),
    });
    at = end + 9 + 24 * Number(view.getBigUint64(end + 1, true));
  }

  view = viewOf(points3dBin);
  const count = Number(view.getBigUint64(0, true));
  const points = new Float64Array(3 * count);
  const first = new Uint32Array(count + 1);
  const seen = new Uint32Array((points3dBin.length - 8 - POINT * count) / 8);
  for (let i = 0, at = 8; i < count; i++) {
    for (let k = 0; k < 3; k++) points[3 * i + k] = view.getFloat64(at + 8 + 8 * k, true);
    const length = Number(view.getBigUint64(at + 43, true));
    at += POINT;
    for (let k = 0; k < length; k++, at += 8) seen[first[i] + k] = numbers.get(view.getInt32(at, true))!;
    first[i + 1] = first[i] + length;
  }
  return { photos, points, first, seen };
}

/**
 * The file with more points. No photo is named for them and their error is 0, which tells the
 * trainer that nobody measured them: where it has too many points it takes the others first.
 */
export function withPoints(points3dBin: Uint8Array, points: ArrayLike<number>, colors: Uint8Array): Uint8Array<ArrayBuffer> {
  const added = colors.length / 3;
  const out = new Uint8Array(points3dBin.length + POINT * added);
  out.set(points3dBin);
  const view = viewOf(out);
  const count = view.getBigUint64(0, true);
  let last = 0n;
  for (let i = 0n, at = 8; i < count; i++) {
    const id = view.getBigUint64(at, true);
    if (id > last) last = id;
    at += POINT + 8 * Number(view.getBigUint64(at + 43, true));
  }
  view.setBigUint64(0, count + BigInt(added), true);
  for (let i = 0, at = points3dBin.length; i < added; i++, at += POINT) {
    view.setBigUint64(at, ++last, true);
    for (let k = 0; k < 3; k++) view.setFloat64(at + 8 + 8 * k, points[3 * i + k], true);
    out.set(colors.subarray(3 * i, 3 * i + 3), at + 32);
  }
  return out;
}

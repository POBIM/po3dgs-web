// SPDX-License-Identifier: Apache-2.0
// Adapted from PO3DGS src/app.rs, src/engine/scene.rs and src/engine/media/mod.rs (f4d9086).
/** What kind of camera made a file, by the desktop app's rules. */
import { readContainer, type VideoContainer } from "./container";

/**
 * `normal`: one ordinary lens. `equirect`: stitched 360 degree pictures. `osv`: the two fisheye
 * lenses of a DJI Osmo 360, not stitched.
 */
export type CameraKind = "normal" | "equirect" | "osv";

export interface Recognized {
  /** What the file looks like; the user may choose otherwise. */
  kind: CameraKind;
  width: number;
  height: number;
  /** Whether it can be used as 360 at all: exactly twice as wide as high. */
  exact360: boolean;
  make: string | null;
  model: string | null;
  /** A first focal length for an ordinary video, as on a 35 mm camera. */
  focal35mm: number | null;
}

export type CameraProblem =
  /** Chosen as 360, but not 2:1. */
  | "not-360"
  /** 360 pictures of different sizes. */
  | "mixed-sizes"
  /** Named .osv, but without two square video tracks of one size. */
  | "not-osv";

/** A file that cannot be used as the chosen kind. The message is English; a page translates `code`. */
export class CameraInputError extends Error {
  override readonly name = "CameraInputError";
  readonly code: CameraProblem;

  constructor(code: CameraProblem, message: string) {
    super(message);
    this.code = code;
  }
}

export const isEquirect = (width: number, height: number) => height > 0 && width === 2 * height;

/** Near enough to a panorama to offer 360 for a video. */
export function looksEquirect(width: number, height: number): boolean {
  return width >= 1280 && height >= 640 && width / height >= 1.85 && width / height <= 2.15;
}

/** Throws unless every picture is 2:1 and all have one size. */
export function checkPanoramas(sizes: { name: string; width: number; height: number }[]): void {
  for (const { name, width, height } of sizes) {
    if (!isEquirect(width, height)) {
      throw new CameraInputError("not-360", `360 images must be 2:1 equirectangular (${name} is ${width}x${height}).`);
    }
    if (width !== sizes[0].width) {
      throw new CameraInputError("mixed-sizes", `All 360 images must have the same size (${name} is ${width}x${height}, not ${sizes[0].width}x${sizes[0].height}).`);
    }
  }
}

/** The front and the back lens of an Osmo 360: the first two square tracks, when they have one size. */
export function lensTracks({ tracks }: VideoContainer): [front: number, back: number] | null {
  const square = tracks.flatMap((t, i) => (t.width > 0 && t.width === t.height ? [i] : []));
  return square.length >= 2 && tracks[square[0]].width === tracks[square[1]].width ? [square[0], square[1]] : null;
}

export function recognizeContainer(name: string, container: VideoContainer): Recognized {
  const lenses = lensTracks(container);
  if (!lenses && /\.osv$/i.test(name)) {
    throw new CameraInputError("not-osv", "An OSV file needs two square fisheye video tracks of equal size.");
  }
  const { width, height } = container.tracks[lenses?.[0] ?? 0] ?? { width: 0, height: 0 };
  const exact360 = !lenses && isEquirect(width, height);
  const kind = lenses ? "osv" : exact360 || looksEquirect(width, height) ? "equirect" : "normal";
  const { make, model } = container;
  return { kind, width, height, exact360, make, model, focal35mm: kind === "normal" ? container.focal35mm : null };
}

/** Null when the file is not an MP4 or MOV this reader knows; it is an ordinary video then. */
export async function recognizeVideo(file: File): Promise<Recognized | null> {
  const container = await readContainer(file);
  if (!container || container.tracks.length === 0) {
    if (/\.osv$/i.test(file.name)) throw new CameraInputError("not-osv", "This OSV file cannot be read.");
    return null;
  }
  return recognizeContainer(file.name, container);
}

/** Photos are 360 when the first one is, like a folder on the desktop. */
export function recognizePhotos(width: number, height: number): Recognized {
  const exact360 = isEquirect(width, height);
  const kind = exact360 && width >= 1280 ? "equirect" : "normal";
  return { kind, width, height, exact360, make: null, model: null, focal35mm: null };
}

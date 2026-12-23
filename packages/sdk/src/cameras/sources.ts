// SPDX-License-Identifier: MIT
/** Where a camera with two fisheye lenses has put their pictures. */
import type { Mp4Video } from "../video/mp4";
import { readContainer, type VideoContainer } from "./container";
import { readInsta360, type LensModel } from "./insta360";
import { CameraInputError } from "./problems";

export interface LensSource {
  /** The video of the front and of the back lens, or one with both side by side. */
  videos: { file: File; video: Mp4Video }[];
  sideBySide: boolean;
  /** Edge of the picture of one lens. */
  size: number;
  /** How the lenses see, front and back; null when the file does not tell. */
  models: [LensModel, LensModel] | null;
  /** Of an Insta360, such as "Insta360 X5"; empty when it does not tell, null for a DJI Osmo 360. */
  insta360: string | null;
}

export const isEquirect = (width: number, height: number) => height > 0 && width === 2 * height;

/** The front and the back lens of a 360 degree camera: the first two square tracks, when they have one size. */
export function lensTracks({ tracks }: VideoContainer): [front: number, back: number] | null {
  const square = tracks.flatMap((t, i) => (t.width > 0 && t.width === t.height ? [i] : []));
  return square.length >= 2 && tracks[square[0]].width === tracks[square[1]].width ? [square[0], square[1]] : null;
}

const INSV = /\.insv$/i;
/** `VID_20250101_120000_00_001.insv` is of the first lens, the same with `_10_` of the second. */
const LENS_IN_NAME = /_([01])0_(\d+)\.insv$/i;

export const isInsv = (name: string) => INSV.test(name);

/** Both files of a recording with one for each lens, first lens first; null for any other files. */
export function lensPair<T extends { name: string }>(files: readonly T[]): [T, T] | null {
  const of = (lens: string) => files.filter((f) => LENS_IN_NAME.exec(f.name)?.[1] === lens);
  const recording = (f: T) => f.name.replace(LENS_IN_NAME, "_$2");
  for (const first of of("0")) {
    const second = of("1").find((f) => recording(f) === recording(first));
    if (second) return [first, second];
  }
  return null;
}

/**
 * Finds the lenses in the .osv file of a DJI Osmo 360, or in what an Insta360 has recorded: a file with
 * a track for each lens (X4 and later), two files (X3 and older in 5.7K), or one track with both
 * pictures side by side. Null when there are none.
 */
export async function openLenses(files: readonly File[]): Promise<LensSource | null> {
  const pair = lensPair(files);
  const chosen = pair ?? files.slice(0, 1);
  const containers = await Promise.all(chosen.map(readContainer));
  const [first] = containers;
  if (!first || containers.some((c) => !c?.tracks.length)) return null;
  // Of two files only the first has the trailer.
  const info = (await readInsta360(chosen[0])) ?? (isInsv(chosen[0].name) ? { model: "", stitched: false, swapped: true, lenses: null } : null);
  const found = (videos: LensSource["videos"], sideBySide = false): LensSource => ({
    videos,
    sideBySide,
    size: videos[0].video.height,
    models: info?.lenses ?? null,
    insta360: info && info.model,
  });

  if (pair) {
    const videos = containers.map((c, i) => ({ file: pair[i], video: c!.tracks[0] }));
    const { width } = videos[0].video;
    return videos.every(({ video }) => video.width === width && video.height === width) ? found(videos) : null;
  }
  const tracks = lensTracks(first);
  if (tracks) {
    const videos = tracks.map((i) => ({ file: chosen[0], video: first.tracks[i] }));
    return found(info?.swapped ? videos.reverse() : videos);
  }
  if (!info || info.stitched) return null;
  const [video] = first.tracks;
  if (isEquirect(video.width, video.height)) return found([{ file: chosen[0], video }], true);
  if (video.width === video.height) {
    throw new CameraInputError("insv-pair", "This recording has a file for each lens. Choose both: ..._00_... and ..._10_....");
  }
  return null;
}

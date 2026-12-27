// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app (PO3DGS/src/engine/masks/{yolo,sky,combined}.rs).
/** From what the network saw to the mask of a photo, with the sizes and limits of the desktop app. */
import { close3, dilateDisc, fillHoles, guidedFilter, keepLargeAreas, runsOf, type Box, type Planes } from "./pixels";
import { KEEP_THRESHOLD, MASK_IGNORE, MASK_KEEP, MASK_SKY, type Findings, type FoundObject, type PhotoMask, type Probability, type RgbaImage } from "./types";

/** Long side of the grid on which gaps in the sky are closed: what the desktop's network returns. */
const SKY_GRID = 320;
/** Long side at which the edge of the sky is looked for. */
const SKY_WORK_SIZE = 640;
/** Parts of the sky smaller than this share of the photo are lamps, screens or glare. */
const MIN_SKY_AREA = 0.0003;
/** A mask that leaves less than this share of the photo is wrong, and of no use if it were right. */
const MIN_KEPT = 0.01;

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** The map read between its cells on a grid over `area` (shares of the photo); outside the map it is 0. */
export function sampleMap(map: Probability, area: readonly number[], width: number, height: number): Float32Array {
  const out = new Float32Array(width * height);
  const [left, top, right, bottom] = map.area;
  for (let y = 0; y < height; y++) {
    const v = area[1] + ((y + 0.5) / height) * (area[3] - area[1]);
    if (v < top || v >= bottom) continue;
    const sy = clamp(((v - top) / (bottom - top)) * map.height - 0.5, 0, map.height - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, map.height - 1);
    const fy = sy - y0;
    for (let x = 0; x < width; x++) {
      const u = area[0] + ((x + 0.5) / width) * (area[2] - area[0]);
      if (u < left || u >= right) continue;
      const sx = clamp(((u - left) / (right - left)) * map.width - 0.5, 0, map.width - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, map.width - 1);
      const fx = sx - x0;
      const above = map.data[y0 * map.width + x0] * (1 - fx) + map.data[y0 * map.width + x1] * fx;
      const below = map.data[y1 * map.width + x0] * (1 - fx) + map.data[y1 * map.width + x1] * fx;
      out[y * width + x] = above * (1 - fy) + below * fy;
    }
  }
  return out;
}

/** People, vehicles and animals to take out, with the bags and umbrellas that touch a person. */
export function chooseObjects(objects: readonly FoundObject[], width: number, height: number, kinds: ReadonlySet<FoundObject["kind"]>): FoundObject[] {
  const chosen = objects.filter((o) => o.kind !== "carried" && kinds.has(o.kind));
  const people = chosen.filter((o) => o.kind === "person").map((o) => o.shape.area);
  // 12 pixels of the desktop's 1024 pixel input.
  const reach = (12 / 1024) * Math.max(width, height);
  const [rx, ry] = [reach / width, reach / height];
  const touches = ([l, t, r, b]: Probability["area"]) =>
    people.some(([pl, pt, pr, pb]) => l <= pr + rx && r >= pl - rx && t <= pb + ry && b >= pt - ry);
  return [...chosen, ...objects.filter((o) => o.kind === "carried" && touches(o.shape.area))];
}

/** The pixels of the objects, with a margin of a few pixels; null when there are none. */
export function paintObjects(photo: RgbaImage, objects: readonly FoundObject[]): Uint8Array | null {
  const { width, height } = photo;
  const long = Math.max(width, height);
  const pad = clamp(Math.round(long * 0.008), 8, 24);
  const mask = new Uint8Array(width * height);
  for (const { shape } of objects) {
    const x0 = clamp(Math.floor(shape.area[0] * width), 0, width);
    const y0 = clamp(Math.floor(shape.area[1] * height), 0, height);
    const x1 = clamp(Math.ceil(shape.area[2] * width), 0, width);
    const y1 = clamp(Math.ceil(shape.area[3] * height), 0, height);
    if (x1 <= x0 + 4 || y1 <= y0 + 4) continue;
    const box: Box = { x0: Math.max(x0 - pad, 0), y0: Math.max(y0 - pad, 0), x1: Math.min(x1 + pad, width), y1: Math.min(y1 + pad, height) };
    const area = [box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height];
    guidedFilter(photo, box, (w, h) => sampleMap(shape, area, w, h), { radius: 6, eps: 3e-3, workSize: 320 }, mask);
  }
  if (!mask.includes(255)) return null;
  fillHoles(mask, width, height, clamp(Math.round(width * height * 0.0023), 64, 20_000));
  dilateDisc(mask, width, height, clamp(Math.round(long / 640), 2, 5));
  return mask;
}

/**
 * The pixels of the sky, its edge moved onto leaves and roofs in the photo. `small` is the photo with
 * a long side of `SKY_WORK_SIZE`, where the caller has that already.
 */
export function paintSky(photo: RgbaImage, map: Probability, small?: Planes): Uint8Array {
  const { width, height } = photo;
  const long = Math.max(width, height);
  const [gw, gh] = [width, height].map((side) => Math.max(1, Math.round((side * SKY_GRID) / long)));
  const closed = close3(sampleMap(map, [0, 0, 1, 1], gw, gh), gw, gh);
  const grid: Probability = { area: [0, 0, 1, 1], width: gw, height: gh, data: closed };
  const sky = guidedFilter(
    photo,
    { x0: 0, y0: 0, x1: width, y1: height },
    (w, h) => sampleMap(grid, [0, 0, 1, 1], w, h),
    { radius: 10, eps: 2e-4, workSize: SKY_WORK_SIZE },
    undefined,
    small
  );
  keepLargeAreas(sky, width, height, MIN_SKY_AREA * width * height);
  dilateDisc(sky, width, height, clamp(Math.round(long / 1280), 1, 2));
  return sky;
}

/**
 * Writes `value` into the kept pixels of `mask` that `marked` covers and returns their number.
 * When hardly anything would be left to keep, the mask stays as it is and the result is 0.
 */
export function takeOut(mask: PhotoMask, marked: Uint8Array, value: typeof MASK_SKY | typeof MASK_IGNORE): number {
  const { width, height, data } = mask;
  const { from, to } = runsOf(marked, width, height, 255);
  let kept = 0;
  for (let i = 0; i < data.length; i++) if (data[i] >= KEEP_THRESHOLD) kept++;
  let hit = 0;
  for (let k = 0; k < from.length; k++) for (let i = from[k]; i < to[k]; i++) if (data[i] >= KEEP_THRESHOLD) hit++;
  if (kept - hit < kept * MIN_KEPT) return 0;
  for (let k = 0; k < from.length; k++) for (let i = from[k]; i < to[k]; i++) if (data[i] >= KEEP_THRESHOLD) data[i] = value;
  return hit;
}

/** The mask of a photo. Objects come first: sky behind a person stays "ignore", as on the desktop. */
export function buildMask(photo: RgbaImage, found: Findings, small?: Planes): { mask: PhotoMask; removed: number; sky: number } {
  const { width, height } = photo;
  const mask: PhotoMask = { width, height, data: new Uint8Array(width * height).fill(MASK_KEEP) };
  const objects = found.objects.length > 0 ? paintObjects(photo, found.objects) : null;
  const removed = objects ? takeOut(mask, objects, MASK_IGNORE) : 0;
  const sky = found.sky ? takeOut(mask, paintSky(photo, found.sky, small), MASK_SKY) : 0;
  return { mask, removed: removed / mask.data.length, sky: sky / mask.data.length };
}

// SPDX-License-Identifier: MIT
/**
 * Photos to camera poses, the way the desktop app does it: find features, match the photo pairs
 * the mapper asks for, place the cameras, match and refine once more around those cameras, then
 * add many more points with the help of the finished cameras.
 */
import type { PomapSession } from "../../pkg-pomap/pomap_wasm.js";
import { viewCount, viewName, type ViewPlan } from "../cameras/layout";
import { joinMasks, lensDisc } from "../cameras/lenses";
import type { LomaFeatures, LomaMatches } from "../loma";
import { decodeMask, encodeMask, featuresOutsideMask, maskToPixels, pixelsToMask, resizeMask } from "../masks/apply";
import type { PhotoMask } from "../masks/types";
import type { MapSnapshot, PairPass } from "../pipeline";
import type { CameraPoseExport, SfmStats } from "../types";
import type { PipelineReporter } from "./events";
import { focal35mm, focalPixels } from "./exif";
import { matchWithCameras, packDescriptors } from "./guided";
import { mapper } from "./mapper";
import { Shelf } from "./shelf";

/** What finds and matches features: LoMa on the GPU, or SIFT where LoMa cannot run. */
export interface FeatureFrontend {
  /** What the mapper has to know about these features, where that differs from LoMa's. */
  readonly mapperOptions?: { max_features: number; feature_long_side: number };
  /** The mapper gets this many of a photo's features, the best; the rest only add points at the end. */
  readonly mapperFeatures?: number;
  extract(photo: ImageBitmap): Promise<LomaFeatures>;
  /** Called once all photos are extracted, to free memory. */
  releaseExtractor(): Promise<void>;
  match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches>;
  dispose(): Promise<void>;
}

export interface SfmPhoto {
  name: string;
  file: Blob;
  /** What of the photo not to use (see ../masks); null or missing when all of it counts. */
  mask?: Blob | null;
}

/** Whole 360 degree panoramas as photos, and what to train on instead of them. */
export interface PanoramaViews {
  plan: ViewPlan;
  /** The views of every photo, in the order of the plan. */
  files: Blob[][];
}

export interface MappingOptions {
  /** Longest edge of the straightened photos. */
  photoMaxDim: number;
  /** For photos whose file does not tell it: focal length as on a 35 mm camera. */
  focal35mm?: number;
  /** For photos of which nothing is known: field of view along the long edge, in degrees (60). */
  fieldOfView?: number;
  /** The photos are panoramas. */
  panoramas?: PanoramaViews;
  /** The photos are the frames of two fisheye lenses, all of one size: `front_…`, then `back_…`. */
  lenses?: { mask: Blob };
}

/** What the desktop app sets for panoramas (`Options::panoramas` in pomap-core). */
const PANORAMA_MAPPER = { capture: "panoramas", min_score: 0.1, neighbors: 8, min_shared: 0 };
/** Matches of panoramas below this score are dropped. */
export const PANORAMA_MIN_SCORE = PANORAMA_MAPPER.min_score;

export interface StraightPhoto extends SfmPhoto {
  /** White where the photo has a picture; null when that is everywhere. */
  mask: Blob | null;
}

export interface SfmOutput {
  camerasBin: Uint8Array<ArrayBuffer>;
  imagesBin: Uint8Array<ArrayBuffer>;
  points3dBin: Uint8Array<ArrayBuffer>;
  stats: SfmStats;
  cameras: CameraPoseExport[];
  /**
   * The placed photos, upright and without lens distortion, or the views of the placed panoramas:
   * what the cameras describe.
   */
  photos: StraightPhoto[];
}

export type Report = (stage: string, progress: number) => void;

/** Photos whose descriptors stay in memory between two pairs; most pairs are neighbours in time. */
const PHOTOS_AT_HAND = 48;

/** Masks of fisheye photos that are joined with the rim at the same time. */
const MASKS_AT_ONCE = 6;

/** Cameras write EXIF at the start of the file. */
const EXIF_BYTES = 128 * 1024;

/** Share of the whole job at which each step starts, from runs on 200 photos. */
const STEPS = { extract: 0.1, match: 0.28, map: 0.58, matchFine: 0.72, refine: 0.77, complete: 0.89, photos: 0.96 } as const;

async function matchPairs(
  session: PomapSession,
  frontend: FeatureFrontend,
  features: (photo: number) => LomaFeatures,
  pairs: Uint32Array,
  pass: PairPass,
  report: (done: number, total: number) => void,
  events?: PipelineReporter
): Promise<void> {
  const total = pairs.length / 2;
  events?.progress(0, total);
  // The GPU works on the next pairs while this thread checks the geometry of the last one. It only
  // gets their work when this thread is free again, so they have to be started a pair earlier.
  const ahead: Promise<LomaMatches>[] = [];
  // With threads the geometry of a pair is known a little later than its matches.
  const tell = (all: boolean) => {
    const checked = session.verified(all);
    for (let i = 0; i < checked.length; i += 2) events?.pair(session, checked[i], checked[i + 1], pass);
  };
  for (let k = 0; k < total; k++) {
    while (ahead.length < 3 && k + ahead.length < total) {
      const at = 2 * (k + ahead.length);
      const task = frontend.match(features(pairs[at]), features(pairs[at + 1]));
      task.catch(() => undefined);
      ahead.push(task);
    }
    const found = await ahead.shift()!;
    session.queueMatches(pairs[2 * k], pairs[2 * k + 1], found.matches, found.confidence);
    tell(false);
    report(k + 1, total);
  }
  tell(true);
}

/** The features at `rows`, in that order. */
function pick(f: LomaFeatures, rows: Uint32Array): LomaFeatures {
  const take = <T extends Float32Array | Uint8Array>(from: T, size: number): T => {
    const out = new (from.constructor as new (length: number) => T)(rows.length * size);
    rows.forEach((row, i) => out.set(from.subarray(row * size, (row + 1) * size), i * size));
    return out;
  };
  const [keypoints, scores] = [take(f.keypoints, 2), take(f.scores, 1)];
  return { ...f, count: rows.length, keypoints, scores, descriptors: take(f.descriptors, f.descriptors.length / f.count), rgb: take(f.rgb, 3) };
}

/** The first `count` features. They are sorted best first. */
function best(f: LomaFeatures, count: number): LomaFeatures {
  if (f.count <= count) return f;
  const length = f.descriptors.length / f.count;
  return {
    ...f,
    count,
    keypoints: f.keypoints.slice(0, 2 * count),
    scores: f.scores.slice(0, count),
    descriptors: f.descriptors.slice(0, length * count),
    rgb: f.rgb.slice(0, 3 * count),
  };
}

/**
 * The photo as its camera in the finished model sees it, at most `maxDim` pixels long. `rims` holds
 * the masks made so far: photos of one lens without a mask of their own share theirs.
 */
async function straighten(photo: SfmPhoto, camera: CameraPoseExport, maxDim: number, rims: Map<string, Promise<Blob | null>>): Promise<StraightPhoto> {
  const bitmap = await createImageBitmap(photo.file);
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale);
  const height = Math.round(bitmap.height * scale);
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const s = width / camera.width;
  const bend = (rgba: Uint8Array) => (camera.k ? mapper().undistort(rgba, width, height, camera.fx * s, camera.cx * s, camera.cy * s, camera.k) : rgba);
  if (camera.k) {
    const pixels = ctx.getImageData(0, 0, width, height);
    pixels.data.set(bend(new Uint8Array(pixels.data.buffer)));
    ctx.putImageData(pixels, 0, 0);
  }
  const file = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 });

  // JPEG has no transparency, so the rim without a picture joins what else is not to be used.
  if (!camera.k && !photo.mask) return { name: photo.name, file, mask: null };
  const masked = (own: PhotoMask) => encodeMask(pixelsToMask(bend(maskToPixels(own)), width, height));
  if (photo.mask) return { name: photo.name, file, mask: await masked(resizeMask(await decodeMask(photo.mask), width, height)) };
  const lens = [width, height, camera.width, camera.fx, camera.cx, camera.cy, camera.k].join();
  const rim = rims.get(lens) ?? masked({ width, height, data: new Uint8Array(width * height).fill(255) });
  rims.set(lens, rim);
  return { name: photo.name, file, mask: await rim };
}

/** The files that the cameras of a panorama model describe, in their order. */
function placedViews({ plan, files }: PanoramaViews, cameras: CameraPoseExport[]): StraightPhoto[] {
  const named = new Map(
    files.flatMap((views, i) => {
      if (views.length !== viewCount(plan)) throw new Error("A panorama has not all of its views.");
      return views.map((file, view) => [viewName(i, view), file] as const);
    })
  );
  return cameras.map(({ name }) => ({ name, file: named.get(name)!, mask: null }));
}

export async function reconstruct(
  photos: SfmPhoto[],
  frontend: FeatureFrontend,
  options: MappingOptions,
  report: Report,
  /** Gets every step, pair and camera; without it none of that is prepared. */
  events?: PipelineReporter
): Promise<SfmOutput> {
  const during = (from: number, to: number, what: string) => (done: number, total: number) => {
    events?.progress(done, total);
    report(`${what} ${done}/${total}…`, from + (to - from) * (done / Math.max(1, total)));
  };
  // The second pass starts with the cameras of the first and does not count them again.
  let placed = 0;
  const mapping = (from: number, to: number, what: string) =>
    (_stage: string, fraction: number, detail: { registered: number; total: number; points: number } | null) => {
      placed = detail?.registered || placed;
      events?.progress(placed, photos.length);
      report(
        detail?.registered ? `${what}: ${detail.registered}/${detail.total} cameras, ${detail.points.toLocaleString("en")} points` : `${what}…`,
        from + (to - from) * fraction
      );
    };

  const started = performance.now();
  const { panoramas, lenses: fisheye } = options;
  const settings: Record<string, unknown> = { ...frontend.mapperOptions, ...(panoramas && PANORAMA_MAPPER), ...(fisheye && { capture: "dual_fisheye" }) };
  let disc: PhotoMask | null = null;
  if (options.fieldOfView) settings.fallback_fov_deg = options.fieldOfView;
  const descriptors = await Shelf.open(Float32Array, PHOTOS_AT_HAND);
  const dense = await Shelf.open(Int8Array, 0);
  const session = new (mapper().PomapSession)(JSON.stringify(settings));
  try {
    const lens = panoramas ? "panorama" : fisheye ? "fisheye" : undefined;
    if (events) session.onMap((map: MapSnapshot) => events.map({ ...map, lens }));
    events?.begin("features", photos.length);
    const found: Omit<LomaFeatures, "descriptors">[] = [];
    const counts: number[] = [];
    const features = (photo: number): LomaFeatures => ({
      ...found[photo],
      // Only read where the matcher does not have the photo at hand.
      get descriptors() {
        return descriptors.get(photo);
      },
    });
    const extracted = during(STEPS.extract, STEPS.match, "Finding features in photo");
    const extract = async (photo: SfmPhoto) => {
      // The values in the file, as the desktop app reads them, whatever the colour profile.
      const bitmap = await createImageBitmap(photo.file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      try {
        const f = await frontend.extract(bitmap);
        return photo.mask && !fisheye ? pick(f, featuresOutsideMask(await decodeMask(photo.mask), f.width, f.height, f.keypoints)) : f;
      } finally {
        bitmap.close();
      }
    };
    // Two at a time: one photo is decoded and resized while the GPU works on the other.
    const ahead: Promise<LomaFeatures>[] = [];
    for (let i = 0; i < photos.length; i++) {
      while (ahead.length < 2 && i + ahead.length < photos.length) {
        const task = extract(photos[i + ahead.length]);
        task.catch(() => undefined);
        ahead.push(task);
      }
      let all = await ahead.shift()!;
      let f = best(all, frontend.mapperFeatures ?? Infinity);
      if (fisheye) {
        // As on the desktop the best are chosen first, and those in the dark rim or on what is to be
        // left out are lost.
        disc ??= { width: all.width, height: all.height, data: lensDisc(all.width) };
        const { mask } = photos[i];
        const seen = mask ? joinMasks(disc, await decodeMask(mask)) : disc;
        const keep = (from: LomaFeatures) => pick(from, featuresOutsideMask(seen, from.width, from.height, from.keypoints));
        const whole = f === all;
        all = keep(all);
        f = whole ? all : keep(f);
      }
      const mm = panoramas || fisheye ? null : focal35mm(await photos[i].file.slice(0, EXIF_BYTES).arrayBuffer()) ?? options.focal35mm;
      const focal = mm ? focalPixels(mm, f.width, f.height) : undefined;
      session.addImage(photos[i].name, f.width, f.height, f.keypoints, f.scores, f.descriptors, f.rgb, focal);
      const { descriptors: own, ...rest } = f;
      found.push(rest);
      descriptors.add(own as Float32Array<ArrayBuffer>);
      if (f !== all) {
        session.addDenseKeypoints(i, all.keypoints, all.rgb);
        counts[i] = all.count;
      }
      // One for every photo, so that both have the same numbers.
      dense.add(f !== all ? packDescriptors(all.descriptors) : new Int8Array(0));
      events?.features(i, all.count, f.count);
      extracted(i + 1, photos.length);
    }
    await frontend.releaseExtractor();
    events?.end();

    events?.begin("matching");
    await matchPairs(session, frontend, features, session.planPairs(), "coarse", during(STEPS.match, STEPS.map, "Matching photo pair"), events);
    events?.end();
    events?.begin("cameras", photos.length);
    session.reconstruct(mapping(STEPS.map, STEPS.matchFine, "Placing cameras"));
    events?.end();
    events?.begin("radius");
    await matchPairs(session, frontend, features, session.planFinePairs(), "radius", during(STEPS.matchFine, STEPS.refine, "Matching closer pair"), events);
    await frontend.dispose();
    descriptors.clear();
    events?.end();
    events?.begin("refine", photos.length);
    session.refine(mapping(STEPS.refine, STEPS.complete, "Refining cameras"));
    events?.end();

    // The cameras are final, so the photos are straightened while the GPU looks for more points.
    let lenses: CameraPoseExport[] = [];
    if (!panoramas && !fisheye) {
      const original = session.output(false);
      lenses = original.cameras() as CameraPoseExport[];
      original.free();
    }
    const files = new Map(photos.map((p) => [p.name, p]));
    const written = during(STEPS.photos, 1, "Straightening photo");
    const straight: StraightPhoto[] = [];
    const rims = new Map<string, Promise<Blob | null>>();
    let matching = counts.length > 0;
    const straightened = (async () => {
      for (const lens of lenses) {
        straight.push(await straighten(files.get(lens.name)!, lens, options.photoMaxDim, rims));
        if (!matching) written(straight.length, lenses.length);
      }
    })();
    straightened.catch(() => undefined);
    const warnings: string[] = [];
    if (matching) {
      events?.begin("completion");
      const pairs = session.planCompletion();
      const added = during(STEPS.complete, STEPS.photos, "Adding points from photo pair");
      let done = 0;
      try {
        await matchWithCameras(
          pairs,
          (i) => ({ rays: session.completionRays(i) as Float32Array<ArrayBuffer>, descriptors: dense.get(i) }),
          (i) => counts[i] ?? 0,
          (a, b) => session.completionGeometry(a, b),
          (a, b) => session.completionAnchors(a, b),
          (a, b, matches, distances, near) => {
            session.addCompletionMatches(a, b, matches, distances, near);
            if (near) return;
            events?.pair(session, a, b, "completion");
            added(++done, pairs.length / 2);
          },
          lens
        );
        session.complete();
      } catch (err) {
        warnings.push(`No extra points were added (${err instanceof Error ? err.message : String(err)}).`);
      }
      matching = false;
      events?.end();
    }
    // Only what is left of it counts as a step of its own, so that the steps follow each other.
    events?.begin("export", lenses.length);
    events?.progress(straight.length, lenses.length);
    await straightened;

    // Two lenses are trained on as they are: the trainer knows how a fisheye lens sees.
    const model = panoramas ? session.outputViews(JSON.stringify(panoramas.plan)) : session.output(!fisheye);
    try {
      const stats = model.stats() as SfmStats;
      // The model is given for straightened photos, in the order of `lenses`.
      const cameras = model.cameras() as CameraPoseExport[];
      if (panoramas) straight.push(...placedViews(panoramas, cameras));
      if (fisheye) {
        const rim = await decodeMask(fisheye.mask);
        const joined = during(STEPS.photos, 1, "Writing the mask of photo");
        const join = async ({ name }: CameraPoseExport): Promise<StraightPhoto> => {
          const { file, mask } = files.get(name)!;
          return { name, file, mask: mask ? await encodeMask(joinMasks(rim, await decodeMask(mask))) : fisheye.mask };
        };
        // The browser reads and writes pictures in threads of its own, so a few can overlap.
        for (let i = 0; i < cameras.length; i += MASKS_AT_ONCE) {
          straight.push(...(await Promise.all(cameras.slice(i, i + MASKS_AT_ONCE).map(join))));
          joined(straight.length, cameras.length);
        }
      }
      const output: SfmOutput = {
        camerasBin: model.camerasBin() as Uint8Array<ArrayBuffer>,
        imagesBin: model.imagesBin() as Uint8Array<ArrayBuffer>,
        points3dBin: model.points3dBin() as Uint8Array<ArrayBuffer>,
        stats: { ...stats, warnings: [...stats.warnings, ...warnings], elapsed_ms: performance.now() - started },
        cameras,
        photos: straight,
      };
      events?.end();
      return output;
    } finally {
      model.free();
    }
  } finally {
    session.free();
    descriptors.clear();
    dense.clear();
  }
}

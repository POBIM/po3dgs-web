// SPDX-License-Identifier: MIT
/**
 * Photos to camera poses, the way the desktop app does it: find features, match the photo pairs
 * the mapper asks for, place the cameras, then match and refine once more around those cameras.
 */
import { PomapSession, undistort } from "../../pkg-pomap/pomap_wasm.js";
import type { LomaFeatures, LomaMatches } from "../loma";
import type { CameraPoseExport, SfmStats } from "../types";
import { focal35mm, focalPixels } from "./exif";

/** What finds and matches features: LoMa on the GPU, or SIFT where LoMa cannot run. */
export interface FeatureFrontend {
  /** What the mapper has to know about these features, where that differs from LoMa's. */
  readonly mapperOptions?: { max_features: number; feature_long_side: number };
  extract(photo: ImageBitmap): Promise<LomaFeatures>;
  /** Called once all photos are extracted, to free memory. */
  releaseExtractor(): Promise<void>;
  match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches>;
  dispose(): Promise<void>;
}

export interface SfmPhoto {
  name: string;
  file: Blob;
}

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
  /** The placed photos, upright and without lens distortion: what the cameras describe. */
  photos: StraightPhoto[];
}

export type Report = (stage: string, progress: number) => void;

/** Cameras write EXIF at the start of the file. */
const EXIF_BYTES = 128 * 1024;

/** Share of the whole job at which each step starts, from runs on 200 photos. */
const STEPS = { extract: 0.1, match: 0.35, map: 0.6, matchFine: 0.66, refine: 0.84, photos: 0.94 } as const;

async function matchPairs(
  session: PomapSession,
  frontend: FeatureFrontend,
  features: LomaFeatures[],
  pairs: Uint32Array,
  report: (done: number, total: number) => void
): Promise<void> {
  const total = pairs.length / 2;
  const start = (k: number) => frontend.match(features[pairs[2 * k]], features[pairs[2 * k + 1]]);
  // The GPU works on the next pair while this thread checks the geometry of the last one.
  let next = total > 0 ? start(0) : null;
  for (let k = 0; k < total; k++) {
    const found = await next!;
    next = k + 1 < total ? start(k + 1) : null;
    next?.catch(() => undefined);
    session.addMatches(pairs[2 * k], pairs[2 * k + 1], found.matches, found.confidence);
    report(k + 1, total);
  }
}

/** The photo as its camera in the finished model sees it, at most `maxDim` pixels long. */
async function straighten(photo: SfmPhoto, camera: CameraPoseExport, maxDim: number): Promise<StraightPhoto> {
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
  const pixels = camera.k ? ctx.getImageData(0, 0, width, height) : null;
  if (pixels) {
    const s = width / camera.width;
    pixels.data.set(undistort(new Uint8Array(pixels.data.buffer), width, height, camera.fx * s, camera.cx * s, camera.cy * s, camera.k!));
    ctx.putImageData(pixels, 0, 0);
  }
  const file = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 });

  // JPEG has no transparency, so the rim without a picture goes into a mask.
  let rim = false;
  for (let i = 0; pixels && i < pixels.data.length; i += 4) {
    const seen = pixels.data[i + 3];
    rim ||= seen === 0;
    pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = seen;
    pixels.data[i + 3] = 255;
  }
  if (!pixels || !rim) return { name: photo.name, file, mask: null };
  ctx.putImageData(pixels, 0, 0);
  return { name: photo.name, file, mask: await canvas.convertToBlob({ type: "image/png" }) };
}

export async function reconstruct(
  photos: SfmPhoto[],
  frontend: FeatureFrontend,
  options: { photoMaxDim: number },
  report: Report
): Promise<SfmOutput> {
  const during = (from: number, to: number, what: string) => (done: number, total: number) =>
    report(`${what} ${done}/${total}…`, from + (to - from) * (done / Math.max(1, total)));
  const mapping = (from: number, to: number, what: string) =>
    (_stage: string, fraction: number, detail: { registered: number; total: number; points: number } | null) =>
      report(
        detail?.registered ? `${what}: ${detail.registered}/${detail.total} cameras, ${detail.points.toLocaleString("en")} points` : `${what}…`,
        from + (to - from) * fraction
      );

  const started = performance.now();
  const session = new PomapSession(JSON.stringify(frontend.mapperOptions ?? {}));
  try {
    const features: LomaFeatures[] = [];
    const extracted = during(STEPS.extract, STEPS.match, "Finding features in photo");
    const extract = async (photo: SfmPhoto) => {
      const bitmap = await createImageBitmap(photo.file);
      try {
        return await frontend.extract(bitmap);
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
      const f = await ahead.shift()!;
      const mm = focal35mm(await photos[i].file.slice(0, EXIF_BYTES).arrayBuffer());
      const focal = mm ? focalPixels(mm, f.width, f.height) : undefined;
      session.addImage(photos[i].name, f.width, f.height, f.keypoints, f.scores, f.descriptors, f.rgb, focal);
      features.push(f);
      extracted(i + 1, photos.length);
    }
    await frontend.releaseExtractor();

    await matchPairs(session, frontend, features, session.planPairs(), during(STEPS.match, STEPS.map, "Matching photo pair"));
    session.reconstruct(mapping(STEPS.map, STEPS.matchFine, "Placing cameras"));
    await matchPairs(session, frontend, features, session.planFinePairs(), during(STEPS.matchFine, STEPS.refine, "Matching closer pair"));
    await frontend.dispose();
    features.length = 0;
    session.refine(mapping(STEPS.refine, STEPS.photos, "Refining cameras"));

    const original = session.output(false);
    const model = session.output(true);
    try {
      // `k` of the photo as taken; the model itself is given for straightened photos.
      const lenses = new Map((original.cameras() as CameraPoseExport[]).map((c) => [c.name, c]));
      const cameras = model.cameras() as CameraPoseExport[];
      const files = new Map(photos.map((p) => [p.name, p]));
      const written = during(STEPS.photos, 1, "Straightening photo");
      const straight: StraightPhoto[] = [];
      for (const { name } of cameras) {
        straight.push(await straighten(files.get(name)!, lenses.get(name)!, options.photoMaxDim));
        written(straight.length, cameras.length);
      }
      return {
        camerasBin: model.camerasBin() as Uint8Array<ArrayBuffer>,
        imagesBin: model.imagesBin() as Uint8Array<ArrayBuffer>,
        points3dBin: model.points3dBin() as Uint8Array<ArrayBuffer>,
        stats: { ...(model.stats() as SfmStats), elapsed_ms: performance.now() - started },
        cameras,
        photos: straight,
      };
    } finally {
      original.free();
      model.free();
    }
  } finally {
    session.free();
  }
}

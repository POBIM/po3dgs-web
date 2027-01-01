// SPDX-License-Identifier: MIT
import type { LensCapture, PanoramaCapture } from "../cameras";
import { addDepthPoints, type DepthOptions } from "../depth";
import { makeMasks, type MaskTargets } from "../masks";
import type { MapSnapshot, PipelineListener } from "../pipeline";
import type { SfmReconstruction } from "../types";
import type { MappingOptions, SfmOutput, SfmPhoto } from "./reconstruct";
import type { SfmRequest, SfmResponse, SfmSetup } from "./sfm.worker";
import { HANDHELD } from "../resources/device";
import { workerName } from "../resources/names";

const PHOTO = /\.(jpe?g|png|webp)$/i;

export interface SfmOptions {
  /** Folder with the LoMa models (`manifest.json` and the files it names); without it SIFT is used. */
  lomaModelUrl?: string;
  /**
   * Experimental: the file `npm run build:blood` writes, SIFT in another language. Only matters where
   * SIFT is used; without it, or when it does not load, the SIFT inside the mapper is.
   */
  bloodSiftUrl?: string;
  /**
   * Features per photo for the points added after the cameras are placed (default 16384, as in the
   * desktop app; at most 32768). More points give a better model. 0 leaves the step out.
   */
  denseFeatures?: number;
  /** Long edge of the straightened photos the result holds (default 1920). */
  photoMaxDim?: number;
  /**
   * Focal length as on a 35 mm camera, for photos that do not tell it themselves, such as those
   * from a video: `focal35mm` of `recognizeVideo`. The reconstruction refines it.
   */
  focal35mm?: number;
  /** Field of view along the long edge, in degrees, when nothing tells the focal length (default 60). */
  fieldOfView?: number;
  /** What to leave out of the cameras and the model; without it the photos are used as they are. */
  masks?: { modelUrl: string; targets: MaskTargets };
  /** Adds points on plain surfaces once the cameras are placed; without it only matched points are there. */
  depth?: Pick<DepthOptions, "modelUrl" | "settings">;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  /** What each step does. Nothing is prepared for it when it is left out. */
  onEvents?: PipelineListener;
}

/** Whether something is to be left out of the photos. */
const wantsMasks = ({ masks }: SfmOptions) => masks !== undefined && Object.values(masks.targets).some(Boolean);

/** Share of the whole that the masks are. */
const MASKS_SHARE = 0.1;
/** Share of the whole that the added points are. */
const DEPTH_SHARE = 0.3;

/** The options with progress that goes on from `from` to `to`. */
const within = (options: SfmOptions, from: number, to: number): SfmOptions => ({
  ...options,
  onProgress: (stage, p) => options.onProgress?.(stage, from + p * (to - from)),
});

/** Adds its mask to each photo. Returns why it could not, and then the photos are used as they are. */
async function addMasks(photos: SfmPhoto[], options: SfmOptions): Promise<string | null> {
  const { masks, signal, onProgress, onEvents } = options;
  if (!masks || !wantsMasks(options)) return null;
  let done = 0;
  const step = (finished: boolean) => onEvents?.([{ type: "step", step: "masks", done, total: photos.length, finished }]);
  step(false);
  try {
    const found = await makeMasks(photos.map((p) => p.file), {
      ...masks,
      signal,
      onProgress: (loaded, total) => {
        onEvents?.([{ type: "loading", what: "masks", done: loaded, total }]);
        if (loaded < total) onProgress?.(`Downloading the model that finds people and sky (${Math.round(loaded / 1e6)}/${Math.round(total / 1e6)} MB)…`, 0);
      },
      onPhoto: (photo, { mask, stats }) => {
        done++;
        onEvents?.([{ type: "mask", photo, mask, removed: stats.removed, sky: stats.sky }]);
        step(false);
        onProgress?.(`Looking for people and sky in photo ${done}/${photos.length}…`, done / photos.length);
      },
    });
    found.forEach(({ mask }, i) => (photos[i].mask = mask));
    return null;
  } catch (err) {
    signal?.throwIfAborted();
    return err instanceof Error ? err.message : String(err);
  } finally {
    step(true);
  }
}

/**
 * Starts the mapper, which loads its networks at once, and returns the call that gives it the photos.
 * So the networks can load while the masks are made.
 */
function startMapper(setup: SfmSetup, { signal, onProgress, onEvents }: SfmOptions): (photos: SfmPhoto[]) => Promise<SfmOutput> {
  let begin = (_photos: SfmPhoto[]): void => undefined;
  let begun = false;
  const output = new Promise<SfmOutput>((resolve, reject) => {
    signal?.throwIfAborted();
    const worker = new Worker(new URL("./sfm.worker.ts", import.meta.url), { type: "module", name: workerName("mapper") });
    // While the worker waits for a thread it cannot tell that the thread has failed.
    const alarm = new BroadcastChannel(setup.alarm);
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      alarm.close();
      worker.terminate();
      act();
    };
    const abort = () => settle(() => reject(signal?.reason));
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (err) => settle(() => reject(new Error(err.message || "The camera worker stopped")));
    alarm.onmessage = ({ data }: MessageEvent<string>) => settle(() => reject(new Error(data)));
    worker.onmessage = ({ data }: MessageEvent<SfmResponse>) => {
      if (data.type === "progress") {
        if (begun) onProgress?.(data.stage, data.progress);
      } else if (data.type === "events") onEvents?.(data.events);
      else if (data.type === "result") settle(() => resolve(data.output));
      else settle(() => reject(new Error(data.message)));
    };
    const send = (request: SfmRequest) => worker.postMessage(request);
    begin = (photos) => send({ photos });
    send({ setup });
  });
  output.catch(() => undefined);
  return (photos) => {
    begun = true;
    begin(photos);
    return output;
  };
}

/**
 * Find where each photo (JPG, PNG or WebP) was taken from, in a worker of its own. The photos in
 * the result are straightened copies of those that found a place, ready for training.
 */
export async function reconstructFromPhotoFiles(
  files: FileList | File[],
  options: SfmOptions = {}
): Promise<SfmReconstruction> {
  const chosen = Array.from(files)
    .filter((f) => PHOTO.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  return place(chosen, options);
}

/**
 * The same for a 360 degree capture from `preparePanoramas`. The cameras are placed with the whole
 * panoramas, which the events count as photos; the result holds their flat views for training.
 */
export async function reconstructFromPanoramas(capture: PanoramaCapture, options: SfmOptions = {}): Promise<SfmReconstruction> {
  return place(capture.photos, options, { panoramas: { plan: capture.plan, files: capture.views } });
}

/**
 * The same for both lenses of a 360 degree camera from `prepareLenses`. The result holds the round frames
 * with their fisheye cameras, and a mask that leaves the dark rim out.
 */
export async function reconstructFromLenses(capture: LensCapture, options: SfmOptions = {}): Promise<SfmReconstruction> {
  return place(capture.photos, options, { lenses: { mask: capture.mask, radius: capture.radius, models: capture.models } });
}

/** The masks of a panorama would have to reach its training views as well, or the two would disagree. */
const whyNoPanoramaMasks = (options: SfmOptions) =>
  wantsMasks(options) ? "this is not possible for stitched 360° pictures yet" : null;

async function place(chosen: File[], options: SfmOptions, camera: Pick<MappingOptions, "panoramas" | "lenses"> = {}): Promise<SfmReconstruction> {
  if (chosen.length < 3) {
    throw new Error("Choose at least 3 photos (JPG, PNG or WebP) that overlap.");
  }
  options.signal?.throwIfAborted();
  options.onEvents?.([{ type: "photos", photos: chosen }]);
  const photos: SfmPhoto[] = chosen.map((file) => ({ name: file.name, file }));
  const share = !camera.panoramas && wantsMasks(options) ? MASKS_SHARE : 0;
  const added = options.depth ? DEPTH_SHARE : 0;
  let shown: MapSnapshot | null = null;
  const watched: SfmOptions = {
    ...options,
    onEvents: options.onEvents && ((events) => {
      for (const event of events) if (event.type === "map") shown = event.map;
      options.onEvents!(events);
    }),
  };
  const start = () => startMapper(
    {
      mapping: { photoMaxDim: options.photoMaxDim ?? 1920, focal35mm: options.focal35mm, fieldOfView: options.fieldOfView, ...camera },
      lomaModelUrl: options.lomaModelUrl,
      bloodSiftUrl: options.bloodSiftUrl,
      denseFeatures: options.denseFeatures ?? 16384,
      events: options.onEvents !== undefined,
      alarm: `po3dgs-mapper-${Math.random().toString(36).slice(2)}`,
    },
    within(watched, share, 1 - added)
  );
  // A phone has no memory for these networks while it still holds the one that makes the masks.
  const early = HANDHELD ? null : start();
  const problem = camera.panoramas ? whyNoPanoramaMasks(options) : await addMasks(photos, within(options, 0, share));
  const { photos: straight, ...placed } = await (early ?? start())(photos);
  const model = options.depth ? await addDepthPoints(placed, straight, shown, { ...within(options, 1 - added, 1), ...options.depth }) : placed;
  if (problem) model.stats.warnings.unshift(`People and sky were not taken out (${problem}).`);
  const masked = straight.filter((p) => p.mask);
  return {
    ...model,
    imageNames: straight.map((p) => p.name),
    imageBlobs: straight.map((p) => p.file),
    maskNames: masked.map((p) => p.name),
    maskBlobs: masked.map((p) => p.mask!),
  };
}

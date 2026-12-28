// SPDX-License-Identifier: Apache-2.0
import type { MapSnapshot, PipelineListener } from "../pipeline";
import { workerName } from "../resources/names";
import { mapOfSaved } from "../sfm/saved";
import type { SfmReconstruction } from "../types";
import type { DepthRequest, DepthResponse, DepthSettings } from "./depth.worker";
import type { Filling } from "./fill";
import { withPoints } from "./model";

export type { DepthSettings } from "./depth.worker";

export interface DepthOptions {
  /** Folder with the network (`manifest.json` and the file it names), from tools/depth/convert.py. */
  modelUrl: string;
  settings: DepthSettings;
  signal?: AbortSignal;
  onProgress?: (stage: string, progress: number) => void;
  onEvents?: PipelineListener;
}

type Placed = Pick<SfmReconstruction, "camerasBin" | "imagesBin" | "points3dBin" | "stats" | "cameras">;

/** Looks at the photos in a worker of its own. */
function lookAt(request: DepthRequest, { signal, onProgress, onEvents }: DepthOptions): Promise<Filling> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const worker = new Worker(new URL("./depth.worker.ts", import.meta.url), { type: "module", name: workerName("depth") });
    const settle = (act: () => void) => {
      signal?.removeEventListener("abort", abort);
      worker.terminate();
      act();
    };
    const abort = () => settle(() => reject(signal?.reason));
    signal?.addEventListener("abort", abort, { once: true });
    worker.onerror = (event) => settle(() => reject(new Error(event.message || "The depth worker stopped")));
    worker.onmessage = ({ data }: MessageEvent<DepthResponse>) => {
      if (data.type === "loading") {
        onEvents?.([{ type: "loading", what: "depth", done: data.done, total: data.total }]);
        if (data.done < data.total) onProgress?.(`Downloading the model that adds points (${Math.round(data.done / 1e6)}/${Math.round(data.total / 1e6)} MB)…`, 0);
      } else if (data.type === "progress") {
        onEvents?.([{ type: "step", step: "depth", done: data.done, total: data.total, finished: false }]);
        onProgress?.(`Adding points on surfaces ${data.done}/${data.total}…`, data.done / data.total);
      } else if (data.type === "result") settle(() => resolve(data.filling));
      else settle(() => reject(new Error(data.message)));
    };
    worker.postMessage(request);
  });
}

/**
 * Adds points where the mapper found few, on plain walls for example: Depth Anything 3 tells the depth
 * of every pixel, and what several photos agree on becomes points. Cameras and points of the mapper
 * stay as they are. The model is as good as before when this fails, so that only gives a warning.
 * `shown` is the last map that the listener got; it gets it again with the new points.
 */
export async function addDepthPoints<Model extends Placed>(model: Model, photos: DepthRequest["photos"], shown: MapSnapshot | null, options: DepthOptions): Promise<Model> {
  const { modelUrl, settings, signal, onEvents } = options;
  const { camerasBin, imagesBin, points3dBin, stats } = model;
  const step = (finished: boolean) => onEvents?.([{ type: "step", step: "depth", done: finished ? 1 : 0, total: finished ? 1 : 0, finished }]);
  step(false);
  try {
    const { points, colors, unmoved } = await lookAt({ files: { camerasBin, imagesBin, points3dBin }, photos, modelUrl: new URL(modelUrl, globalThis.location?.href).href, settings }, options);
    const added = colors.length / 3;
    const warnings = unmoved ? [...stats.warnings, `The points added on plain surfaces could not be compared with the photos (${unmoved}).`] : stats.warnings;
    const filled = { ...model, points3dBin: withPoints(points3dBin, points, colors), stats: { ...stats, num_points: stats.num_points + added, depth_points: added, warnings } };
    if (shown) {
      const { points, colors } = mapOfSaved(filled);
      onEvents?.([{ type: "map", map: { ...shown, points, colors } }]);
    }
    return filled;
  } catch (error) {
    signal?.throwIfAborted();
    const reason = error instanceof Error ? error.message : String(error);
    return { ...model, stats: { ...stats, warnings: [...stats.warnings, `No points were added on plain surfaces (${reason}).`] } };
  } finally {
    step(true);
  }
}

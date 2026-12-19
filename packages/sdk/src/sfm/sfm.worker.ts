// SPDX-License-Identifier: MIT
import "../resources/probe";
import initPomap from "../../pkg-pomap/pomap_wasm.js";
import { LomaFrontend, LomaUnsupportedError } from "../loma";
import type { PipelineEvent } from "../pipeline";
import { PipelineReporter } from "./events";
import { PANORAMA_MIN_SCORE, reconstruct, type MappingOptions, type Report, type SfmOutput, type SfmPhoto } from "./reconstruct";
import { SiftFrontend } from "./sift";

export interface SfmRequest {
  photos: SfmPhoto[];
  mapping: MappingOptions;
  /** Folder with the LoMa models; without it SIFT is used. */
  lomaModelUrl?: string;
  /** Features per photo for the points added at the end; 0 leaves those out. */
  denseFeatures: number;
  /** Whether somebody listens to the events. */
  events: boolean;
}

export type SfmResponse =
  | { type: "progress"; stage: string; progress: number }
  | { type: "events"; events: PipelineEvent[] }
  | { type: "result"; output: SfmOutput }
  | { type: "error"; message: string };

const post = (message: SfmResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });
const megabytes = (bytes: number) => (bytes / 1e6).toFixed(0);

/** Features per photo that the mapper uses, as in the desktop app. */
const MAPPER_FEATURES = 2048;

async function run({ photos, mapping, lomaModelUrl, denseFeatures }: SfmRequest, report: Report, events?: PipelineReporter): Promise<SfmOutput> {
  let problem = "";
  if (lomaModelUrl) {
    const frontend = await LomaFrontend.create({
      modelUrl: lomaModelUrl,
      cap: Math.max(MAPPER_FEATURES, denseFeatures),
      minScore: mapping.panoramas && PANORAMA_MIN_SCORE,
      onProgress: (loaded, total) =>
        report(`Loading the LoMa matcher ${megabytes(loaded)}/${megabytes(total)} MB…`, 0.1 * (loaded / total)),
    }).catch((err: unknown) => {
      problem = err instanceof Error ? err.message : String(err);
      return null;
    });
    if (frontend) {
      try {
        return await reconstruct(photos, Object.assign(frontend, { mapperFeatures: MAPPER_FEATURES }), mapping, report, events);
      } catch (err) {
        await frontend.dispose().catch(() => undefined);
        if (!(err instanceof LomaUnsupportedError)) throw err;
        problem = err.message;
      }
    }
  }
  const output = await reconstruct(photos, new SiftFrontend(), mapping, report, events);
  if (problem) output.stats.warnings.unshift(`The LoMa matcher did not run (${problem}), so the weaker SIFT was used.`);
  return output;
}

self.onmessage = async ({ data }: MessageEvent<SfmRequest>) => {
  const events = data.events ? new PipelineReporter((events, transfer) => post({ type: "events", events }, transfer)) : undefined;
  try {
    await initPomap();
    const output = await run(data, (stage, progress) => post({ type: "progress", stage, progress }), events);
    post({ type: "result", output }, [output.camerasBin.buffer, output.imagesBin.buffer, output.points3dBin.buffer]);
  } catch (err) {
    events?.flush();
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

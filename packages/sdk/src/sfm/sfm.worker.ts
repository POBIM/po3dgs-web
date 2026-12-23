// SPDX-License-Identifier: MIT
import "../resources/probe";
import { LomaFrontend, LomaUnsupportedError } from "../loma";
import type { PipelineEvent } from "../pipeline";
import { PipelineReporter } from "./events";
import { loadMapper } from "./mapper";
import { PANORAMA_MIN_SCORE, reconstruct, type MappingOptions, type Report, type SfmOutput, type SfmPhoto } from "./reconstruct";
import { SiftFrontend } from "./sift";

/** What is known before the photos have their masks. */
export interface SfmSetup {
  mapping: MappingOptions;
  /** Folder with the LoMa models; without it SIFT is used. */
  lomaModelUrl?: string;
  /** Features per photo for the points added at the end; 0 leaves those out. */
  denseFeatures: number;
  /** Whether somebody listens to the events. */
  events: boolean;
  /** The `BroadcastChannel` to tell when a thread of the mapper failed. */
  alarm: string;
}

/** The setup comes first, so that the networks are ready for the photos. */
export type SfmRequest = { setup: SfmSetup } | { photos: SfmPhoto[] };

export type SfmResponse =
  | { type: "progress"; stage: string; progress: number }
  | { type: "events"; events: PipelineEvent[] }
  | { type: "result"; output: SfmOutput }
  | { type: "error"; message: string };

const post = (message: SfmResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });
const megabytes = (bytes: number) => (bytes / 1e6).toFixed(0);

/** Features per photo that the mapper uses, as in the desktop app. */
const MAPPER_FEATURES = 2048;

const report: Report = (stage, progress) => post({ type: "progress", stage, progress });

/** The mapper and its networks; `problem` tells why LoMa cannot be used. */
async function prepare({ mapping, lomaModelUrl, denseFeatures, events, alarm }: SfmSetup) {
  const pomap = loadMapper(alarm);
  let problem = "";
  const frontend = !lomaModelUrl
    ? null
    : await LomaFrontend.create({
        modelUrl: lomaModelUrl,
        cap: Math.max(MAPPER_FEATURES, denseFeatures),
        minScore: mapping.panoramas && PANORAMA_MIN_SCORE,
        onProgress: (loaded, total) => {
          report(`Loading the LoMa matcher ${megabytes(loaded)}/${megabytes(total)} MB…`, 0.1 * (loaded / total));
          if (events) post({ type: "events", events: [{ type: "loading", what: "matcher", done: loaded, total }] });
        },
      }).catch((err: unknown) => {
        problem = err instanceof Error ? err.message : String(err);
        return null;
      });
  await pomap;
  return { mapping, frontend, problem };
}

async function run(photos: SfmPhoto[], ready: ReturnType<typeof prepare>, events?: PipelineReporter): Promise<SfmOutput> {
  const { mapping, frontend, ...loaded } = await ready;
  let { problem } = loaded;
  if (frontend) {
    try {
      return await reconstruct(photos, Object.assign(frontend, { mapperFeatures: MAPPER_FEATURES }), mapping, report, events);
    } catch (err) {
      await frontend.dispose().catch(() => undefined);
      if (!(err instanceof LomaUnsupportedError)) throw err;
      problem = err.message;
    }
  }
  const output = await reconstruct(photos, new SiftFrontend(), mapping, report, events);
  if (problem) output.stats.warnings.unshift(`The LoMa matcher did not run (${problem}), so the weaker SIFT was used.`);
  return output;
}

let ready: ReturnType<typeof prepare>;
let listened = false;

self.onmessage = async ({ data }: MessageEvent<SfmRequest>) => {
  if ("setup" in data) {
    listened = data.setup.events;
    ready = prepare(data.setup);
    // The photos hear of it.
    ready.catch(() => undefined);
    return;
  }
  const events = listened ? new PipelineReporter((events, transfer) => post({ type: "events", events }, transfer)) : undefined;
  try {
    const output = await run(data.photos, ready, events);
    post({ type: "result", output }, [output.camerasBin.buffer, output.imagesBin.buffer, output.points3dBin.buffer]);
  } catch (err) {
    events?.flush();
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

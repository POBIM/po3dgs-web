// SPDX-License-Identifier: Apache-2.0
import "../resources/probe";
import { LomaGpu } from "../loma/gpu";
import { loadFiles, type ModelFile, type Stored } from "../loma/models";
import { Room, uploadWeights } from "../loma/net";
import { workerName } from "../resources/names";
import { photoWorkers, WorkerPool } from "../resources/pool";
import { fillModel, type FillOptions, type Filling } from "./fill";
import { type Model, readModel } from "./model";
import { DepthNet, largestBuffer, PATCH } from "./net";
import type { PhotoFile } from "./pictures";
import { type Task, type TaskAnswer, type Tasks, work } from "./tasks";
import { type View, viewsOf } from "./views";

export interface DepthRequest {
  files: Parameters<typeof readModel>[0];
  photos: ({ name: string } & PhotoFile)[];
  modelUrl: string;
  settings: DepthSettings;
}

/** How much a device can take. */
export interface DepthSettings extends Pick<FillOptions, "long" | "group" | "pictures" | "points"> {
  /** With more pictures than this the network looks at small pictures, or it would take too long. */
  few: number;
  /** Pixels along the longer side of the pictures that show where the points belong exactly; 0 to leave the points where the network has them. */
  fine: number;
}

export type DepthResponse =
  | { type: "loading"; done: number; total: number }
  | { type: "progress"; done: number; total: number }
  | { type: "result"; filling: Filling }
  | { type: "error"; message: string };

/** Pixels along the longer side of a small picture. */
const SMALL = 504;

const post = (message: DepthResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });

/** Shares the work for single photos and views among some threads, or does it here where these do not start. */
class Crew {
  private readonly threads: WorkerPool<Task, TaskAnswer>;
  private last: Promise<unknown> = Promise.resolve();

  constructor(photos: number) {
    this.threads = new WorkerPool(photoWorkers(photos), () => new Worker(new URL("./task.worker.ts", import.meta.url), { type: "module", name: workerName("depth") }));
  }

  /** What is asked is copied, so that it is still there when a thread crashes. */
  async do<K extends keyof Tasks>(kind: K, ask: Tasks[K]["ask"]): Promise<Tasks[K]["answer"]> {
    const task = { kind, ask } as Task;
    const answer = await this.threads.ask(task);
    if (answer && "error" in answer) throw new Error(answer.error);
    return (answer?.done ?? (await this.here(task))) as Tasks[K]["answer"];
  }

  /** One after the other, with a break before each for the graphics card to get its next work. */
  private here(task: Task) {
    const turn = this.last.then(() => new Promise((resume) => setTimeout(resume))).then(() => work(task));
    this.last = turn.catch(() => undefined);
    return turn;
  }

  dispose() {
    this.threads.dispose();
  }
}

/** The network for pictures of one size, and so many at a time, after the other. */
class Looker {
  private net: { key: string; made: Promise<DepthNet> } | null = null;

  private constructor(
    private readonly gpu: LomaGpu,
    private readonly weights: ReturnType<typeof uploadWeights>
  ) {}

  static async open(network: Stored<Uint8Array<ArrayBuffer>>): Promise<Looker> {
    const gpu = await LomaGpu.open();
    return new Looker(gpu, await gpu.run("load the depth network", async () => uploadWeights(gpu.device, network)));
  }

  /** The most photos, of those wanted, that fit into a buffer of this graphics card together. */
  fitting(wanted: number, { width, height }: View): number {
    const { maxBufferSize, maxStorageBufferBindingSize } = this.gpu.device.limits;
    let photos = wanted;
    while (photos > 1 && largestBuffer(photos, width / PATCH, height / PATCH) > Math.min(maxBufferSize, maxStorageBufferBindingSize)) photos--;
    return photos;
  }

  readonly look: FillOptions["look"] = (width, height, pictures, take) =>
    this.gpu.run("find the depth of the photos", async () => {
      const key = [pictures.length, width, height].join();
      if (this.net?.key !== key) {
        (await this.net?.made)?.destroy();
        this.net = { key, made: DepthNet.create(this.gpu.device, this.weights, pictures.length, width / PATCH, height / PATCH, new Room()) };
      }
      await (await this.net.made).run((i) => pictures[i], take);
    });

  close() {
    this.gpu.device.destroy();
  }
}

/** Fewer photos than this at a time are not worth another attempt. */
const FEWEST = 6;

async function fill(model: Model, { photos, settings }: DepthRequest, network: Stored<Uint8Array<ArrayBuffer>>): Promise<Filling> {
  const cuts = viewsOf(model.photos[0], 0, settings.long).length;
  const long = model.photos.length * cuts > settings.few ? SMALL : settings.long;
  const files = new Map(photos.map(({ name, file, mask }) => [name, { file, mask }]));
  const fileOf = ({ name }: { name: string }) => files.get(name)!;
  for (let group = settings.group; ; ) {
    const looker = await Looker.open(network);
    const crew = new Crew(model.photos.length);
    try {
      group = looker.fitting(group, viewsOf(model.photos[0], 0, long)[0]);
      return await fillModel(model, {
        ...settings,
        long,
        group,
        read: (photo, views) => crew.do("read", { photo, views, file: fileOf(photo) }),
        look: looker.look,
        fit: (job) => crew.do("fit", job),
        vote: (me, others) => crew.do("vote", { me, others }),
        fine: settings.fine
          ? {
              long: settings.fine,
              shades: (photo, views) => crew.do("shades", { photo, views, file: fileOf(photo) }),
              slide: (me, others, points) => crew.do("slide", { me, others, points }),
            }
          : undefined,
        onProgress: (done, total) => post({ type: "progress", done, total }),
      });
    } catch (error) {
      // Browsers do not say how much memory a graphics card has.
      group = Math.floor(group / 2);
      if (group < FEWEST) throw error;
    } finally {
      crew.dispose();
      looker.close();
    }
  }
}

self.onmessage = async ({ data: request }: MessageEvent<DepthRequest>) => {
  try {
    const base = new URL(request.modelUrl);
    const { manifest, data } = await loadFiles<{ network: Stored<ModelFile> }>(base, ({ network }) => network.parts, (done, total) => post({ type: "loading", done, total }));
    const filling = await fill(readModel(request.files), request, { index: manifest.network.index, parts: data });
    post({ type: "result", filling }, [filling.points.buffer, filling.colors.buffer]);
  } catch (error) {
    post({ type: "error", message: error instanceof Error ? error.message : String(error) });
  }
};

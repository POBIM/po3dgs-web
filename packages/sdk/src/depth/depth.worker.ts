// SPDX-License-Identifier: Apache-2.0
import "../resources/probe";
import { LomaGpu } from "../loma/gpu";
import { loadFiles, type ModelFile, type Stored } from "../loma/models";
import { Room, uploadWeights } from "../loma/net";
import { fillModel, type FillOptions, type Filling, type Picture } from "./fill";
import { type Model, type Photo, readModel } from "./model";
import { DepthNet, largestBuffer, PATCH } from "./net";
import { cutView, reduction, type View, viewsOf } from "./views";

export interface DepthRequest {
  files: Parameters<typeof readModel>[0];
  photos: { name: string; file: Blob; mask: Blob | null }[];
  modelUrl: string;
  settings: DepthSettings;
}

/** How much a device can take. */
export interface DepthSettings extends Pick<FillOptions, "long" | "group" | "pictures" | "points"> {
  /** With more pictures than this the network looks at small pictures, or it would take too long. */
  few: number;
}

export type DepthResponse =
  | { type: "loading"; done: number; total: number }
  | { type: "progress"; done: number; total: number }
  | { type: "result"; filling: Filling }
  | { type: "error"; message: string };

/** Pixels along the longer side of a small picture. */
const SMALL = 504;
/** Photos that are decoded at a time, and round pictures that are kept for their next cut. */
const AT_ONCE = 4;
/** Values of a mask from here on are kept. */
const KEPT = 254;

const post = (message: DepthResponse, transfer: Transferable[] = []) => self.postMessage(message, { transfer });

/** The picture at another size; a mask is not smoothed. */
async function draw(blob: Blob, width: number, height: number, smooth: boolean): Promise<ImageData> {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("The photo could not be read.");
  context.imageSmoothingEnabled = smooth;
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return context.getImageData(0, 0, width, height);
}

/** Reads what the network looks at from the photos and their masks. */
function reader(photos: DepthRequest["photos"]) {
  const files = new Map(photos.map((photo) => [photo.name, photo]));
  const kept = new Map<string, Promise<[ImageData, ImageData | null]>>();
  /** The mask of a pixel is its red. */
  const keepOf = (mask: ArrayLike<number>) => Uint8Array.from({ length: mask.length / 4 }, (_, i) => (mask[4 * i] >= KEPT ? 1 : 0));
  return async (view: View, photo: Photo): Promise<Picture> => {
    const { file, mask } = files.get(photo.name)!;
    const at = (width: number, height: number) => Promise.all([draw(file, width, height, true), mask ? draw(mask, width, height, false) : null]);
    if (!view.turn) {
      const [picture, masked] = await at(view.width, view.height);
      return { rgba: new Uint8Array(picture.data.buffer), keep: masked && keepOf(masked.data) };
    }
    // The cuts of a round picture follow each other.
    let round = kept.get(photo.name);
    if (!round) {
      const scale = reduction(photo, view);
      round = at(Math.round(photo.width * scale), Math.round(photo.height * scale));
      kept.set(photo.name, round);
      if (kept.size > AT_ONCE) kept.delete(kept.keys().next().value!);
    }
    const [picture, masked] = await round;
    return { rgba: cutView(picture, photo, view, 4), keep: masked && keepOf(cutView(masked, photo, view, 4, true)) };
  };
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
  for (let group = settings.group; ; ) {
    const looker = await Looker.open(network);
    try {
      group = looker.fitting(group, viewsOf(model.photos[0], 0, long)[0]);
      const read = reader(photos);
      return await fillModel(model, { ...settings, long, group, read, atOnce: AT_ONCE, look: looker.look, onProgress: (done, total) => post({ type: "progress", done, total }) });
    } catch (error) {
      // Browsers do not say how much memory a graphics card has.
      group = Math.floor(group / 2);
      if (group < FEWEST) throw error;
    } finally {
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

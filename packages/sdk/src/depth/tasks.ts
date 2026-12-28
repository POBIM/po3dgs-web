// SPDX-License-Identifier: Apache-2.0
/** The work for one photo or one of its views, which needs no graphics card and can be done in any thread. */
import { type Anchors, fitDepth } from "./fit";
import type { DepthMap } from "./net";
import { readPictures, type PhotoFile } from "./pictures";
import type { Photo } from "./model";
import { type Fine, fineOf, type Shown, slide, type Slid } from "./slide";
import { type Cloud, type Limits, type Seen, type Sheet, sheetOf, vote } from "./votes";
import type { View } from "./views";

export interface Picture {
  /** Red, green, blue and anything for every pixel of the view. */
  rgba: Uint8Array<ArrayBuffer>;
  /** 0 for pixels that show no scene, such as people and the sky. */
  keep: Uint8Array<ArrayBuffer> | null;
}

export interface FitJob {
  view: View;
  anchors: Anchors;
  map: DepthMap;
  picture: Picture;
  limits: Limits;
}

/** Brings the depth of a view to where the measured points are. */
export function fit({ view, anchors, map, picture, limits }: FitJob): Sheet {
  fitDepth(map.depth, view.width, view.height, anchors);
  return sheetOf(map.depth, map.confidence, picture.rgba, picture.keep, view, limits);
}

export interface Tasks {
  read: { ask: { photo: Photo; views: View[]; file: PhotoFile }; answer: Picture[] };
  fit: { ask: FitJob; answer: Sheet };
  vote: { ask: { me: Seen<Sheet>; others: Seen[] }; answer: Cloud };
  /** The brightness of some views, for `slide`. */
  shades: { ask: { photo: Photo; views: View[]; file: PhotoFile }; answer: Fine[] };
  slide: { ask: { me: Shown<Sheet>; others: Shown[]; points: Float32Array }; answer: Slid };
}

export type Task = { [K in keyof Tasks]: { kind: K; ask: Tasks[K]["ask"] } }[keyof Tasks];
export type TaskAnswer = { done: Tasks[keyof Tasks]["answer"] } | { error: string };

export async function work(task: Task): Promise<Tasks[keyof Tasks]["answer"]> {
  switch (task.kind) {
    case "read":
      return readPictures(task.ask.photo, task.ask.views, task.ask.file);
    case "fit":
      return fit(task.ask);
    case "vote":
      return vote(task.ask.me, task.ask.others);
    case "shades": {
      const { photo, views, file } = task.ask;
      return (await readPictures(photo, views, file)).map(({ rgba }, i) => fineOf(rgba, views[i].width, views[i].height));
    }
    case "slide":
      return slide(task.ask.me, task.ask.others, task.ask.points);
  }
}

/** The memory of an answer that can be handed over without a copy. */
export function memoryOf(answer: Tasks[keyof Tasks]["answer"]): ArrayBuffer[] {
  const parts = Array.isArray(answer) ? answer.flatMap((some) => ("rgba" in some ? [some.rgba, some.keep] : [some.half.data, some.full.data])) : Object.values(answer);
  return parts.flatMap((part) => (ArrayBuffer.isView(part) && part.buffer instanceof ArrayBuffer ? [part.buffer] : []));
}

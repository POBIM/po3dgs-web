// SPDX-License-Identifier: Apache-2.0
/**
 * Fills a model up with points: a network tells the depth of every pixel, the points that the mapper
 * measured say how far that is, and only what several photos agree on is kept.
 */
import { fitDepth, nearest } from "./fit";
import { choosePhotos, groupViews, overlaps, seenBy, witnesses } from "./groups";
import type { Model, Photo } from "./model";
import type { DepthMap } from "./net";
import { APART, Cloud, quantile, type Sheet, sheetOf, thin, vote } from "./votes";
import { type View, viewsOf } from "./views";

export interface Picture {
  /** Red, green, blue and anything for every pixel of the view. */
  rgba: Uint8Array<ArrayBuffer>;
  /** 0 for pixels that show no scene, such as people and the sky. */
  keep: Uint8Array | null;
}

export interface FillOptions {
  /** Pixels along the longer side of what the network looks at. */
  long: number;
  /** Photos that it looks at together. */
  group: number;
  /** Pictures that are looked at at all, of round photos their cuts; more only take longer. */
  pictures: number;
  /** Points that are added at most. */
  points: number;
  read(view: View, photo: Photo): Promise<Picture>;
  /** Pictures that are read at a time. */
  atOnce?: number;
  /** Gives the depth of one picture after the other to `take`. */
  look(width: number, height: number, pictures: Uint8Array<ArrayBuffer>[], take: (i: number, map: DepthMap) => void): Promise<void>;
  onProgress?(done: number, total: number): void;
  signal?: AbortSignal;
}

export interface Filling {
  /** Three numbers for each point. */
  points: Float32Array;
  colors: Uint8Array;
  /** Pictures that the network looked at, and those it could be told the distance of. */
  views: number;
  fitted: number;
}

/** Fewer points than this do not tell how far a picture is. */
const LEAST = 24;
/** Share of the pixels of a group that the network is the least sure of, which become no points. */
const UNSURE = 0.2;
/** How much farther than nearly all points of a photo its surfaces may be. */
const BEYOND = 2;
/** Photos that a photo is compared with. */
const WITNESSES = 20;

export async function fillModel(model: Model, options: FillOptions): Promise<Filling> {
  const { long, group: size, read, look, atOnce = 1, onProgress, signal } = options;
  const cuts = viewsOf(model.photos[0], 0, long).length;
  const all = choosePhotos(model, Math.ceil(options.pictures / cuts)).flatMap((i) => viewsOf(model.photos[i], i, long));
  const places = seenBy(model, all);
  const used = all.map((_, i) => i).filter((i) => places[i].z.length >= LEAST);
  const views = used.map((i) => all[i]);
  const seen = used.map((i) => places[i]);
  const overlap = overlaps(model, views, seen);
  const sheets: (Sheet | null)[] = views.map(() => null);

  const sizes = new Map<string, number[]>();
  views.forEach(({ width, height }, i) => sizes.set(`${width}x${height}`, [...(sizes.get(`${width}x${height}`) ?? []), i]));
  const groups = [...sizes.values()].flatMap((among) => groupViews(overlap, among, size));
  let done = 0;
  const step = async () => {
    onProgress?.(++done, 2 * views.length);
    // So that a message to stop gets through, and the graphics card gets its next work.
    await new Promise((resume) => setTimeout(resume));
    signal?.throwIfAborted();
  };

  const fit = async (members: number[], pictures: Picture[], maps: DepthMap[]) => {
    const sure = quantile(maps.flatMap(({ confidence }) => Array.from({ length: 4096 }, (_, i) => confidence[Math.floor(((i + 0.5) * confidence.length) / 4096)])), UNSURE);
    for (const [k, i] of members.entries()) {
      const { depth, confidence } = maps[k];
      const { width, height } = views[i];
      const anchors = nearest(seen[i], width);
      fitDepth(depth, width, height, anchors);
      sheets[i] = sheetOf(depth, confidence, pictures[k].rgba, pictures[k].keep, views[i], { confidence: sure, far: BEYOND * quantile(anchors.z, 0.98) });
      await step();
    }
  };
  // While the graphics card looks at a group, the one before is fitted.
  let fitting = Promise.resolve();
  for (const { views: members, own } of groups) {
    const pictures: Picture[] = [];
    for (let from = 0; from < members.length; from += atOnce) {
      pictures.push(...(await Promise.all(members.slice(from, from + atOnce).map((i) => read(views[i], model.photos[views[i].photo])))));
      signal?.throwIfAborted();
    }
    const maps: DepthMap[] = [];
    const looking = look(views[members[0]].width, views[members[0]].height, pictures.map((p) => p.rgba), (i, map) => void (i < own && (maps[i] = map)));
    await Promise.all([looking, fitting]);
    fitting = fit(members.slice(0, own), pictures, maps);
    fitting.catch(() => undefined);
  }
  await fitting;

  const others = witnesses(overlaps(model, views, seen, APART), WITNESSES);
  const cloud = new Cloud();
  for (let i = 0; i < views.length; i++) {
    vote(views, sheets, i, others[i], cloud);
    await step();
  }
  const kept = thin(cloud, model.points, options.points);
  const points = new Float32Array(3 * kept.length);
  const colors = new Uint8Array(3 * kept.length);
  kept.forEach((from, to) => {
    points.set(cloud.points.subarray(3 * from, 3 * from + 3), 3 * to);
    colors.set(cloud.colors.subarray(3 * from, 3 * from + 3), 3 * to);
  });
  return { points, colors, views: all.length, fitted: views.length };
}

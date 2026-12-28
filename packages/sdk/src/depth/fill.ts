// SPDX-License-Identifier: Apache-2.0
/**
 * Fills a model up with points: a network tells the depth of every pixel, the points that the mapper
 * measured say how far that is, and only what several photos agree on is kept.
 */
import { nearest } from "./fit";
import { choosePhotos, groupViews, overlaps, seenBy, witnesses } from "./groups";
import type { Model, Photo } from "./model";
import type { DepthMap } from "./net";
import type { FitJob, Picture } from "./tasks";
import { APART, type Cloud, join, quantile, type Seen, type Sheet, thin } from "./votes";
import { type View, viewsOf } from "./views";

export interface FillOptions {
  /** Pixels along the longer side of what the network looks at. */
  long: number;
  /** Photos that it looks at together. */
  group: number;
  /** Pictures that are looked at at all, of round photos their cuts; more only take longer. */
  pictures: number;
  /** Points that are added at most. */
  points: number;
  /** Reads some views of a photo. */
  read(photo: Photo, views: View[]): Promise<Picture[]>;
  /** Gives the depth of one picture after the other to `take`. */
  look(width: number, height: number, pictures: Uint8Array<ArrayBuffer>[], take: (i: number, map: DepthMap) => void): Promise<void>;
  /** `fit` and `vote` of `tasks.ts` and `votes.ts`, in another thread perhaps. */
  fit(job: FitJob): Promise<Sheet>;
  vote(me: Seen<Sheet>, others: Seen[]): Promise<Cloud>;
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
  const { long, group: size, look, onProgress, signal } = options;
  const cuts = viewsOf(model.photos[0], 0, long).length;
  const all = choosePhotos(model, Math.ceil(options.pictures / cuts)).flatMap((i) => viewsOf(model.photos[i], i, long));
  const places = seenBy(model, all);
  const used = all.map((_, i) => i).filter((i) => places[i].z.length >= LEAST);
  const views = used.map((i) => all[i]);
  const seen = used.map((i) => places[i]);
  const overlap = overlaps(model, views, seen);
  const sheets: Sheet[] = [];

  const sizes = new Map<string, number[]>();
  views.forEach(({ width, height }, i) => sizes.set(`${width}x${height}`, [...(sizes.get(`${width}x${height}`) ?? []), i]));
  const groups = [...sizes.values()].flatMap((among) => groupViews(overlap, among, size));
  let done = 0;
  const step = () => {
    signal?.throwIfAborted();
    onProgress?.(++done, 2 * views.length);
    signal?.throwIfAborted();
  };

  const read = async (members: number[]): Promise<Picture[]> => {
    const pictures: Picture[] = [];
    const photos = new Map<number, number[]>();
    members.forEach((i, k) => photos.set(views[i].photo, [...(photos.get(views[i].photo) ?? []), k]));
    await Promise.all(
      Array.from(photos, async ([photo, places]) => {
        const some = await options.read(model.photos[photo], places.map((k) => views[members[k]]));
        places.forEach((k, n) => (pictures[k] = some[n]));
      })
    );
    return pictures;
  };
  const fit = async (members: number[], pictures: Picture[], maps: DepthMap[]) => {
    const confidence = quantile(maps.flatMap(({ confidence }) => Array.from({ length: 4096 }, (_, i) => confidence[Math.floor(((i + 0.5) * confidence.length) / 4096)])), UNSURE);
    await Promise.all(
      members.map(async (i, k) => {
        const anchors = nearest(seen[i], views[i].width);
        sheets[i] = await options.fit({ view: views[i], anchors, map: maps[k], picture: pictures[k], limits: { confidence, far: BEYOND * quantile(anchors.z, 0.98) } });
        step();
      })
    );
  };
  /** Work that goes on beside the graphics card's; if it fails, that shows when it is waited for. */
  const beside = <T>(work: Promise<T>): Promise<T> => {
    work.catch(() => undefined);
    return work;
  };
  // While the graphics card looks at a group, the next one is read and the one before is fitted.
  let reading = groups.length ? beside(read(groups[0].views)) : null;
  let fitting = Promise.resolve();
  for (const [g, { views: members, own }] of groups.entries()) {
    const pictures = await reading!;
    signal?.throwIfAborted();
    reading = g + 1 < groups.length ? beside(read(groups[g + 1].views)) : null;
    const maps: DepthMap[] = [];
    const { width, height } = views[members[0]];
    await look(width, height, pictures.map((p) => p.rgba), (i, map) => void (i < own && (maps[i] = map)));
    await fitting;
    fitting = beside(fit(members.slice(0, own), pictures, maps));
  }
  await fitting;

  const others = witnesses(overlaps(model, views, seen, APART), WITNESSES);
  const surface = (i: number): Seen => ({ view: views[i], sheet: { inverse: sheets[i].inverse, unit: sheets[i].unit } });
  const cloud = join(
    await Promise.all(
      views.map(async (view, i) => {
        const some = await options.vote({ view, sheet: sheets[i] }, others[i].map(surface));
        step();
        return some;
      })
    )
  );
  const kept = thin(cloud, model.points, options.points);
  const points = new Float32Array(3 * kept.length);
  const colors = new Uint8Array(3 * kept.length);
  kept.forEach((from, to) => {
    points.set(cloud.points.subarray(3 * from, 3 * from + 3), 3 * to);
    colors.set(cloud.colors.subarray(3 * from, 3 * from + 3), 3 * to);
  });
  return { points, colors, views: all.length, fitted: views.length };
}

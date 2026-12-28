// SPDX-License-Identifier: Apache-2.0
/**
 * Fills a model up with points: a network tells the depth of every pixel, the points that the mapper
 * measured say how far that is, and only what several photos agree on is kept.
 */
import { nearest } from "./fit";
import { choosePhotos, groupViews, overlaps, seenBy, witnesses } from "./groups";
import type { Model, Photo } from "./model";
import type { DepthMap } from "./net";
import { type Fine, settle, type Shown, type Slid } from "./slide";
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
  /** Slides the points to where the photos agree at `long` pixels along the longer side, see `slide.ts`; they stay without it. */
  fine?: {
    long: number;
    shades(photo: Photo, views: View[]): Promise<Fine[]>;
    slide(me: Shown<Sheet>, others: Shown[], points: Float32Array): Promise<Slid>;
  };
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
  /** Points that were moved to where the photos themselves see them. */
  moved: number;
  /** Why none were, if that went wrong. */
  unmoved?: string;
}

/** Fewer points than this do not tell how far a picture is. */
const LEAST = 24;
/** Share of the pixels of a group that the network is the least sure of, which become no points. */
const UNSURE = 0.2;
/** How much farther than nearly all points of a photo its surfaces may be. */
const BEYOND = 2;
/** Photos that a photo is compared with. */
const WITNESSES = 20;
/** Photos that its points are looked for in, and from how many degrees apart they see the same. */
const [PARTNERS, SIDEWAYS] = [12, 3];
/** Bytes that the brightness of all pictures may take. */
const SHADES = 500e6;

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
    onProgress?.(++done, (options.fine ? 4 : 2) * views.length);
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
  const clouds = await Promise.all(
    views.map(async (view, i) => {
      const some = await options.vote({ view, sheet: sheets[i] }, others[i].map(surface));
      step();
      return some;
    })
  );
  const cloud = join(clouds);
  const kept = thin(cloud, model.points, options.points);
  const points = new Float32Array(3 * kept.length);
  const colors = new Uint8Array(3 * kept.length);
  kept.forEach((from, to) => {
    points.set(cloud.points.subarray(3 * from, 3 * from + 3), 3 * to);
    colors.set(cloud.colors.subarray(3 * from, 3 * from + 3), 3 * to);
  });

  /** Moves the points to where the photos see them, and returns how many. */
  const settled = async ({ long, shades, slide }: NonNullable<FillOptions["fine"]>): Promise<number> => {
    const large = largeViews(model, views, long);
    const of = new Map<number, number[]>();
    views.forEach(({ photo }, i) => of.set(photo, [...(of.get(photo) ?? []), i]));
    const fine: Fine[] = [];
    await Promise.all(
      Array.from(of, async ([photo, members]) => {
        const some = await shades(model.photos[photo], members.map((i) => large[i]));
        members.forEach((i, k) => {
          fine[i] = some[k];
          step();
        });
      })
    );
    const partners = witnesses(overlaps(model, views, seen, SIDEWAYS), PARTNERS);
    const slid = { shifts: new Float32Array(kept.length), normals: new Float32Array(3 * kept.length) };
    const rays = new Float32Array(3 * kept.length);
    // The points of a view lie one after the other.
    let [first, last, end] = [0, 0, 0];
    const parts = views.map((_, i) => {
      end += clouds[i].votes.length;
      for (first = last; last < kept.length && kept[last] < end; ) last++;
      return [first, last];
    });
    await Promise.all(
      views.map(async (view, i) => {
        const [from, to] = parts[i];
        for (let k = 3 * from; k < 3 * to; k++) rays[k] = points[k] - view.center[k % 3];
        const { shifts, normals } = await slide({ view, sheet: sheets[i], fine: fine[i] }, partners[i].map((k) => ({ ...surface(k), fine: fine[k] })), points.slice(3 * from, 3 * to));
        slid.shifts.set(shifts, from);
        slid.normals.set(normals, 3 * from);
        step();
      })
    );
    return settle(points, rays, slid);
  };
  const filling: Filling = { points, colors, views: all.length, fitted: views.length, moved: 0 };
  if (!options.fine || !kept.length) return filling;
  try {
    return { ...filling, moved: await settled(options.fine) };
  } catch (error) {
    signal?.throwIfAborted();
    // They are good points without it.
    return { ...filling, unmoved: error instanceof Error ? error.message : String(error) };
  }
}

/** The views, larger: no larger than the photos are or than there is memory for. */
function largeViews(model: Model, views: View[], long: number): View[] {
  const { photo, width, height, fx } = views[0];
  const side = Math.max(width, height);
  const { params } = model.photos[photo];
  const most = Math.min(long, (side * params[0]) / fx, side * Math.sqrt(SHADES / 1.25 / (views.length * width * height)));
  const at = new Map<number, View[]>();
  return views.map((view) => {
    if (!at.has(view.photo)) at.set(view.photo, viewsOf(model.photos[view.photo], view.photo, most));
    const large = at.get(view.photo)!;
    return large.find(({ turn }) => !turn || turn.every((value, k) => value === view.turn![k]))!;
  });
}

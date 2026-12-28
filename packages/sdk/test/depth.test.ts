// SPDX-License-Identifier: Apache-2.0
import "./resolve-ts.ts";
import assert from "node:assert/strict";
import { test } from "node:test";
import type { FillOptions } from "../src/depth/fill.ts";
import type { Tasks } from "../src/depth/tasks.ts";
import type { View } from "../src/depth/views.ts";

const { readModel, withPoints } = await import("../src/depth/model.ts");
const { cutView, sizeFor, viewsOf } = await import("../src/depth/views.ts");
const { groupViews } = await import("../src/depth/groups.ts");
const { fitDepth } = await import("../src/depth/fit.ts");
const { fillModel } = await import("../src/depth/fill.ts");
const { fineOf, settle, slide } = await import("../src/depth/slide.ts");
const { addDepthPoints } = await import("../src/depth/index.ts");
const { memoryOf, work } = await import("../src/depth/tasks.ts");
const { mapOfSaved } = await import("../src/sfm/saved.ts");

type Vector = [number, number, number];
interface Place {
  /** How far the camera is turned around its y axis. */
  yaw: number;
  center: Vector;
}

const PINHOLE = { kind: 1, width: 420, height: 280, params: [300, 300, 210, 140] };
/** A lens that sees 190 degrees, and bends nothing beyond that. */
const FISHEYE = { kind: 5, width: 640, height: 640, params: [190, 190, 320, 320, 0, 0, 0, 0] };

/** The three files of a model whose photos all see all points that lie before them. */
function files(camera: typeof PINHOLE, places: Place[], points: Vector[]) {
  const bytes = (size: number, write: (view: DataView, out: Uint8Array) => void) => {
    const out = new Uint8Array(size);
    write(new DataView(out.buffer), out);
    return out;
  };
  const track = places.length;
  return {
    camerasBin: bytes(32 + 8 * camera.params.length, (view) => {
      view.setBigUint64(0, 1n, true);
      view.setInt32(8, 1, true);
      view.setInt32(12, camera.kind, true);
      view.setBigUint64(16, BigInt(camera.width), true);
      view.setBigUint64(24, BigInt(camera.height), true);
      camera.params.forEach((value, i) => view.setFloat64(32 + 8 * i, value, true));
    }),
    imagesBin: bytes(8 + places.length * 78, (view, out) => {
      view.setBigUint64(0, BigInt(places.length), true);
      places.forEach(({ yaw, center: [x, y, z] }, i) => {
        const at = 8 + 78 * i;
        const [s, c] = [Math.sin(yaw), Math.cos(yaw)];
        view.setInt32(at, 10 + i, true);
        // The camera looks along (sin yaw, 0, cos yaw) of the world.
        [Math.cos(yaw / 2), 0, -Math.sin(yaw / 2), 0, -(c * x - s * z), -y, -(s * x + c * z)].forEach((value, k) => view.setFloat64(at + 4 + 8 * k, value, true));
        view.setInt32(at + 60, 1, true);
        out.set(new TextEncoder().encode(`${i}.jpg`), at + 64);
      });
    }),
    points3dBin: bytes(8 + points.length * (51 + 8 * track), (view, out) => {
      view.setBigUint64(0, BigInt(points.length), true);
      points.forEach((point, i) => {
        const at = 8 + i * (51 + 8 * track);
        view.setBigUint64(at, BigInt(i + 1), true);
        point.forEach((value, k) => view.setFloat64(at + 8 + 8 * k, value, true));
        out.set([200, 100, 50], at + 32);
        view.setFloat64(at + 35, 0.5, true);
        view.setBigUint64(at + 43, BigInt(track), true);
        places.forEach((_, k) => view.setInt32(at + 51 + 8 * k, 10 + k, true));
      });
    }),
  };
}

const WALL = 4;
/** How far the wall at z = 4 is from the camera of a view, along its axis, in every pixel. */
function wallDepth({ width, height, fx, fy, cx, cy, rotation: r, center }: View): Float32Array {
  return Float32Array.from({ length: width * height }, (_, i) => {
    const x = ((i % width) + 0.5 - cx) / fx;
    const y = (Math.floor(i / width) + 0.5 - cy) / fy;
    const ahead = r[2] * x + r[5] * y + r[8];
    return ahead > 0.02 ? (WALL - center[2]) / ahead : 200;
  });
}

/** Few points on the wall, at places that do not repeat. */
const onWall = (count: number, reach: number): Vector[] =>
  Array.from({ length: count }, (_, i) => [reach * (((i * 0.618034) % 1) * 2 - 1), reach * 0.7 * (((i * 0.754878) % 1) * 2 - 1), WALL]);

const places: Place[] = [-0.6, -0.2, 0.2, 0.6].map((x) => ({ yaw: -x / 8, center: [x, 0, 0] }));
/** Farther apart, to measure a depth from. */
const wide: Place[] = [-1.2, -0.4, 0.4, 1.2].map((x) => ({ yaw: -x / 5, center: [x, 0, 0] }));

/** Fills the model of the wall with a network that is as wrong about distances as a real one: `wrong` changes each picture's. */
async function fillWall(
  camera: typeof PINHOLE,
  settings: Partial<FillOptions> = {},
  wrong = (depth: number, _view: number, _pixel: number) => depth,
  keep?: (pixel: number) => number,
  from = places
) {
  const model = readModel(files(camera, from, onWall(300, 2)));
  const views = model.photos.flatMap((photo, i) => viewsOf(photo, i, 280));
  const asked: View[] = [];
  let steps: [number, number] = [0, 0];
  const filling = await fillModel(model, {
    long: 280, group: 8, pictures: 100, points: 1e6,
    // Each picture is as red as its number says.
    read: async (_photo, some) =>
      some.map((view) => {
        const pixels = view.width * view.height;
        return { rgba: new Uint8Array(pixels * 4).fill(views.findIndex((v) => v.photo === view.photo && String(v.rotation) === String(view.rotation))), keep: keep ? Uint8Array.from({ length: pixels }, (_, i) => keep(i)) : null };
      }),
    fit: (job) => work({ kind: "fit", ask: job }) as Promise<Tasks["fit"]["answer"]>,
    vote: (me, others) => work({ kind: "vote", ask: { me, others } }) as Promise<Tasks["vote"]["answer"]>,
    look: async (width, height, pictures, take) => {
      pictures.forEach(([number], i) => {
        const view = views[number];
        asked.push(view);
        take(i, { depth: wallDepth(view).map((depth, pixel) => wrong(depth, number, pixel)), confidence: new Float32Array(width * height).fill(2) });
      });
    },
    onProgress: (done, total) => (steps = [done, total]),
    ...settings,
  });
  return { ...filling, steps, asked: asked.length, off: Array.from(filling.points).filter((_, i) => i % 3 === 2).map((z) => Math.abs(z - WALL)) };
}

test("a COLMAP model gives its photos and points, and takes more points", () => {
  const given = files(PINHOLE, places, onWall(5, 1));
  const model = readModel(given);
  assert.deepEqual(model.photos.map((p) => p.name), ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]);
  assert.deepEqual(model.photos[2].params, PINHOLE.params);
  assert.deepEqual([...model.first], [0, 4, 8, 12, 16, 20]);
  assert.deepEqual([...model.seen.subarray(4, 8)], [0, 1, 2, 3]);
  const [view] = viewsOf(model.photos[3], 3, 420);
  assert.ok(view.center.every((x, k) => Math.abs(x - places[3].center[k]) < 1e-12), String(view.center));

  const more = withPoints(given.points3dBin, [1, 2, 3, 4, 5, 6], Uint8Array.of(7, 8, 9, 10, 11, 12));
  const again = readModel({ ...given, points3dBin: more });
  assert.deepEqual([...again.points.subarray(0, 15)], [...model.points]);
  assert.deepEqual([...again.points.subarray(15)], [1, 2, 3, 4, 5, 6]);
  assert.deepEqual([...again.first], [0, 4, 8, 12, 16, 20, 20, 20]);
  const end = new DataView(more.buffer, given.points3dBin.length);
  assert.deepEqual([end.getBigUint64(0, true), end.getBigUint64(51, true)], [6n, 7n]);
  // Nobody measured them, which the trainer tells by an error of 0.
  assert.equal(end.getFloat64(35, true), 0);
});

test("pictures for the network are made of whole patches", () => {
  assert.deepEqual(sizeFor(4000, 3000, 504), [504, 378]);
  assert.deepEqual(sizeFor(3000, 4001, 504), [378, 504]);
  assert.deepEqual(sizeFor(5000, 10, 504), [504, 14]);
});

test("the cuts of a round picture show what lies in their direction", () => {
  const photo = readModel(files(FISHEYE, [{ yaw: 0.4, center: [1, 2, 3] }], [])).photos[0];
  const cuts = viewsOf(photo, 0, 280);
  assert.equal(cuts.length, 4);
  // A picture whose colours are the direction of each pixel.
  const data = new Uint8ClampedArray(640 * 640 * 4);
  for (let i = 0; i < 640 * 640; i++) {
    const [x, y] = [(i % 640) + 0.5 - 320, Math.floor(i / 640) + 0.5 - 320];
    const off = Math.hypot(x, y);
    const t = off / 190;
    data.set([(Math.sin(t) * x) / off, (Math.sin(t) * y) / off, Math.cos(t), 1].map((v) => 127.5 * (v + 1)), 4 * i);
  }
  for (const view of cuts) {
    assert.ok(view.center.every((x, k) => Math.abs(x - [1, 2, 3][k]) < 1e-12));
    const cut = cutView({ data, width: 640, height: 640 }, photo, view, 4);
    for (const [u, v] of [[10, 12], [view.width >> 1, view.height >> 1], [view.width - 9, 30]]) {
      const ray = [(u + 0.5 - view.cx) / view.fx, (v + 0.5 - view.cy) / view.fy, 1];
      // Through the world, as the votes do it: out of the view, and into the camera.
      const world = [0, 1, 2].map((k) => ray.reduce((sum, value, row) => sum + view.rotation[3 * row + k] * value, 0));
      const local = [0, 1, 2].map((row) => world.reduce((sum, value, k) => sum + photo.rotation[3 * row + k] * value, 0));
      const length = Math.hypot(...local);
      const seen = cut.subarray(4 * (v * view.width + u));
      if (Math.acos(local[2] / length) * 190 > 318) continue; // past the rim
      local.forEach((value, k) => assert.ok(Math.abs(seen[k] / 127.5 - 1 - value / length) < 0.02, `${u} ${v}: ${k}`));
    }
  }
  // A mask is not mixed: the corner of the picture is dark, and stays so.
  const mask = Uint8Array.from({ length: 640 * 640 }, (_, i) => (Math.hypot((i % 640) - 319.5, Math.floor(i / 640) - 319.5) < 300 ? 255 : 0));
  assert.deepEqual([...new Set(cutView({ data: mask, width: 640, height: 640 }, photo, cuts[0], 1, true))].sort((a, b) => a - b), [0, 255]);
});

test("every view is in one group, and small groups get guests", () => {
  const n = 23;
  // A walk: near ones see the same.
  const overlap = Float32Array.from({ length: n * n }, (_, i) => Math.max(0, 6 - Math.abs((i % n) - Math.floor(i / n))));
  const among = Array.from({ length: n }, (_, i) => i);
  const groups = groupViews(overlap, among, 8);
  assert.equal(groups.length, 3);
  assert.deepEqual(groups.flatMap(({ views, own }) => views.slice(0, own)).sort((a, b) => a - b), among);
  for (const { views } of groups) {
    assert.equal(views.length, 8);
    assert.equal(new Set(views).size, 8);
    assert.ok(Math.max(...views) - Math.min(...views) < 14, String(views));
  }
  assert.deepEqual(groupViews(overlap, among, 40).map(({ own }) => own), [n]);
});

test("a depth is brought to where the measured points are", () => {
  const [width, height] = [140, 98];
  const truth = (u: number, v: number) => 3 + u / 70 + Math.sin(v / 30);
  // The network has another scale, starts elsewhere, and bends a little.
  const depth = Float32Array.from({ length: width * height }, (_, i) => 0.4 * truth(i % width, Math.floor(i / width)) * (1 + 0.04 * Math.sin((i % width) / 40)) - 0.2);
  const count = 400;
  const u = Float32Array.from({ length: count }, (_, i) => ((i * 0.618034) % 1) * width);
  const v = Float32Array.from({ length: count }, (_, i) => ((i * 0.754878) % 1) * height);
  const z = Float32Array.from({ length: count }, (_, i) => (i % 25 === 0 ? 9 : truth(Math.floor(u[i]), Math.floor(v[i])))); // a few are wrong
  assert.ok(fitDepth(depth, width, height, { u, v, z }) < 0.01);
  const off = Array.from(depth, (d, i) => Math.abs(d / truth(i % width, Math.floor(i / width)) - 1)).sort((a, b) => a - b);
  // The correction is stiff, so that single wrong points do not bend it: most of the bend is gone, not all.
  assert.ok(off[off.length >> 1] < 0.01 && off[Math.floor(0.95 * off.length)] < 0.04, `${off[off.length >> 1]} ${off[Math.floor(0.95 * off.length)]}`);
});

test("a wall with few points is filled, whatever scale the network has", async () => {
  const { points, colors, off, views, fitted, steps } = await fillWall(PINHOLE, {}, (depth, view) => (0.3 + 0.1 * view) * depth + 0.05);
  assert.deepEqual([views, fitted, steps], [4, 4, [8, 8]]);
  assert.ok(points.length / 3 > 5000, String(points.length / 3));
  assert.equal(colors.length, points.length);
  assert.ok(Math.max(...off) < 0.02, String(Math.max(...off)));
  assert.ok((await fillWall(PINHOLE, { points: 700 })).points.length / 3 <= 700);
});

test("the round pictures of a 360 degree camera fill the wall too", async () => {
  const { points, off, views, fitted } = await fillWall(FISHEYE, {}, (depth) => 0.5 * depth);
  assert.equal(views, 16);
  assert.equal((await fillWall(FISHEYE, { pictures: 9 })).views, 12); // whole photos
  assert.ok(fitted >= 8, String(fitted));
  assert.ok(points.length / 3 > 3000, String(points.length / 3));
  assert.ok(off.sort((a, b) => a - b)[Math.floor(0.99 * off.length)] < 0.03);
});

/** What the wall looks like: a pattern up to x = 0 and nothing from there on. */
const paint = (x: number, y: number) => (x > 0 ? 128 : 128 + 40 * Math.sin(150 * x + 3 * Math.sin(7 * y)) + 40 * Math.sin(130 * y + 2 * Math.sin(9 * x)) + 30 * Math.sin(83 * x - 91 * y));

/** The picture of the wall in a view. */
function wallPicture(view: View): Uint8Array {
  const { width, fx, fy, cx, cy, rotation: r, center } = view;
  const out = new Uint8Array(4 * width * view.height);
  wallDepth(view).forEach((d, i) => {
    const [a, b] = [(((i % width) + 0.5 - cx) / fx) * d, ((Math.floor(i / width) + 0.5 - cy) / fy) * d];
    out.fill(paint(center[0] + r[0] * a + r[3] * b + r[6] * d, center[1] + r[1] * a + r[4] * b + r[7] * d), 4 * i, 4 * i + 4);
  });
  return out;
}

test("points slide to where the photos agree, and take those beside them along", () => {
  const model = readModel(files(PINHOLE, wide, onWall(30, 2)));
  // The network has the wall 1 % too far away in all photos.
  const shown = model.photos.map((photo, i) => {
    const [view] = viewsOf(photo, i, 280);
    const [large] = viewsOf(photo, i, 1120);
    const unit = 65535;
    const inverse = Uint16Array.from(wallDepth(view), (d) => unit / (1.01 * d));
    return { view, sheet: { inverse, unit, colors: new Uint8Array(0) }, fine: fineOf(wallPicture(large), large.width, large.height) };
  });
  const [, me] = shown;
  const [ox, , oz] = me.view.center;
  // On the rays of points of the wall: with the pattern, just beside it, and far from it.
  const on = (x: number, y: number): Vector => [ox + 1.01 * (x - ox), 1.01 * y, oz + 1.01 * (WALL - oz)];
  const [marked, beside, away] = [[-1, -0.1], [0.1, 0.3], [1.3, 1.6]].map(([from, to]) => Array.from({ length: 200 }, (_, i) => on(from + ((i * 0.618034) % 1) * (to - from), ((i * 0.754878) % 1) - 0.5)));
  const points = Float32Array.from([marked, beside, away].flat(2));
  const slid = slide(me, shown.filter((other) => other !== me), points);
  const placed = Array.from(slid.shifts.subarray(0, 200)).filter((shift) => shift);
  assert.ok(placed.length > 100, String(placed.length));
  assert.ok(placed.every((shift) => Math.abs(shift + 0.01) < 0.002), String(placed));
  assert.ok(slid.shifts.subarray(200).every((shift) => shift === 0), "nothing to go by");
  for (let i = 0; i < 600; i++) assert.ok(Math.abs(slid.normals[3 * i + 2]) > 0.995, "the wall faces the photos");

  const before = points.slice();
  const moved = settle(points, points.map((value, i) => value - me.view.center[i % 3]), slid);
  const off = (from: number) => Array.from({ length: 200 }, (_, i) => Math.abs(points[3 * (from + i) + 2] - WALL)).sort((a, b) => a - b);
  assert.ok(off(0)[190] < 0.008 && off(200)[190] < 0.008, `${off(0)[190]} ${off(200)[190]}`);
  assert.deepEqual(points.subarray(1200), before.subarray(1200), "too far from any that is known");
  assert.equal(moved, 400);
});

test("the photos put right what the network has wrong", async () => {
  const ripple = (depth: number, _view: number, pixel: number) => depth * (1 + 0.008 * Math.sin((pixel % 280) / 14));
  const rough = await fillWall(PINHOLE, {}, ripple, undefined, wide);
  const fine: FillOptions["fine"] = {
    long: 1120,
    shades: async (_photo, views) => views.map((view) => fineOf(wallPicture(view), view.width, view.height)),
    slide: (me, others, points) => work({ kind: "slide", ask: { me, others, points } }) as Promise<Tasks["slide"]["answer"]>,
  };
  const good = await fillWall(PINHOLE, { fine }, ripple, undefined, wide);
  assert.deepEqual([rough.steps, good.steps, rough.moved], [[8, 8], [16, 16], 0]);
  assert.equal(good.points.length, rough.points.length);
  assert.ok(good.moved > good.points.length / 3 / 4, String(good.moved));
  // Where the wall has its pattern and all photos see it.
  const [now, then] = [good, rough].map(({ points, off }) => {
    const some = off.filter((_, i) => points[3 * i] > -1.2 && points[3 * i] < -0.1).sort((a, b) => a - b);
    return some[some.length >> 1];
  });
  assert.ok(now < then / 2, `${now}, before ${then}`);

  // When that goes wrong the points stay as they were, unless the job was stopped.
  const failing = { ...fine, shades: () => Promise.reject(new Error("no memory")) };
  const bad = await fillWall(PINHOLE, { fine: failing }, ripple, undefined, wide);
  assert.deepEqual([bad.points, bad.moved, bad.unmoved], [rough.points, 0, "no memory"]);
});

test("threads that finish in any order give the same points as one", async () => {
  const one = await fillWall(FISHEYE, { group: 6 }, (depth, view) => (0.5 + 0.02 * view) * depth);
  assert.ok(one.asked >= 16, String(one.asked));
  let turn = 0;
  const late = async <T>(answer: Promise<T>) => {
    await new Promise((resume) => setTimeout(resume, (turn++ * 7) % 11));
    return answer;
  };
  const ask = <K extends "fit" | "vote">(kind: K, job: Tasks[K]["ask"]) => late(work(structuredClone({ kind, ask: job }) as never)) as Promise<Tasks[K]["answer"]>;
  const many = await fillWall(FISHEYE, { group: 6, fit: (job) => ask("fit", job), vote: (me, others) => ask("vote", { me, others }) }, (depth, view) => (0.5 + 0.02 * view) * depth);
  assert.deepEqual([many.points, many.colors], [one.points, one.colors]);
  assert.deepEqual(many.steps, one.steps);
});

test("the answers of a thread are handed over, but not memory that others look at", () => {
  const [unit, colors] = [1, new Uint8Array(4)];
  assert.deepEqual(memoryOf({ inverse: new Uint16Array(new SharedArrayBuffer(8)), unit, colors }), [colors.buffer]);
  const rgba = new Uint8Array(4);
  assert.deepEqual(memoryOf([{ rgba, keep: null }]), [rgba.buffer]);
  const { half, full } = fineOf(new Uint8Array(16).fill(90), 2, 2);
  assert.deepEqual([full.data, half.data], [new Uint8Array(4).fill(90), Uint8Array.of(90)]);
  assert.deepEqual(memoryOf([{ half, full }]), [half.data.buffer, full.data.buffer]);
});

test("what only one photo sees, or is masked, becomes no point", async () => {
  // One photo sees something half way to the wall, far from every measured point.
  const bump = await fillWall(PINHOLE, {}, (depth, view, pixel) => (view === 1 && pixel % 280 < 30 && pixel < 280 * 30 ? depth / 2 : depth));
  assert.ok(Math.max(...bump.off) < 0.05, String(Math.max(...bump.off)));
  // The left half of every picture is masked; the middle of the leftmost picture is at x = -0.3.
  const half = await fillWall(PINHOLE, {}, undefined, (pixel) => (pixel % 280 >= 140 ? 1 : 0));
  assert.ok(half.points.length > 3000);
  assert.ok(Math.min(...half.points.filter((_, i) => i % 3 === 0)) > -0.33);
  assert.equal((await fillWall(PINHOLE, {}, undefined, () => 0)).points.length, 0);
});

test("a stopped job adds nothing", async () => {
  const stop = new AbortController();
  await assert.rejects(fillWall(PINHOLE, { signal: stop.signal, onProgress: () => stop.abort(new Error("enough")) }), /enough/);
});

test("the points join the model and the map; when it fails, the model stays and says so", async () => {
  const given = files(PINHOLE, places, onWall(5, 1));
  const placed = { ...given, cameras: [], stats: { num_points: 5, warnings: [] } } as never as Parameters<typeof addDepthPoints>[0];
  const photos = [{ name: "0.jpg", file: new Blob(), mask: null }];
  const shown = { ...mapOfSaved(placed), up: [0, -1, 0] as Vector };
  const { Worker } = globalThis;
  const run = async (answers: unknown[]) => {
    let ended = false;
    globalThis.Worker = class {
      onmessage?: (event: { data: unknown }) => void;
      postMessage() {
        for (const data of answers) this.onmessage?.({ data });
      }
      terminate() {
        ended = true;
      }
    } as never;
    const events: { type: string; step?: string; finished?: boolean; map?: typeof shown; what?: string }[] = [];
    try {
      const model = await addDepthPoints(placed, photos, shown, { modelUrl: "https://example.com/da3/", settings: {} as never, onEvents: (batch) => events.push(...(batch as never[])) });
      assert.ok(ended);
      return { model, events };
    } finally {
      globalThis.Worker = Worker;
    }
  };

  const good = await run([
    { type: "loading", done: 1, total: 2 },
    { type: "progress", done: 1, total: 2 },
    { type: "result", filling: { points: Float32Array.of(1, 2, 3), colors: Uint8Array.of(4, 5, 6), views: 1, fitted: 1, moved: 1 } },
  ]);
  assert.equal(good.model.stats.num_points, 6);
  assert.equal(good.model.stats.depth_points, 1);
  assert.equal(readModel(good.model).points.length, 18);
  assert.deepEqual(good.events.map((e) => e.type), ["step", "loading", "step", "map", "step"]);
  const { map } = good.events[3];
  assert.deepEqual([map!.points.length, map!.up], [18, [0, -1, 0]]);
  assert.equal(good.events[4].finished, true);

  const unmoved = await run([{ type: "result", filling: { points: Float32Array.of(1, 2, 3), colors: Uint8Array.of(4, 5, 6), views: 1, fitted: 1, moved: 0, unmoved: "no memory" } }]);
  assert.equal(unmoved.model.stats.depth_points, 1);
  assert.match(unmoved.model.stats.warnings.join(), /no memory/);

  const bad = await run([{ type: "error", message: "This browser has no WebGPU." }]);
  assert.equal(bad.model.points3dBin, given.points3dBin);
  assert.match(bad.model.stats.warnings.join(), /no WebGPU/);
  assert.deepEqual(placed.stats.warnings, []);
  assert.equal(bad.events.at(-1)!.finished, true);
});

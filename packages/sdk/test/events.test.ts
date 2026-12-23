import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";
import type { PipelineEvent } from "../src/pipeline.ts";
import { PipelineReporter, type PairSource } from "../src/sfm/events.ts";
import { reportTaking } from "../src/video/taking.ts";

let clock = 0;
let sent: PipelineEvent[][] = [];
let moved: ArrayBuffer[][] = [];
let samples = 0;

/** A worker whose thread is free: the clock and the timers go on together. */
const wait = (ms: number) => {
  clock += ms;
  mock.timers.tick(ms);
};
const reporter = () =>
  new PipelineReporter(
    (events, transfer) => {
      sent.push(events);
      moved.push(transfer);
    },
    () => clock
  );
/** Pairs of an even photo `b` are valid. */
const session: PairSource = {
  pairCounts: (_, b) => Uint32Array.of(100 + b, b % 2 ? 3 : 50, b % 2 ? 0 : 1),
  pairSample: () => Float32Array.of(0.1, 0.2, 0.3, ++samples / 100),
};
const types = (events: PipelineEvent[]) => events.map((e) => e.type);

beforeEach(() => {
  clock = 1000;
  sent = [];
  moved = [];
  samples = 0;
  mock.timers.reset();
  mock.timers.enable({ apis: ["setTimeout"] });
});

test("events that come close together share a message", () => {
  const events = reporter();
  events.features(0, 16384, 2048);
  wait(40);
  events.features(1, 900, 900);
  assert.equal(sent.length, 0);
  wait(60);
  assert.deepEqual(sent, [
    [
      { type: "features", photo: 0, count: 16384, kept: 2048 },
      { type: "features", photo: 1, count: 900, kept: 900 },
    ],
  ]);
  wait(1000);
  assert.equal(sent.length, 1, "nothing is sent when nothing happens");
});

test("a thread that lets no timer run still sends ten times a second at most", () => {
  const events = reporter();
  events.begin("matching");
  for (let i = 0; i < 3000; i++) {
    clock += 2;
    events.pair(session, i, i + 1, "coarse");
    events.progress(i + 1, 3000);
  }
  events.end();
  assert.ok(sent.length > 50 && sent.length <= 6000 / 100 + 2, `${sent.length} messages in 6 s`);
  const all = sent.flat();
  assert.equal(all.filter((e) => e.type === "pair" || e.type === "sample").length, 3000);
  assert.ok(all.filter((e) => e.type === "step").length <= sent.length + 1, "one progress a message");
});

test("the start and the end of a step are sent at once, with the last count", () => {
  const events = reporter();
  events.progress(1, 2);
  assert.equal(sent.length, 0, "no step is running");
  events.begin("cameras", 24);
  assert.deepEqual(sent.at(-1), [{ type: "step", step: "cameras", done: 0, total: 24, finished: false }]);
  events.progress(0, 24);
  wait(200);
  assert.equal(sent.length, 1, "no change, no event");
  events.progress(3, 24);
  events.progress(9, 24);
  wait(100);
  assert.deepEqual(sent.at(-1), [{ type: "step", step: "cameras", done: 9, total: 24, finished: false }]);
  events.progress(23, 24);
  events.end();
  assert.deepEqual(sent.at(-1), [
    { type: "step", step: "cameras", done: 23, total: 24, finished: false },
    { type: "step", step: "cameras", done: 23, total: 24, finished: true },
  ]);
  assert.deepEqual(sent[1], [{ type: "step", step: "cameras", done: 9, total: 24, finished: false }], "a sent event stays as it was");
  events.end();
  assert.equal(sent.length, 3);
});

test("every pair is reported once, and at most four a second with their matches", () => {
  const events = reporter();
  // 5 seconds with a pair every 10 ms; the odd half of them is not valid.
  for (let i = 0; i < 500; i++) {
    events.pair(session, 7, i, "completion");
    wait(10);
  }
  events.flush();
  const all = sent.flat();
  const pairs = all.flatMap((e) => (e.type === "pair" || e.type === "sample" ? [e.pair] : []));
  assert.deepEqual(pairs.map((p) => p.b), Array.from({ length: 500 }, (_, i) => i));
  assert.deepEqual(pairs[1], { a: 7, b: 1, matches: 101, inliers: 3, valid: false, pass: "completion" });
  const shown = all.filter((e) => e.type === "sample");
  assert.ok(shown.length >= 18 && shown.length <= 20, `${shown.length} samples in 5 s`);
  assert.ok(shown.every((e) => e.pair.valid));
  assert.equal(samples, shown.length, "matches are fetched only for the pairs that are shown");
  // The arrays of a message move with it.
  sent.forEach((batch, i) => {
    assert.deepEqual(moved[i], batch.flatMap((e) => (e.type === "sample" ? [e.points.buffer] : [])));
  });
});

test("a map goes out at once, moved and not copied, after what came before it", () => {
  const events = reporter();
  const map = {
    photos: Uint32Array.of(0, 1),
    poses: new Float32Array(14),
    fov: new Float32Array(4),
    k: new Float32Array(2),
    points: new Float32Array(30),
    colors: new Uint8Array(30),
    up: null,
  };
  events.begin("cameras", 3);
  events.progress(2, 3);
  events.map(map);
  assert.equal(sent.length, 2);
  assert.deepEqual(types(sent[1]), ["step", "map"]);
  const event = sent[1][1];
  assert.ok(event.type === "map" && event.map === map);
  assert.deepEqual(moved[1], [map.photos, map.poses, map.fov, map.points, map.colors, map.k].map((a) => a.buffer));
  assert.equal(new Set(moved[1]).size, 6, "a buffer can move only once");
});

test("taking photos from a video is a step like the others, with a picture a second at most", () => {
  const messages: PipelineEvent[][] = [];
  let now = 0;
  const taking = reportTaking((events) => messages.push(events), () => now);
  const picture = (n: number) => new Blob([String(n)]);
  const [a, b, c] = [picture(1), picture(2), picture(3)];
  taking.taken(1, 40, a);
  now = 600;
  taking.taken(2, 40, b);
  now = 1000;
  taking.taken(3, 40, c);
  taking.end();
  const step = (done: number, total: number, finished = false) => ({ type: "step", step: "frames", done, total, finished });
  assert.deepEqual(messages, [
    [step(0, 0)],
    [step(1, 40), { type: "frame", picture: a }],
    [step(2, 40)],
    [step(3, 40), { type: "frame", picture: c }],
    [step(3, 40, true)],
  ]);
  assert.equal((messages[3][1] as { picture: Blob }).picture, c);
  reportTaking(undefined).taken(1, 2, a);
});

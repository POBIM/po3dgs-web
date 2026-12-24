import assert from "node:assert/strict";
import { test } from "node:test";
import { arrange, mutual, packDescriptors } from "../src/sfm/guided.ts";

test("packed descriptors keep the distances between unit vectors", () => {
  let seed = 1;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const raw = Float32Array.from({ length: 512 }, random).map((v, i) => v * (i < 256 ? 1 : 7));
  const packed = packDescriptors(raw);
  const unit = (at: number) => {
    const d = raw.subarray(at, at + 256);
    const norm = Math.hypot(...d);
    return [...d].map((v) => v / norm);
  };
  const [a, b] = [unit(0), unit(256)];
  const exact = a.reduce((sum, v, i) => sum + (v - b[i]) ** 2, 0);
  let found = 0;
  for (let i = 0; i < 256; i++) found += ((packed[i] - packed[256 + i]) / 254) ** 2;
  assert.ok(Math.abs(found - exact) < 0.02, `${found} instead of ${exact}`);
  assert.deepEqual([...packDescriptors(new Float32Array(256))], Array(256).fill(0));
});

test("only pairs that chose each other are matches", () => {
  const forward = new Uint32Array(8); // features 0..3 of a: partner + 1, distance
  const distance = new Float32Array(forward.buffer);
  for (const [i, j, d] of [[0, 2, 0.1], [2, 0, 0.2], [3, 2, 0.3]]) {
    forward[2 * i] = j + 1;
    distance[2 * i + 1] = d;
  }
  const chose = (i: number) => ((7 << 15) | (32767 - i)) >>> 0;
  const reverse = Uint32Array.from([chose(2), 0, chose(0)]);
  const [matches, distances] = mutual(forward, reverse);
  assert.deepEqual([...matches], [0, 2, 2, 0]);
  assert.deepEqual([...distances], [...Float32Array.from([0.1, 0.2])]);
});

test("features are arranged in runs of neighbours that lie in their balls", () => {
  let seed = 5;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const rays = new Float32Array(4 * 1000);
  for (let i = 0; i < 1000; i++) {
    const ray = [random(), random() * 0.6, 1];
    // Some features share one place, and the last 200 look in every direction as in a panorama.
    if (i < 100) ray.splice(0, 3, 0.1, 0.2, 1);
    if (i >= 800) ray[2] = random();
    rays.set(ray.map((v) => v / Math.hypot(...ray)), 4 * i);
  }
  const arranged = arrange(rays);
  assert.equal(arranged.balls.length, 4 * 63);
  const seen = new Set<number>();
  let small = 0;
  for (let k = 0; k < 1000; k++) {
    const [x, y, z, i] = arranged.rays.subarray(4 * k, 4 * k + 4);
    seen.add(i);
    assert.deepEqual([x, y, z], [...rays.subarray(4 * i, 4 * i + 3)]);
    const [bx, by, bz, sine] = arranged.balls.subarray(4 * (k >> 4), 4 * (k >> 4) + 4);
    if (sine > 1) continue;
    assert.ok(x * bx + y * by + z * bz >= Math.sqrt(1 - sine * sine), `feature ${i} lies outside`);
    if (sine < 0.25) small++;
  }
  assert.equal(seen.size, 1000);
  assert.ok(small > 700, `${small} features in small balls`);
  assert.deepEqual(arrange(new Float32Array(0)), { rays: new Float32Array(0), balls: new Float32Array(0) });
});

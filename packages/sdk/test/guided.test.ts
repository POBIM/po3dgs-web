import assert from "node:assert/strict";
import { test } from "node:test";
import { mutual, packDescriptors } from "../src/sfm/guided.ts";

test("packed descriptors keep the distances between unit vectors", () => {
  let seed = 1;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const raw = Float32Array.from({ length: 256 }, random).map((v, i) => v * (i < 128 ? 1 : 7));
  const packed = packDescriptors(raw);
  const unit = (at: number) => {
    const d = raw.subarray(at, at + 128);
    const norm = Math.hypot(...d);
    return [...d].map((v) => v / norm);
  };
  const [a, b] = [unit(0), unit(128)];
  const exact = a.reduce((sum, v, i) => sum + (v - b[i]) ** 2, 0);
  let found = 0;
  for (let i = 0; i < 128; i++) found += ((packed[i] - packed[128 + i]) / 254) ** 2;
  assert.ok(Math.abs(found - exact) < 0.02, `${found} instead of ${exact}`);
  assert.deepEqual([...packDescriptors(new Float32Array(128))], Array(128).fill(0));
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

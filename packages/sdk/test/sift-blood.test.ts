import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { bloodSift, loadBloodSift } from "../src/sfm/sift-blood.ts";
import type { SiftEngine } from "../src/sfm/sift.ts";

const path = fileURLToPath(new URL("../../../apps/web-demo/public/blood/sift.wasm", import.meta.url));
const skip = existsSync(path) ? false : "npm run build:blood has not run";

/** Rectangles of all sizes on top of each other, moved to the side by `shift`. */
function boxes(width: number, height: number, shift: number): Uint8Array {
  const rgba = new Uint8Array(width * height * 4).fill(255);
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let k = 0; k < 400; k++) {
    const [left, top] = [Math.floor(random() * width) + shift, Math.floor(random() * height)];
    const [w, h, value] = [4 + random() * 30, 4 + random() * 30, random() * 255];
    for (let y = top; y < Math.min(height, top + h); y++) {
      for (let x = left; x < Math.min(width, left + w); x++) rgba.fill(value, 4 * (y * width + x), 4 * (y * width + x) + 3);
    }
  }
  return rgba;
}

test("Blood's SIFT finds the same places in a photo that has moved", { skip }, () => {
  const sift = bloodSift(new WebAssembly.Module(readFileSync(path)));
  const [a, b] = [0, 9].map((shift) => sift.extract(boxes(320, 240, shift), 320, 240, 500));
  assert.ok(a.scores.length > 40, `${a.scores.length} features`);
  assert.equal(a.keypoints.length, 2 * a.scores.length);
  assert.equal(a.descriptors.length, 128 * a.scores.length);
  assert.equal(a.rgb.length, 3 * a.scores.length);
  const matches = sift.match(a.descriptors, b.descriptors, 0.8);
  assert.ok(matches.length > 60, `${matches.length / 2} matches`);
  let right = 0;
  for (let m = 0; m < matches.length; m += 2) {
    const [i, j] = [matches[m], matches[m + 1]];
    if (Math.hypot(b.keypoints[2 * j] - a.keypoints[2 * i] - 9, b.keypoints[2 * j + 1] - a.keypoints[2 * i + 1]) < 0.5) right++;
  }
  assert.ok(right > 0.9 * (matches.length / 2), `${right} of ${matches.length / 2} are right`);
  assert.equal(sift.match(new Float32Array(0), b.descriptors, 0.8).length, 0);
  assert.throws(() => sift.extract(new Uint8Array(12), 320, 240, 500), /does not have 12 bytes/);
  // What was refused leaves the module as it was.
  assert.deepEqual(sift.extract(boxes(320, 240, 0), 320, 240, 500), a);
});

/** Counts what it is asked, and knows nothing. */
function counter(): SiftEngine & { asked: number } {
  const engine = {
    asked: 0,
    extract: () => (engine.asked++, { keypoints: new Float32Array(), scores: new Float32Array(), descriptors: new Float32Array(), rgb: new Uint8Array() }),
    match: () => (engine.asked++, new Uint32Array()),
  };
  return engine;
}

test("without the module the other SIFT does the work", async () => {
  const other = counter();
  const reasons: string[] = [];
  const sift = await loadBloodSift("data:application/wasm;base64,AAAA", other, (reason) => reasons.push(reason));
  sift.extract(new Uint8Array(4), 1, 1, 1);
  sift.match(new Float32Array(), new Float32Array(), 0.8);
  assert.equal(other.asked, 2);
  assert.equal(reasons.length, 1);
});

test("the other SIFT takes over where the module stops", { skip }, async () => {
  const other = counter();
  const reasons: string[] = [];
  const sift = await loadBloodSift(`data:application/wasm;base64,${readFileSync(path, "base64")}`, other, (reason) => reasons.push(reason));
  assert.ok(sift.extract(boxes(320, 240, 0), 320, 240, 500).scores.length > 40);
  assert.deepEqual([other.asked, reasons.length], [0, 0]);
  sift.extract(new Uint8Array(12), 320, 240, 500);
  sift.extract(boxes(320, 240, 0), 320, 240, 500);
  assert.deepEqual([other.asked, reasons.length], [2, 1]);
});

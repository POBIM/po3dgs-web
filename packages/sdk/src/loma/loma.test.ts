// SPDX-License-Identifier: Apache-2.0
// Adapted in part from the tests of POMap (POMap/src/loma/coreml_program.rs).
// Run: node --import ./tools/loma-bench/resolve.mjs --test 'packages/sdk/src/loma/*.test.ts'
import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeKeypoints } from "./keypoints";
import { mutualMatches, normalizedKeypoints } from "./matches";
import { DETECTOR_NORMALIZATION, detectorSize, halfBits, halfPlanes, resizeRgba } from "./preprocess";
import { dense, KERNEL_POINTS, padded, productGroups, tileFor, toPixels, toPoints } from "./shaders";
import { descriptorTaps } from "./taps";

const near = (actual: number, expected: number, tolerance: number) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not within ${tolerance} of ${expected}`);
const halfValue = (bits: number) => {
  const exponent = (bits >> 10) & 31;
  const mantissa = bits & 1023;
  return (bits & 0x8000 ? -1 : 1) * (exponent ? (1 + mantissa / 1024) * 2 ** (exponent - 15) : mantissa * 2 ** -24);
};

test("detector size keeps the shape and never enlarges", () => {
  assert.deepEqual(detectorSize(1080, 1920, 1600), [900, 1600]);
  assert.deepEqual(detectorSize(6000, 4000, 1600), [1600, 1067]);
  assert.deepEqual(detectorSize(640, 480, 1600), [640, 480]);
});

test("resize samples at pixel centres and rounds to bytes", () => {
  const image = { width: 4, height: 1, data: Uint8Array.from([0, 9, 9, 255, 10, 9, 9, 255, 21, 9, 9, 255, 30, 9, 9, 255]) };
  const half = resizeRgba(image, 2, 1);
  assert.deepEqual([...half.data], [5, 9, 9, 255, 26, 9, 9, 255]); // (0+10)/2, (21+30)/2 = 25.5 -> 26
  assert.deepEqual(resizeRgba(image, 4, 1).data, image.data);
});

test("FP16 bits round to the nearest value", () => {
  for (const [value, bits] of [[0, 0], [1, 0x3c00], [-2, 0xc000], [65504, 0x7bff], [1e6, 0x7c00], [2 ** -24, 1], [2 ** -14, 0x0400], [1 / 3, 0x3555]]) {
    assert.equal(halfBits(value), bits, String(value));
  }
  assert.equal(halfBits(1 + 1 / 2048), 0x3c00); // tie to even
  assert.equal(halfBits(1 + 3 / 2048), 0x3c02);
  assert.equal(halfBits(2 - 1 / 4096), 0x4000); // carries into the exponent
  const [red] = halfPlanes({ width: 1, height: 1, data: Uint8Array.from([128, 0, 0]) }, DETECTOR_NORMALIZATION);
  near(halfValue(red), (128 / 255 - 0.485) / 0.229, 1e-4);
});

test("keypoints: suppression, order and sub-pixel refinement", () => {
  const logits = new Float32Array(25).fill(-10);
  logits[2 * 5 + 2] = 4; // the peak, pulled towards +x by its neighbour
  logits[2 * 5 + 3] = 3;
  logits[0] = 2; // a second peak in the corner
  const { count, points, scores } = decodeKeypoints(logits, 5, 5, 2);
  assert.equal(count, 2);
  near(points[0], 0.4 * (Math.exp(-2) / (1 + Math.exp(-2))), 1e-6);
  near(points[1], 0, 1e-6);
  assert.ok(scores[0] > scores[1] && scores[1] > 0);
  assert.ok(points[2] >= -1 && points[2] <= -0.5 && points[3] >= -1 && points[3] <= -0.5);
});

test("keypoints: the cap keeps the best, ties in reading order", () => {
  const logits = new Float32Array(15 * 3).fill(-5);
  [3, 7, 7, 1, 9].forEach((v, k) => (logits[15 + 1 + 3 * k] = v));
  const { count, points } = decodeKeypoints(logits, 15, 3, 3);
  assert.equal(count, 3);
  const columns = [0, 1, 2].map((k) => Math.floor(((points[2 * k] + 1) / 2) * 15));
  assert.deepEqual(columns, [13, 4, 7]);
});

test("descriptor taps equal GridSample and Resize of dense maps", () => {
  // Any map will do: both operations are linear in it.
  const cell = (x: number, y: number) => Math.sin(x * 0.7 + 1) * Math.cos(y * 0.3) + x * 0.01;
  const clamp = (v: number, high: number) => Math.min(Math.max(v, 0), high);
  const twice = (map: typeof cell, side: number) => (x: number, y: number) => {
    const [sx, sy] = [clamp((x + 0.5) / 2 - 0.5, side - 1), clamp((y + 0.5) / 2 - 0.5, side - 1)];
    const [x0, y0] = [Math.floor(sx), Math.floor(sy)];
    const [x1, y1] = [Math.min(x0 + 1, side - 1), Math.min(y0 + 1, side - 1)];
    const [fx, fy] = [sx - x0, sy - y0];
    return (map(x0, y0) * (1 - fx) + map(x1, y0) * fx) * (1 - fy) + (map(x0, y1) * (1 - fx) + map(x1, y1) * fx) * fy;
  };
  const gridSample = (map: typeof cell, px: number, py: number) => {
    const [gx, gy] = [((px + 1) * 784 - 1) / 2, ((py + 1) * 784 - 1) / 2];
    let sum = 0;
    for (const y of [Math.floor(gy), Math.floor(gy) + 1]) {
      for (const x of [Math.floor(gx), Math.floor(gx) + 1]) {
        if (x >= 0 && x < 784 && y >= 0 && y < 784) sum += map(x, y) * (1 - Math.abs(gx - x)) * (1 - Math.abs(gy - y));
      }
    }
    return sum;
  };
  const points = Float32Array.from([0.1234, -0.777, -1, -1, 1, 1, 0.99999, -0.99999, 0, 0.5, 0.9962, -0.9962, 0.9936, -0.9936]);
  const taps = descriptorTaps(points);
  for (let k = 0; k < points.length / 2; k++) {
    const sampled = (index: Int32Array, weight: Float32Array, n: number, side: number) => {
      let sum = 0;
      for (let t = k * n; t < (k + 1) * n; t++) sum += weight[t] * cell(index[t] % side, Math.floor(index[t] / side));
      return sum;
    };
    const [x, y] = [points[2 * k], points[2 * k + 1]];
    near(sampled(taps.fine.index, taps.fine.weight, 4, 784), gridSample(cell, x, y), 1e-5);
    near(sampled(taps.middle.index, taps.middle.weight, 9, 392), gridSample(twice(cell, 392), x, y), 1e-5);
    near(sampled(taps.coarse.index, taps.coarse.weight, 9, 196), gridSample(twice(twice(cell, 196), 392), x, y), 1e-5);
    near(taps.inside[k], gridSample(() => 1, x, y), 1e-6);
  }
});

test("matches are mutual and reach the threshold", () => {
  const best0 = Int32Array.from([1, 0, 2, 0]);
  const best1 = Int32Array.from([1, 0, 2]);
  const { matches, confidence } = mutualMatches(best0, best1, Float32Array.from([0.9, 0.2, 0.19, 0.8]), 0.2);
  assert.deepEqual([...matches], [0, 1, 1, 0]);
  assert.deepEqual([...confidence], [Math.fround(0.9), Math.fround(0.2)]);
  assert.throws(() => mutualMatches(Int32Array.from([3]), best1, Float32Array.from([1]), 0.2));
});

test("matcher keypoints span -1..1 over the photo", () => {
  const features = { width: 200, height: 100, count: 2, keypoints: Float32Array.from([0, 0, 150, 50]), scores: new Float32Array(2), descriptors: new Float32Array(256), rgb: new Uint8Array(6) };
  assert.deepEqual([...normalizedKeypoints(features)], [-1, -1, 0.5, 0]);
});

/** Six values at the points from six pixels, as the shader has them, and four pixels back. */
test("the Winograd shaders' numbers are a 3x3 convolution", () => {
  const run = (code: string, names: Record<string, number>) => {
    for (const [, name, value] of code.replaceAll("h", "").matchAll(/(?:let )?(\w+) = ([^;]+);/g)) {
      names[name] = new Function(...Object.keys(names), `return ${value}`)(...Object.values(names)) as number;
    }
    return names;
  };
  const pixels = [0.3, -1.2, 2.5, 0.7, -0.4, 1.9];
  const kernel = [0.25, -0.6, 1.1];
  const of = (name: string, values: number[]) => Object.fromEntries(values.map((v, k) => [`${name}${k}`, v]));
  const names = (name: string, n: number) => Array.from({ length: n }, (_, k) => `${name}${k}`);
  const points = run(toPoints(names("p", 6), names("q", 6)), of("p", pixels));
  const products = KERNEL_POINTS.map((row, k) => points[`q${k}`] * row.reduce((sum, v, j) => sum + v * kernel[j], 0));
  const out = run(toPixels(names("p", 6), names("q", 4)), of("p", products));
  for (let k = 0; k < 4; k++) near(out[`q${k}`], kernel.reduce((sum, v, j) => sum + v * pixels[k + j], 0), 1e-6);
});

test("a product has an invocation for every row and column", () => {
  for (const tile of [tileFor("nvidia"), tileFor("apple"), tileFor(undefined)]) {
    for (const outputs of [1, 2, 8, 9, 16, 64, 192, 256, 768, 1024]) {
      const count = 1370;
      const [, x, y] = dense({ count, inputs: [16, 3], outputs }, tile).match(/@workgroup_size\((\d+), (\d+)\)/)!.map(Number);
      const [across, down] = productGroups(outputs, padded(count), tile).map(Math.ceil);
      const columns = outputs % tile.columns ? 1 : tile.columns;
      assert.ok(x * across * columns >= outputs && x * (across - 1) * columns < outputs, `${outputs} columns`);
      assert.ok(y * down * tile.rows >= count && y * (down - 1) * tile.rows < padded(count), `${outputs} columns, rows`);
    }
  }
});

// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { codecString, wholeHevcConfig } from "../src/video/mp4.ts";
import { SlotPicker, keepSharp, laplacianVariance, planSampling, type Picked } from "../src/video/select.ts";

test("codec strings follow RFC 6381", () => {
  assert.equal(codecString("avc1", Uint8Array.of(1, 0x64, 0x00, 0x28)), "avc1.640028");
  const hvcC = Uint8Array.of(1, 1, 0x60, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 123);
  assert.equal(codecString("hvc1", hvcC), "hvc1.1.6.L123.B0");
  assert.equal(codecString("dvh1", hvcC), "hvc1.1.6.L123.B0");
  assert.equal(codecString("av01", Uint8Array.of(0x81, 0x09, 0x00)), "av01.0.09M.08");
  assert.equal(codecString("mp4v", Uint8Array.of(0)), null);
});

test("an HEVC record without its profile gets it from the picture settings", () => {
  // Main 10, level 6.1, with a byte in between that keeps two zeros from being followed by a third.
  const sps = [0x42, 0x01, 0x01, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0xb0, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0xb7, 0xa0];
  const vps = [0x40, 0x01, 0x0c];
  const unit = (type: number, bytes: number[]) => [0x80 | type, 0, 1, 0, bytes.length, ...bytes];
  const record = (known: number[]) => Uint8Array.from([1, ...known, ...Array(9).fill(0xf0), 2, ...unit(32, vps), ...unit(33, sps)]);
  const whole = [0x02, 0x20, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 0xb7];
  assert.deepEqual(wholeHevcConfig(record(Array(12).fill(0))), record(whole));
  assert.equal(codecString("hvc1", wholeHevcConfig(record(Array(12).fill(0)))), "hvc1.2.4.L183.B0");
  const known = record(whole);
  assert.equal(wholeHevcConfig(known), known);
  const without = Uint8Array.of(1, ...Array(21).fill(0), 0);
  assert.equal(wholeHevcConfig(without), without);
});

test("a flat picture has no sharpness and a checkerboard has plenty", () => {
  const picture = (at: (x: number, y: number) => number) => {
    const rgba = new Uint8ClampedArray(16 * 16 * 4);
    for (let i = 0; i < 256; i++) rgba.fill(at(i % 16, i >> 4), i * 4, i * 4 + 3);
    return laplacianVariance(rgba, 16, 16);
  };
  assert.equal(picture(() => 90), 0);
  assert.equal(picture((x, y) => ((x + y) % 2 ? 255 : 0)), (8 * 127.5) ** 2);
});

test("long clips spread the photo budget over the whole clip", () => {
  assert.equal(planSampling(66, 3, 10, 400).slots, 198);
  const capped = planSampling(600, 3, 10, 300);
  assert.deepEqual([capped.slots, capped.fps], [300, 0.5]);
});

test("each slot gives its sharpest frame and the rest are dropped", () => {
  const dropped: number[] = [];
  const picker = new SlotPicker<number>(planSampling(2, 1, 4, 100), (i) => dropped.push(i));
  const scores = [1, 5, 2, 9, 3, 4];
  const picked: Picked<number>[] = [];
  scores.forEach((score, i) => {
    const time = i * 0.25;
    assert.ok(picker.wants(time));
    const done = picker.offer(time, score, i);
    if (done) picked.push(done);
  });
  picked.push(picker.finish()!);
  assert.deepEqual(picked.map((p) => p.item), [1, 3]);
  assert.deepEqual(dropped.sort(), [0, 2, 4, 5]);
});

test("a 60 fps clip is scored at the pool rate only", () => {
  const picker = new SlotPicker<number>(planSampling(10, 3, 10, 100), () => {});
  let scored = 0;
  for (let i = 0; i < 600; i++) if (picker.wants(i / 60)) scored++;
  assert.equal(scored, 300);
});

test("blurred winners go, unless too few would be left", () => {
  const at = (score: number) => ({ slot: 0, time: 0, score, item: 0 });
  assert.equal(keepSharp([at(500), at(50), at(300), at(200)]).length, 3);
  assert.equal(keepSharp([at(50), at(60), at(500)]).length, 3);
});

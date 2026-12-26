// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeTrack } from "../src/cameras/decode.ts";
import { codecString, wholeHevcConfig, type Mp4Frame } from "../src/video/mp4.ts";
import { SlotPicker, decodingRuns, keepSharp, laplacianVariance, planSampling, type Picked, type SamplingPlan } from "../src/video/select.ts";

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

/** A clip in groups of `size`; `leading` frames after each later key frame are shown before it. */
function clip(groups: number, size: number, leading = 0, fps = 30): Mp4Frame[] {
  return Array.from({ length: groups * size }, (_, i) => {
    const group = Math.floor(i / size);
    const at = i % size;
    const ahead = group > 0 ? leading : 0;
    const shown = at === 0 ? ahead : at <= ahead ? at - 1 : at;
    return { offset: i * 100, size: 100, time: (group * size + shown) / fps, key: at === 0 };
  });
}

function wantedOf(frames: readonly Mp4Frame[], plan: SamplingPlan): number[] {
  const picker = new SlotPicker<never>(plan, () => {});
  return frames.map((f, i) => ({ i, time: Math.round(f.time * 1e6) / 1e6 })).sort((a, b) => a.time - b.time).filter((f) => picker.wants(f.time)).map((f) => f.i);
}

test("one photo a second needs only the key frames of a clip with one each second", () => {
  assert.deepEqual(decodingRuns(clip(4, 30), planSampling(4, 1, 1, 100)), [[0], [30], [60], [90]]);
});

test("a group is decoded up to the last frame wanted, and short gaps are decoded through", () => {
  const runs = decodingRuns(clip(2, 30), planSampling(2, 3, 1, 100));
  assert.deepEqual(runs.map((run) => [run[0], run.length]), [[0, 21], [30, 21]]);
  assert.deepEqual(decodingRuns(clip(4, 5), planSampling(20 / 30, 6, 1, 100)), [Array.from({ length: 16 }, (_, i) => i)]);
});

test("whatever is decoded has all it builds on, and every wanted frame is there", () => {
  for (const leading of [0, 1, 3]) {
    for (const size of [1, 5, 12, 30, 250]) {
      for (const fps of [0.4, 1, 2.7, 3, 10, 30]) {
        const frames = clip(Math.ceil(300 / size), size, leading < size ? leading : 0);
        const plan = planSampling(frames.length / 30, fps, 1, 1000);
        const runs = decodingRuns(frames, plan);
        const what = `${leading} leading, groups of ${size}, ${fps} a second`;
        const all = runs.flat();
        assert.ok(all.every((at, i) => i === 0 || at > all[i - 1]), `in order: ${what}`);
        for (const run of runs) {
          assert.ok(frames[run[0]].key, what);
          const there = new Set(run);
          for (const at of run) {
            let key = at;
            while (!frames[key].key) key--;
            const open = frames[at].time < frames[key].time;
            // A frame builds on all before it in its group; one shown before the key frame on the group before, too.
            for (let i = key; i < at; i++) assert.ok(there.has(i) || frames[i].time < frames[key].time, `${at} needs ${i}: ${what}`);
            if (open) for (let i = key - size; i < key; i++) assert.ok(there.has(i) || frames[i].time < frames[key - size].time, `${at} needs ${i}: ${what}`);
          }
        }
        const decoded = new Set(all);
        for (const at of wantedOf(frames, plan)) assert.ok(decoded.has(at), `${at} is wanted: ${what}`);
      }
    }
  }
});

test("a video that the graphics chip turns down is decoded as the browser likes", async () => {
  const tried: (string | undefined)[] = [];
  class Chunk {
    timestamp: number;
    constructor({ timestamp }: { timestamp: number }) {
      this.timestamp = timestamp;
    }
  }
  class Decoder {
    static isConfigSupported = async () => ({ supported: true });
    state = "unconfigured";
    decodeQueueSize = 0;
    private soft = false;
    private readonly init: { output: (frame: unknown) => void; error: (err: Error) => void };
    constructor(init: Decoder["init"]) {
      this.init = init;
    }
    addEventListener() {}
    configure({ hardwareAcceleration }: VideoDecoderConfig) {
      tried.push(hardwareAcceleration);
      this.soft = hardwareAcceleration !== "prefer-hardware";
      this.state = "configured";
    }
    decode(chunk: Chunk) {
      if (this.soft) this.init.output({ timestamp: chunk.timestamp, close() {} });
      else this.init.error(new Error("no"));
    }
    async flush() {}
    close() {
      this.state = "closed";
    }
  }
  const globals = globalThis as Record<string, unknown>;
  Object.assign(globals, { VideoDecoder: Decoder, EncodedVideoChunk: Chunk });
  try {
    const frames = clip(3, 30);
    const video = { codec: "x", width: 2, height: 2, rotation: 0 as const, frames };
    const times: number[] = [];
    const runs = decodingRuns(frames, planSampling(3, 1, 1, 100));
    await decodeTrack(new Blob([new Uint8Array(9000)]), video, { codec: "x" }, runs, (f) => times.push(f.timestamp), () => null);
    assert.deepEqual(tried, ["prefer-hardware", undefined]);
    assert.deepEqual(times, [0, 1e6, 2e6]);
  } finally {
    delete globals.VideoDecoder;
    delete globals.EncodedVideoChunk;
  }
});

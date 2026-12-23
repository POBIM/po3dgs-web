// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import "./resolve-ts.ts";

const { readContainer, videoFocal35mm } = await import("../src/cameras/container.ts");
const { checkPanoramas, looksEquirect, recognizePhotos, recognizeVideo } = await import("../src/cameras/detect.ts");
const { DEFAULT_VIEWS, planPanoramas, planViews, viewCameras, viewCount, viewName } = await import("../src/cameras/layout.ts");
const { joinMasks, lensDisc, lensName, lensSharpness, momentsOf, Pairing, planLenses } = await import("../src/cameras/lenses.ts");
const { DEVICE_PROFILES } = await import("../src/profile.ts");
const { keyFrameNear, previewVideo } = await import("../src/cameras/preview.ts");
const { pictureRoom } = await import("../src/resources/room.ts");
const { planSampling, samplingOf } = await import("../src/video/select.ts");

const bytes = (...parts: (string | number[] | Uint8Array)[]) =>
  Uint8Array.from(parts.flatMap((p) => (typeof p === "string" ? Array.from(p, (c) => c.charCodeAt(0)) : Array.from(p))));
const u16 = (...values: number[]) => values.flatMap((v) => [v >> 8, v & 255]);
const u32 = (...values: number[]) => values.flatMap((v) => [v >>> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255]);
const box = (type: string, ...parts: (string | number[] | Uint8Array)[]) => {
  const body = bytes(...parts);
  return bytes(u32(body.length + 8), type, body);
};

/** A track of `count` one-byte frames at 25 a second. */
function track(width: number, height: number, count = 4, entry = "hvc1") {
  const hvcC = box("hvcC", [1, 2, 0x20, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 183]);
  const sample = box(entry, Array(24).fill(0), u16(width, height), Array(50).fill(0), hvcC);
  return box(
    "trak",
    box("tkhd", Array(40).fill(0), u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)),
    box("mdia",
      box("mdhd", u32(0, 0, 0, 25, count, 0)),
      box("hdlr", u32(0, 0), "vide", Array(13).fill(0)),
      box("minf", box("stbl",
        box("stsd", u32(0, 1), sample),
        box("stts", u32(0, 1, count, 1)),
        box("stsc", u32(0, 1, 1, count, 1)),
        box("stsz", u32(0, 1, count)),
        box("stco", u32(0, 1, 99))
      ))
    )
  );
}

/** Apple's tags: a list of names, and values that refer to them by number. */
function appleTags(tags: Record<string, string>) {
  const names = Object.keys(tags);
  return box(
    "meta",
    box("hdlr", u32(0, 0), "mdta", Array(13).fill(0)),
    box("keys", u32(0, names.length), ...names.map((name) => box("mdta", name))),
    box("ilst", ...names.map((name, i) => bytes(u32(24 + tags[name].length), u32(i + 1), box("data", u32(1, 0), tags[name]))))
  );
}

const video = (name: string, ...moov: Uint8Array[]) =>
  new File([box("ftyp", "isom"), box("mdat", [1, 2, 3]), box("moov", ...moov)] as BlobPart[], name);

test("a stitched video is 360, and only exactly 2:1 can be used so", async () => {
  const kind = async (w: number, h: number) => {
    const { kind, exact360 } = (await recognizeVideo(video("a.mp4", track(w, h))))!;
    return [kind, exact360];
  };
  assert.deepEqual(await kind(5760, 2880), ["equirect", true]);
  assert.deepEqual(await kind(640, 320), ["equirect", true]);
  assert.deepEqual(await kind(3840, 1920 + 16), ["equirect", false], "offered, but refused when it is used");
  assert.deepEqual(await kind(3840, 2160), ["normal", false]);
  assert.deepEqual(await kind(1080, 1920), ["normal", false]);
  assert.ok(looksEquirect(1280, 640) && !looksEquirect(1278, 639) && !looksEquirect(2200, 1000));
});

test("the preview takes the frame closest to a moment that needs no other", async () => {
  const frame = (time: number, key: boolean) => ({ offset: 0, size: 1, time, key });
  const frames = [frame(0, true), frame(0.9, false), frame(1, true), frame(1.4, false), frame(2, true)];
  assert.equal(keyFrameNear(frames, 1.4)?.time, 1);
  assert.equal(keyFrameNear(frames, 9)?.time, 2);
  assert.equal(keyFrameNear([frame(0, false)], 0), null);
  // Without a decoder, and for files that are no video, there is none.
  assert.equal(await previewVideo(video("a.mp4", track(3840, 1920))), null);
  assert.equal(await previewVideo(new Blob(["no video"])), null);
});

test("photos are 360 when the first is, and must all have one size", () => {
  assert.equal(recognizePhotos(7680, 3840).kind, "equirect");
  assert.equal(recognizePhotos(1000, 500).kind, "normal");
  assert.equal(recognizePhotos(4000, 3000).kind, "normal");
  const size = (name: string, width: number, height: number) => ({ name, width, height });
  checkPanoramas([size("a", 4096, 2048), size("b", 4096, 2048)]);
  assert.throws(() => checkPanoramas([size("a", 4096, 2048), size("b", 4096, 2160)]), { code: "not-360", message: /b is 4096x2160/ });
  assert.throws(() => checkPanoramas([size("a", 4096, 2048), size("b", 2048, 1024)]), { code: "mixed-sizes" });
});

test("two square tracks are an Osmo 360, whatever the name; an OSV without them is refused", async () => {
  const lenses = [track(3840, 3840), track(3840, 3840), track(1024, 512)];
  for (const name of ["a.OSV", "a.mp4"]) {
    const { kind, width, height, exact360 } = (await recognizeVideo(video(name, ...lenses)))!;
    assert.deepEqual([kind, width, height, exact360], ["osv", 3840, 3840, false]);
  }
  await assert.rejects(recognizeVideo(video("a.osv", track(3840, 1920))), { code: "not-osv" });
  await assert.rejects(recognizeVideo(video("a.osv", track(3840, 3840), track(1920, 1920))), { code: "not-osv" });
  await assert.rejects(recognizeVideo(new File(["no video"], "a.osv")), { code: "not-osv" });
  assert.equal(await recognizeVideo(new File(["no video"], "a.webm")), null);
});

test("every track keeps its own frames", async () => {
  const { tracks } = (await readContainer(video("a.mp4", track(100, 100, 3), track(200, 200, 5))))!;
  assert.deepEqual(tracks.map((t) => [t.width, t.frames.length, t.frames[2].offset, t.codec]), [[100, 3, 101, "hvc1.2.4.L183.B0"], [200, 5, 101, "hvc1.2.4.L183.B0"]]);
});

test("make, model and focal length come from the tags of the file", async () => {
  const apple = appleTags({ "com.apple.quicktime.make": "Apple", "com.apple.quicktime.model": "iPhone 15 Pro", "com.apple.quicktime.camera.focal_length.35mm_equivalent": "13" });
  const phone = (await recognizeVideo(video("a.mov", track(1920, 1080), apple)))!;
  assert.deepEqual([phone.make, phone.model, phone.focal35mm], ["Apple", "iPhone 15 Pro", 13]);
  const text = (type: string, value: string) => box(type, u16(value.length, 0), value);
  const classic = box("udta", text("\u00a9mak", "GoPro"), text("\u00a9mod", "HERO12 Black"));
  const gopro = (await recognizeVideo(video("a.mp4", track(3840, 2160), classic)))!;
  assert.deepEqual([gopro.make, gopro.model, gopro.focal35mm], ["GoPro", "HERO12 Black", 16]);
  const pano = (await recognizeVideo(video("a.mp4", track(3840, 1920), classic)))!;
  assert.equal(pano.focal35mm, null, "a panorama has no focal length");
  const focal = (tags: Record<string, string>) => videoFocal35mm(new Map(Object.entries(tags)));
  assert.equal(focal({ make: "DJI", model: "Osmo Action 4" }), 16);
  assert.equal(focal({ make: "DJI", model: "FC3582" }), 24);
  assert.equal(focal({ manufacturer: "samsung" }), 25);
  assert.equal(focal({ focal_length_35mm: "26.5 mm", make: "DJI" }), 26.5);
  assert.equal(focal({ focal_length_35mm: "3", make: "Canon" }), null);
});

test("the views are those of the desktop app", () => {
  // Numbers from POMap's ring_sensors_aspect.
  assert.deepEqual(planViews(5760, DEFAULT_VIEWS, 1920), { ...DEFAULT_VIEWS, size: 1760, pitch: 0 });
  assert.equal(planViews(7680, DEFAULT_VIEWS, 1920).size, 1920);
  assert.equal(planViews(7680, DEFAULT_VIEWS, 0).size, 2346);
  const portrait = planViews(5760, { ...DEFAULT_VIEWS, aspect: "9:16" }, 1300);
  assert.deepEqual([portrait.size, portrait.horizontal], [1280, 8]);
  assert.throws(() => planViews(5760, { ...DEFAULT_VIEWS, aspect: "9:16", horizontal: 6, fov: 90 }, 1280), /gaps/);

  const cube = viewCameras(planViews(5760, DEFAULT_VIEWS, 1280));
  assert.equal(cube.length, 6);
  assert.ok(Math.abs(cube[0].focal - 448.13282) < 1e-4, String(cube[0].focal));
  const ahead = (v: (typeof cube)[number]) => v.rotation.map((row) => Math.round(row[2] * 1e6) / 1e6 + 0);
  assert.deepEqual(cube.map(ahead), [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, -1, 0], [0, 1, 0]]);
  const outside = viewCameras(planViews(5760, { ...DEFAULT_VIEWS, layout: "exterior" }, 1280));
  assert.deepEqual(outside.map(ahead), [[0, 0.5, 0.866025], [0.866025, 0.5, 0], [0, 0.5, -0.866025], [-0.866025, 0.5, 0], [0, 1, 0]], "the ring looks down, and so does the last view");
  const sides = viewCameras(portrait);
  assert.deepEqual([sides[0].width, sides[0].height, sides[8].width, sides[8].height], [720, 1280, 1280, 1280]);
  assert.equal(viewCount({ layout: "triple-ring", horizontal: 8 }), 24);
  assert.equal(viewName(0, 5), "body_000001_face_6.jpg");
});

test("views and panoramas share the memory there is", () => {
  const plan = (width: number, wanted: number, bytes: number, maxSize = 1920) => {
    const { views, panoramas } = planPanoramas(width, wanted, DEFAULT_VIEWS, { maxSize, bytes });
    assert.ok(panoramas * 6 * 4 * views.size ** 2 <= bytes || panoramas === 3);
    return [views.size, panoramas];
  };
  assert.deepEqual(plan(7680, 20, 2e9), [1920, 20], "a short capture keeps its detail");
  assert.deepEqual(plan(7680, 300, 2e9), [1178, 60], "a long one gets smaller views first");
  assert.deepEqual(plan(7680, 300, 4e8), [960, 18], "and then fewer panoramas");
  assert.deepEqual(plan(3840, 300, 2e9, 1280), [1172, 60], "never more detail than the source has");
});

test("only the round picture of a lens counts", () => {
  const size = 96;
  const disc = lensDisc(size);
  const at = (x: number, y: number) => disc[y * size + x];
  assert.equal(at(48, 48), 255);
  assert.equal(at(48 + 44, 48), 255);
  assert.equal(at(48 + 45, 48), 0);
  assert.equal(at(0, 0), 0);

  const picture = (value: (x: number, y: number) => number) =>
    Uint8ClampedArray.from({ length: size * size * 4 }, (_, i) => (i % 4 === 3 ? 255 : value((i >> 2) % size, Math.floor((i >> 2) / size))));
  const inside = (x: number, y: number) => (x - 48) ** 2 + (y - 48) ** 2 < 44 ** 2;
  // A sharp pattern outside, or the edge of the picture itself, is not sharpness of the lens.
  assert.equal(lensSharpness(picture((x, y) => (inside(x, y) ? 128 : 255 * ((x + y) % 2))), size), 0);
  assert.ok(lensSharpness(picture((x, y) => (inside(x, y) ? 255 * ((x + y) % 2) : 0)), size) > 1000);
});

test("what is left out of a lens frame joins its rim", () => {
  const size = 96;
  const disc = { width: size, height: size, data: lensDisc(size) };
  // A mask of half the size: sky above, a person in one block, the rest is kept.
  const mask = { width: 48, height: 48, data: new Uint8Array(48 * 48).fill(255) };
  mask.data.fill(64, 0, 48 * 12);
  mask.data[30 * 48 + 20] = 0;
  const joined = joinMasks(disc, mask);
  const at = (x: number, y: number) => joined.data[y * size + x];
  assert.deepEqual([joined.width, joined.height], [size, size]);
  assert.deepEqual([at(48, 10), at(48, 60), at(40, 60), at(41, 61), at(42, 60)], [64, 255, 0, 0, 255]);
  // The rim stays out, also where the mask sees sky.
  assert.deepEqual([at(0, 0), at(95, 48)], [0, 0]);
  assert.equal(disc.data[60 * size + 40], 255);
});

test("frames of lenses get smaller before moments are left out, down to a limit", () => {
  const plan = (wanted: number, gigabytes: number, maxSize = 1920) => planLenses(3840, wanted, { maxSize, bytes: gigabytes * 1e9 });
  assert.deepEqual(plan(30, 2), { size: 1920, moments: 30 });
  assert.deepEqual(plan(300, 2), { size: 1920, moments: 67 });
  const tight = plan(300, 1);
  assert.ok(tight.size >= 1280 && tight.size < 1920 && tight.moments >= 60, JSON.stringify(tight));
  assert.deepEqual(plan(300, 0.4), { size: 1280, moments: 30 });
  assert.equal(plan(30, 2, 1024).size, 1024);
  for (const gigabytes of [0.4, 0.7, 1, 2]) {
    const { size, moments } = plan(300, gigabytes);
    assert.ok(size * size * 8 * moments <= gigabytes * 1e9);
  }
  assert.deepEqual([lensName(0, 0), lensName(1, 41)], ["front_000001.jpg", "back_000042.jpg"]);
});

test("a long recording gives every photo that was asked for, whatever the device", () => {
  // 3 min 25 s at one moment a second, as a user recorded it: 205 moments with two photos each.
  for (const id of ["lite", "balanced", "high"] as const) {
    const { trainMaxDim, videoFrames, pictureBytes } = DEVICE_PROFILES[id];
    const most = momentsOf(videoFrames);
    const { slots } = planSampling(205, 1, 10, most);
    const { size, moments } = planLenses(3840, slots, { maxSize: Math.max(1280, trainMaxDim), bytes: pictureRoom(pictureBytes, 10e9) });
    assert.deepEqual([moments, size], [205, Math.max(1280, trainMaxDim)], id);
  }
});

test("a video says how many photos it gives, and why when there are fewer", () => {
  assert.deepEqual(samplingOf(205.2, 1, 206, 206, 2), { durationSec: 205.2, askedFps: 1, fps: 1, photos: 412, limit: null });
  assert.deepEqual(samplingOf(200, 3, 400, 400), { durationSec: 200, askedFps: 3, fps: 2, photos: 400, limit: "photos" });
  assert.deepEqual(samplingOf(200, 1, 200, 50, 2), { durationSec: 200, askedFps: 1, fps: 0.25, photos: 100, limit: "room" });
  assert.deepEqual([momentsOf(480), momentsOf(7), momentsOf(1)], [240, 3, 3]);
});

test("the frames of two lenses meet by their time", async () => {
  const pairs: string[] = [];
  const dropped: number[] = [];
  const pairing = new Pairing<number>((t) => t, (a, b) => pairs.push(`${a}+${b}`), (t) => dropped.push(t));
  pairing.add(0, 1);
  assert.equal(pairing.ahead(0), null);
  pairing.add(0, 2);
  let waited = false;
  const waiting = pairing.ahead(0)!.then(() => (waited = true));
  await Promise.resolve();
  assert.equal(waited, false);
  pairing.add(1, 1);
  await waiting;
  // The front lens has no frame at 1.5, and the back lens none at 2 and 4.
  pairing.add(1, 1.5);
  pairing.add(1, 3);
  pairing.add(0, 3);
  pairing.add(0, 4);
  pairing.end(1);
  assert.deepEqual(pairs, ["1+1", "3+3"]);
  assert.deepEqual(dropped, [1.5, 2, 4]);
});

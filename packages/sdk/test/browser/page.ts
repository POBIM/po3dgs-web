// SPDX-License-Identifier: MIT
/** What run.ts has the browser do. Each function gives back what it saw; run.ts judges it. */
import { convertSplats, readSplats, DUST_MIN_OPACITY, SplatFormatError } from "../../src/formats/index";
import { createPly, openTable } from "../../src/formats/ply";
import { decodeWebp } from "../../src/formats/webp-decode";
import { encodeWebp } from "../../src/formats/webp-encode";
import { getOpfsSessionMeta, saveSfmSessionToOpfs } from "../legacy-session";
import { ProjectStorageError, createProjectStore } from "../../src/projects/index";
import type { SfmReconstruction } from "../../src/types";

const same = (a: Uint8Array, b: Uint8Array) => a.length === b.length && a.every((v, i) => v === b[i]);
/** Test data that is quick to make at any size; a shorter one is the start of a longer one. */
function bytes(n: number, seed: number) {
  const out = new Uint8Array(n);
  const head = Math.min(n, 65_521);
  for (let i = 0; i < head; i++) out[i] = (i * seed) ^ (i >> 8);
  for (let k = head; k < n; k *= 2) out.copyWithin(k, 0, Math.min(k, n - k));
  return out;
}
const FIRST_MODEL = 80_000_000;
const NEXT_MODEL = 100_000_000;

function cameras(photo = 50_000): SfmReconstruction {
  return {
    camerasBin: bytes(100, 3), imagesBin: bytes(2000, 5), points3dBin: bytes(30_000, 7),
    stats: { total_images: 4, registered_images: 3, num_points: 9, verified_pairs: 4, mean_reproj_error_px: 0.5, elapsed_ms: 1, missing: ["lost.jpg"], warnings: [] },
    cameras: [], imageNames: ["a.jpg", "b.jpg", "c.jpg"], imageBlobs: [1, 2, 3].map((k) => bytes(photo * k, k + 10)),
    maskNames: ["a.jpg"], maskBlobs: [bytes(700, 9)],
  };
}
const bytesOf = async (file: Blob | Uint8Array) => (file instanceof Blob ? new Uint8Array(await file.arrayBuffer()) : file);
const sameCameras = async (saved: SfmReconstruction | null, b: SfmReconstruction) => {
  const read = (files: SfmReconstruction["imageBlobs"] = []) => Promise.all(files.map(bytesOf));
  const a = saved && { ...saved, imageBlobs: await read(saved.imageBlobs), maskBlobs: await read(saved.maskBlobs) };
  return !!a && same(a.camerasBin, b.camerasBin) && same(a.imagesBin, b.imagesBin) && same(a.points3dBin, b.points3dBin)
  && a.imageBlobs.length === b.imageBlobs.length && a.imageBlobs.every((blob, i) => same(blob, b.imageBlobs[i] as Uint8Array))
  && same(a.maskBlobs[0], b.maskBlobs![0] as Uint8Array) && JSON.stringify([a.stats, a.imageNames]) === JSON.stringify([b.stats, b.imageNames]);
};

/** Every file in the browser's storage for this page, with its size. */
async function files(): Promise<Record<string, number>> {
  const list: Record<string, number> = {};
  const walk = async (dir: FileSystemDirectoryHandle, path: string) => {
    for await (const handle of (dir as unknown as { values(): AsyncIterable<FileSystemHandle> }).values()) {
      if (handle.kind === "directory") await walk(handle as FileSystemDirectoryHandle, `${path}${handle.name}/`);
      else list[path + handle.name] = (await (handle as FileSystemFileHandle).getFile()).size;
    }
  };
  await walk(await navigator.storage.getDirectory(), "");
  return list;
}

let written: File | undefined;

function repeat(ply: Uint8Array, splats: number): Uint8Array<ArrayBuffer> {
  const text = new TextDecoder("latin1").decode(ply.subarray(0, 8192));
  const end = text.indexOf("end_header\n") + 11;
  const count = Number(/element vertex (\d+)/.exec(text)![1]);
  const row = (ply.length - end) / count;
  const header = new TextEncoder().encode(text.slice(0, end).replace(/element vertex \d+/, `element vertex ${splats}`));
  const out = new Uint8Array(header.length + splats * row);
  out.set(header);
  const view = new DataView(out.buffer);
  for (let done = 0, copy = 0; done < splats; done += count, copy++) {
    const start = header.length + done * row;
    out.set(ply.subarray(end, end + Math.min(count, splats - done) * row), start);
    for (let i = start; i < Math.min(out.length, start + count * row); i += row) view.setFloat32(i, view.getFloat32(i, true) + copy * 10, true);
  }
  return out;
}

const actions = {
  files,

  /** Does the browser write exact pictures, and does it read ours exactly? */
  async webp() {
    const [width, height] = [256, 128];
    const make = (alpha: (i: number) => number) => Uint8Array.from({ length: width * height * 4 }, (_, k) =>
      k % 4 === 3 ? alpha(k >> 2) : Math.imul(k, 2654435761) >>> 24);
    const pictures = { opaque: make(() => 255), translucent: make((i) => i % 256) };
    const result: Record<string, unknown> = {};
    for (const [name, rgba] of Object.entries(pictures)) {
      const canvas = new OffscreenCanvas(width, height);
      canvas.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
      const blob = await canvas.convertToBlob({ type: "image/webp", quality: 1 });
      const file = new Uint8Array(await blob.arrayBuffer());
      const kind = String.fromCharCode(...file.subarray(12, 16)).trim();
      const lossless = new TextDecoder("latin1").decode(file).includes("VP8L");
      result[`canvas ${name}`] = { type: blob.type, kind, lossless, exact: lossless && same(decodeWebp(file).rgba, rgba) };

      // The way viewers load the pictures of a SOG file.
      const image = await createImageBitmap(new Blob([encodeWebp({ width, height, rgba }) as BlobPart]), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
      const gl = new OffscreenCanvas(1, 1).getContext("webgl2")!;
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, gl.getParameter(gl.TEXTURE_BINDING_2D), 0);
      const out = new Uint8Array(rgba.length);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, out);
      result[`ours read by the browser, ${name}`] = same(out, rgba);
    }
    return result;
  },

  /** The workers: results, progress, hand-over, cancelling and errors. */
  async convert() {
    const { bytes: ply, table } = createPly(40_000, 2, "test");
    for (let k = 0; k < table.data.length; k++) table.data[k] = Math.sin(k * 12.9898) * 4;
    const result: Record<string, unknown> = {};
    for (const format of ["ply", "spz", "sog"] as const) {
      const input = ply.slice();
      const seen: number[] = [];
      const { bytes, splats } = await convertSplats(input, format, { onProgress: (p) => seen.push(p) });
      const back = openTable((await readSplats(new File([bytes as BlobPart], `m.${format}`))) as Uint8Array<ArrayBuffer>);
      result[format] = {
        splats, count: back.count, degree: back.degree, size: bytes.length, handedOver: input.length === 0,
        progress: format === "ply" || (seen.length > 2 && seen.every((p, i) => p <= 1 && (!i || p > seen[i - 1]))),
      };
    }
    const dust = await convertSplats(ply.slice(), "ply", { minOpacity: DUST_MIN_OPACITY });
    let expected = 0;
    const least = Math.log(Math.fround(DUST_MIN_OPACITY) / (1 - Math.fround(DUST_MIN_OPACITY)));
    for (let i = 0; i < table.count; i++) if (table.data[i * table.stride + table.opacity] >= least) expected++;
    result.dust = dust.splats === expected && expected < table.count;
    // A view into larger memory is copied, as the rest belongs to others.
    const larger = new Uint8Array(ply.length + 8);
    larger.set(ply, 3);
    const view = larger.subarray(3, 3 + ply.length);
    result.view = (await convertSplats(view, "spz")).splats === 40_000 && view.length === ply.length;
    const control = new AbortController();
    const cancelled = convertSplats(ply.slice(), "sog", { signal: control.signal }).catch((e: Error) => e.name);
    setTimeout(() => control.abort(), 30);
    result.cancelled = await cancelled;
    result.error = await readSplats(new File(["hello"], "x.sog")).catch((e) => e instanceof SplatFormatError && e.code);
    return result;
  },

  async session() {
    await saveSfmSessionToOpfs(cameras(), "lobby.mp4");
    const store = createProjectStore();
    const list = await store.list();
    const ok = list.length === 1 && (await sameCameras(await store.openSfm(list[0].id), cameras()));
    const result = { ok, name: list[0]?.name, source: list[0]?.source, left: await getOpfsSessionMeta() };
    await store.remove(list[0].id);
    return { ...result, files: await files() };
  },

  async projects() {
    const store = createProjectStore();
    const sfm = cameras();
    const { id } = await store.create({ name: "ห้องโถง", source: "video" }, sfm);
    const ply = bytes(FIRST_MODEL, 3);
    const start = performance.now();
    // run.ts kills the browser later on: the count of splats then says how long the model must be.
    await store.saveModel(id, ply, { splats: ply.length, steps: 6, psnr: 30 });
    const saved = performance.now();
    const model = await createProjectStore().openModel(id);
    const opened = performance.now();
    const thumbnail = await new OffscreenCanvas(8, 8).getContext("2d")!.canvas.convertToBlob({ type: "image/jpeg" });
    await Promise.all([
      store.saveThumbnail(id, thumbnail), store.rename(id, "Lobby"),
      store.saveReport(id, { steps: {}, trainMs: 1, training: [], refines: [], cameras: [1], up: null }),
    ]);
    const list = await createProjectStore().list();
    const image = await store.thumbnail(id);
    return {
      cameras: await sameCameras(await store.openSfm(id), sfm), model: !!model && same(await bytesOf(model), ply),
      thumbnail: image?.type === "image/jpeg" && image.size === thumbnail.size, report: (await store.openReport(id))?.trainMs,
      list: list.map(({ name, state, splats, bytes }) => ({ name, state, splats, bytes })),
      usage: await store.usage(), files: await files(),
      saveMs: Math.round(saved - start), openMs: Math.round(opened - saved),
    };
  },

  /** With a quota set by run.ts that leaves no room. */
  async full() {
    const store = createProjectStore();
    const [{ id, bytes: before }] = await store.list();
    const errors: unknown[] = [];
    const note = (e: unknown) => errors.push(e instanceof ProjectStorageError ? { code: e.code, needed: e.needed, free: (e.free ?? -1) >= 0 } : String(e));
    await store.saveModel(id, bytes(60_000_000, 1), { splats: 1, steps: 1, psnr: 1 }).catch(note);
    // As if the estimate had been wrong, so that the browser itself refuses.
    const { estimate } = navigator.storage;
    navigator.storage.estimate = async () => ({ usage: 0, quota: 1e12 });
    await store.saveModel(id, bytes(60_000_000, 1), { splats: 1, steps: 1, psnr: 1 }).catch(note);
    await store.create({ name: "x", source: "photos" }, cameras(10_000_000)).catch(note);
    navigator.storage.estimate = estimate;
    const list = await createProjectStore().list();
    return { errors, untouched: list.length === 1 && list[0].bytes === before, model: (await store.openModel(id))?.size, files: await files() };
  },

  /** Saves until the browser is killed. */
  async saveForever() {
    const store = createProjectStore();
    const id = (await store.list()).find(({ splats }) => splats !== null)!.id;
    const ply = bytes(NEXT_MODEL + 100_000, 7);
    for (let k = 0; ; k++) {
      (globalThis as { saving?: boolean }).saving = true;
      await store.saveModel(id, ply.subarray(0, NEXT_MODEL + k), { splats: NEXT_MODEL + k, steps: k, psnr: 1 });
      await store.create({ name: `extra ${k}`, source: "photos" }, cameras(3_000_000));
    }
  },

  async afterKill() {
    const before = await files();
    const store = createProjectStore();
    const list = await store.list();
    const whole = [];
    for (const { id, splats, name } of list) {
      const sfm = cameras(name.startsWith("extra") ? 3_000_000 : 50_000);
      const model = await store.openModel(id);
      whole.push({
        name, cameras: await sameCameras(await store.openSfm(id), sfm), saves: splats === null || splats === FIRST_MODEL ? 0 : splats - NEXT_MODEL + 1,
        model: splats === null ? model === null : !!model && same(await bytesOf(model), bytes(splats, splats === FIRST_MODEL ? 3 : 7)),
      });
    }
    return { projects: list.length, whole, before, after: await files() };
  },

  async clear() {
    const store = createProjectStore();
    for (const { id } of await store.list()) await store.remove(id);
    return files();
  },

  /** Converts the model run.ts serves, repeated side by side until it has this many splats. */
  async writeModel(format: "spz" | "sog", splats: number) {
    let ply = new Uint8Array(await (await fetch("/model.ply")).arrayBuffer());
    if (splats) ply = repeat(ply, splats);
    const size = ply.length;
    // How long the page itself stands still while the worker is busy.
    let pause = 0;
    let last = performance.now();
    const beat = setInterval(() => {
      pause = Math.max(pause, performance.now() - last);
      last = performance.now();
    }, 5);
    const start = performance.now();
    const result = await convertSplats(ply, format);
    const seconds = (performance.now() - start) / 1000;
    clearInterval(beat);
    written = new File([result.bytes as BlobPart], `m.${format}`);
    return { splats: result.splats, plyMB: size / 1e6, fileMB: written.size / 1e6, seconds, pagePauseMs: pause };
  },
  async readModel() {
    const start = performance.now();
    const ply = await readSplats(written!);
    return { plyMB: ply.length / 1e6, seconds: (performance.now() - start) / 1000 };
  },
};

Object.assign(globalThis, { actions });

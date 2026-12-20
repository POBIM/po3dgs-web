// SPDX-License-Identifier: Apache-2.0
// Runs inside the page of run.mjs: extracts the photos, matches the pairs, reports times.
import { LomaFrontend, type LomaFeatures } from "../../packages/sdk/src/loma/index";

interface Job {
  frames: number[];
  pairs: [number, number][];
  repeat: number;
  /** Also match desktop's own features, which shows the matcher's difference alone. */
  matcherOnly: boolean;
}

// Live GPU buffer bytes, counted at the only two calls that change them.
const memory = { live: 0, peak: 0 };
const proto = (globalThis as unknown as { GPUDevice: { prototype: { createBuffer(d: { size: number }): { destroy(): void } } } }).GPUDevice.prototype;
const createBuffer = proto.createBuffer;
proto.createBuffer = function (descriptor) {
  const buffer = createBuffer.call(this, descriptor);
  const destroy = buffer.destroy;
  let alive = true;
  memory.live += descriptor.size;
  memory.peak = Math.max(memory.peak, memory.live);
  buffer.destroy = function () {
    if (alive) memory.live -= descriptor.size;
    alive = false;
    destroy.call(this);
  };
  return buffer;
};
const peakSince = () => {
  const { peak } = memory;
  memory.peak = memory.live;
  return Math.round(peak / 1e6);
};
const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const seconds = (ms: number[]) => Math.round(ms.reduce((a, b) => a + b, 0) / 100) / 10;
const save = (name: string, data: BufferSource | string) => fetch(`/save/${name}`, { method: "POST", body: data });

async function saveFeatures(name: string, f: LomaFeatures) {
  await save(`${name}.json`, JSON.stringify({ width: f.width, height: f.height, count: f.count }));
  for (const key of ["keypoints", "scores", "descriptors", "rgb"] as const) await save(`${name}.${key}`, f[key] as BufferSource);
}
async function loadReference(id: number): Promise<LomaFeatures> {
  const read = async (key: string) => (await fetch(`/desktop/${id}.${key}`)).arrayBuffer();
  const [keypoints, scores, descriptors, rgb] = await Promise.all(["keypoints", "scores", "descriptors", "rgb"].map(read));
  return { width: 1080, height: 1920, count: scores.byteLength / 4, keypoints: new Float32Array(keypoints), scores: new Float32Array(scores), descriptors: new Float32Array(descriptors), rgb: new Uint8Array(rgb), ...(await (await fetch(`/desktop/${id}.json`)).json()) };
}

async function run(job: Job) {
  const times: Record<string, unknown> = {};
  let start = performance.now();
  const lap = () => {
    const now = performance.now();
    const spent = now - start;
    start = now;
    return Math.round(spent * 10) / 10;
  };
  const loma = await LomaFrontend.create({ modelUrl: "/models/" });
  times.createMs = lap();

  const features = new Map<number, LomaFeatures>();
  const perImage: number[] = [];
  const bitmap = async (path: string) =>
    createImageBitmap(await (await fetch(path)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const load = async (id: number) => {
    const [photo, mask] = await Promise.all([bitmap(`/images/${id}`), bitmap(`/masks/${id}`)]);
    const context = new OffscreenCanvas(mask.width, mask.height).getContext("2d", { willReadFrequently: true })!;
    context.drawImage(mask, 0, 0);
    const rgba = context.getImageData(0, 0, mask.width, mask.height).data;
    mask.close();
    return { photo, mask: Uint8Array.from({ length: rgba.length / 4 }, (_, i) => rgba[4 * i]) };
  };
  const began = performance.now();
  for (const id of job.frames) {
    const { photo, mask } = await load(id);
    lap();
    features.set(id, await loma.extract(photo, mask));
    perImage.push(lap());
    photo.close();
  }
  times.extractAllMs = Math.round(performance.now() - began);
  times.firstImageMs = perImage[0];
  times.imageMs = median(perImage.slice(1));
  times.imagesTotalS = seconds(perImage); // without reading the files
  // Two photos at a time, as an app would call it.
  const images = await Promise.all(job.frames.slice(0, 12).map(async (id) => (await load(id)).photo));
  const overlapped = [...images, ...images];
  lap();
  let next = 0;
  await Promise.all([0, 1].map(async () => {
    while (next < overlapped.length) await loma.extract(overlapped[next++]);
  }));
  times.imageMsOverlapped = Math.round(lap() / overlapped.length);
  for (const image of images) image.close();
  times.extractPeakMB = peakSince();
  await loma.releaseExtractor();
  times.releasedMB = Math.round(memory.live / 1e6);
  peakSince();

  const matchAll = async (of: Map<number, LomaFeatures>, name: string) => {
    const perPair: number[] = [];
    lap();
    for (let r = 0; r < job.repeat; r++) {
      for (const [a, b] of job.pairs) {
        const found = await loma.match(of.get(a)!, of.get(b)!);
        perPair.push(lap());
        if (r === 0) {
          await save(`${name}-${a}-${b}.matches`, found.matches as BufferSource);
          await save(`${name}-${a}-${b}.confidence`, found.confidence as BufferSource);
        }
        lap();
      }
    }
    return perPair;
  };
  const matchBegan = performance.now();
  const perPair = await matchAll(features, "web");
  times.matchAllMs = Math.round(performance.now() - matchBegan);
  times.firstPairMs = Math.round(perPair[0] * 10) / 10;
  times.pairsTotalS = seconds(perPair);
  times.pairMs = Math.round(median(perPair.slice(1)) * 10) / 10;
  times.matchPeakMB = peakSince();
  for (const [id, f] of features) await saveFeatures(`web-${id}`, f);
  if (job.matcherOnly) {
    const own = new Map<number, LomaFeatures>();
    for (const id of job.frames) own.set(id, await loadReference(id));
    await matchAll(own, "own");
  }
  await loma.dispose();
  times.disposedMB = Math.round(memory.live / 1e6);
  times.lifecycle = await lifecycle(await load(job.frames[0]), features.get(job.frames[0])!);
  return times;
}

/** What a second job in the same worker meets: cached models, a new GPU device, a cancelled start. */
async function lifecycle({ photo, mask }: { photo: ImageBitmap; mask: Uint8Array }, first: LomaFeatures) {
  const downloads = () => performance.getEntriesByType("resource").filter((e) => /\.(onnx|bin)$/.test(e.name)).length;
  const before = downloads();
  let progress = [0, 0];
  const began = performance.now();
  const loma = await LomaFrontend.create({ modelUrl: "/models/", onProgress: (...p) => { progress = p; } });
  const createMs = Math.round(performance.now() - began);
  const again = await loma.extract(photo, mask);
  const { matches } = await loma.match(again, again);
  const unusable = await loma.dispose().then(() => loma.extract(photo)).then(() => "worked", (e: Error) => `${e.name}: ${e.message}`);
  const aborted = await LomaFrontend.create({ modelUrl: "/models/", signal: AbortSignal.abort() }).then(() => "worked", (e: Error) => e.name);
  return {
    createMs, downloads: [before, downloads()], progress, aborted, unusable,
    sameFeatures: again.keypoints.every((v, i) => v === first.keypoints[i]) && again.descriptors.every((v, i) => v === first.descriptors[i]),
    selfMatches: `${matches.length / 2} of ${again.count}`, liveMB: Math.round(memory.live / 1e6),
  };
}

self.onmessage = async ({ data }: MessageEvent<Job>) => {
  try {
    self.postMessage({ times: await run(data) });
  } catch (error) {
    const e = error as Error;
    self.postMessage({ error: `${e.name}: ${e.message}\n${e.stack}` });
  }
};

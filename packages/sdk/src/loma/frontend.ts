// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs: extract_impl, write_body).
import { HANDHELD } from "../resources/device";
import { LomaGpu } from "./gpu";
import { decodeKeypoints, type Detections } from "./keypoints";
import { mutualMatches, normalizedKeypoints } from "./matches";
import { MatcherNet } from "./matcher";
import { loadModels } from "./models";
import { DescriptorNet, DetectorNet, Room, type Weights } from "./net";
import { detectorSize, resizeRgba } from "./preprocess";
import { DESCRIPTOR_SIDE, descriptorTaps } from "./taps";
import { DESCRIPTOR_LENGTH, type LomaFeatures, type LomaMatches, type RgbaImage } from "./types";
import { uploadPart } from "./upload";

export interface LomaOptions {
  /** Folder that serves `manifest.json` and the model files (tools/loma-bench/convert.py). */
  modelUrl: string | URL;
  /** Most features per photo (desktop: 2048). */
  cap?: number;
  /** Long side of the detector's input in pixels (desktop: 1600; on a phone 1024 by default). */
  maxImageSize?: number;
  /** Matches below this score are dropped (desktop: 0.2). */
  minScore?: number;
  /** Bytes of the model download; cached files count at once. */
  onProgress?: (loadedBytes: number, totalBytes: number) => void;
  signal?: AbortSignal;
}

/** Photos in two sizes, such as upright and wide, take turns. */
const KEPT_SIZES = 2;
/** Keypoints of a photo that the matcher has room for from the start, as many as the mapper uses. */
const MATCHED = 2048;

/**
 * LoMa-B on WebGPU, in our own shaders: DaD detector, DeDoDe-G descriptor (DINOv2 with 4-bit
 * weights), LoMa matcher. The GPU takes their work in the order it comes, so calls may overlap.
 * Use it in a dedicated worker. Every method throws `LomaUnsupportedError` when the GPU cannot do it.
 */
export class LomaFrontend {
  /** One for each size of photos: their shaders are made for it. */
  private readonly detectors = new Map<string, Promise<DetectorNet>>();
  private descriptor: Promise<DescriptorNet> | null = null;
  /** The detectors and the descriptor work one after the other, in the same memory. */
  private readonly room = new Room();
  private matcher: { room: number; net: Promise<MatcherNet> } | null = null;

  private constructor(
    private readonly gpu: LomaGpu,
    /** Null once the extractor is released. */
    private weights: (Weights & { grid: number }) | null,
    private readonly matcherWeights: Weights,
    private readonly cap: number,
    private readonly maxImageSize: number,
    private readonly minScore: number
  ) {}

  /** Checks the GPU first, then downloads the models; networks are built when first used. */
  static async create(options: LomaOptions): Promise<LomaFrontend> {
    const gpu = await LomaGpu.open();
    try {
      const base = new URL(options.modelUrl, globalThis.location?.href);
      if (!base.pathname.endsWith("/")) base.pathname += "/";
      const { network, matcher } = await loadModels(base, options.onProgress, options.signal, (data) => gpu.run("load the LoMa networks", () => uploadPart(gpu.device, data)));
      return new LomaFrontend(gpu, { ...network, woven: new Map() }, { ...matcher, woven: new Map() }, options.cap ?? 2048, options.maxImageSize ?? (HANDHELD ? 1024 : 1600), options.minScore ?? 0.2);
    } catch (error) {
      gpu.device.destroy();
      throw error;
    }
  }

  /**
   * Features of one photo. `mask` has one byte per pixel of the photo; features where it is below
   * 254 are dropped. Two calls may overlap: the second prepares its photo while the GPU works.
   */
  async extract(image: ImageBitmap | RgbaImage, mask?: Uint8Array): Promise<LomaFeatures> {
    // Let the GPU start on a photo that is ready before this one keeps the thread busy.
    await new Promise((resume) => setTimeout(resume));
    const photo = "data" in image ? image : readPixels(image);
    const { width, height } = photo;
    if (mask && mask.length !== width * height) throw new Error("The mask must have the size of the photo.");
    const [w, h] = detectorSize(width, height, this.maxImageSize);
    const resized = resizeRgba(photo, w, h);
    // Desktop resizes the detector's image again, not the photo.
    const small = resizeRgba(resized, DESCRIPTOR_SIDE, DESCRIPTOR_SIDE);
    // While the GPU has work, this thread is free.
    const logits = await this.gpu.run("detect keypoints", async () => {
      // The shaders of the descriptor are ready the sooner; what fails there is told where it is used.
      const descriptor = () => void this.descriptorNet().catch(() => undefined);
      // The network that comes second makes do with the maps of the first. On a phone, where photos are small, the descriptor has the larger ones.
      if (HANDHELD) descriptor();
      const detector = this.detectorFor(w, h);
      descriptor();
      return (await detector).run(resized.data);
    });
    const detections = decodeKeypoints(logits, w, h, this.cap);
    if (detections.count === 0) return collect(photo, mask, detections, new Float32Array(0));
    const taps = descriptorTaps(detections.points);
    const descriptors = await this.gpu.run("describe keypoints", async () => (await this.descriptorNet()).run(small.data, taps));
    return collect(photo, mask, detections, descriptors);
  }

  /** Frees the memory of the detector and descriptor. No photo can be extracted afterwards. */
  async releaseExtractor(): Promise<void> {
    const nets = [...this.detectors.values(), ...(this.descriptor ? [this.descriptor] : [])];
    const parts = this.weights?.parts ?? [];
    this.detectors.clear();
    this.descriptor = null;
    this.weights = null;
    for (const net of await Promise.allSettled(nets)) if (net.status === "fulfilled") net.value.destroy();
    for (const part of parts) part.destroy();
  }

  /** A photo is known by its `keypoints`, the same array for all its pairs: its first layer stays on the GPU for a while. */
  async match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches> {
    if (a.count === 0 || b.count === 0) return { matches: new Uint32Array(0), confidence: new Float32Array(0) };
    const [first, second] = [a, b].map((photo) => ({
      photo: photo.keypoints,
      count: photo.count,
      read: () => ({ keypoints: normalizedKeypoints(photo), descriptors: photo.descriptors }),
    }));
    const { best0, best1, score0 } = await this.gpu.run("match features", async () => (await this.matcherFor(Math.max(a.count, b.count))).run(first, second));
    return mutualMatches(best0, best1, score0, this.minScore);
  }

  /** Frees everything, the GPU device included. The object cannot be used afterwards. */
  async dispose(): Promise<void> {
    await this.releaseExtractor();
    this.gpu.device.destroy();
  }

  private held() {
    if (!this.weights) throw new Error("The LoMa networks were released.");
    return this.weights;
  }

  private detectorFor(width: number, height: number): Promise<DetectorNet> {
    const key = `${width}x${height}`;
    const net = this.detectors.get(key) ?? DetectorNet.create(this.gpu.device, this.held(), width, height, this.room);
    this.detectors.delete(key);
    this.detectors.set(key, net); // the last one used is the last one in the map
    if (this.detectors.size > KEPT_SIZES) {
      const [oldest, unused] = this.detectors.entries().next().value!;
      this.detectors.delete(oldest);
      void unused.then((old) => old.destroy(), () => undefined);
    }
    return net;
  }

  private descriptorNet(): Promise<DescriptorNet> {
    return (this.descriptor ??= DescriptorNet.create(this.gpu.device, this.held(), this.held().grid, this.cap, this.room));
  }

  /** Its memory grows with the square of the keypoints, so it only has room for as many as came so far. */
  private matcherFor(count: number): Promise<MatcherNet> {
    if (!this.matcher || this.matcher.room < count) {
      void this.matcher?.net.then((old) => old.destroy(), () => undefined);
      const room = Math.max(count, MATCHED);
      this.matcher = { room, net: MatcherNet.create(this.gpu.device, this.matcherWeights, room) };
    }
    return this.matcher.net;
  }
}

function readPixels(image: ImageBitmap): RgbaImage {
  const context = new OffscreenCanvas(image.width, image.height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("The photo could not be read.");
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, image.width, image.height);
}

/** Keeps the detections inside the photo and its mask, with their colours. */
function collect(photo: RgbaImage, mask: Uint8Array | undefined, found: Detections, descriptors: Float32Array): LomaFeatures {
  const { width, height, data } = photo;
  const kept: number[] = [];
  const pixels: number[] = [];
  const keypoints: number[] = [];
  for (let k = 0; k < found.count; k++) {
    const u = (found.points[2 * k] + 1) * 0.5 * width;
    const v = (found.points[2 * k + 1] + 1) * 0.5 * height;
    if (!(u < width && v < height)) continue;
    const pixel = Math.floor(v) * width + Math.floor(u);
    if (mask && mask[pixel] < 254) continue;
    kept.push(k);
    pixels.push(pixel);
    keypoints.push(u, v);
  }
  const all = kept.length === found.count;
  const features: LomaFeatures = {
    width,
    height,
    count: kept.length,
    keypoints: Float32Array.from(keypoints),
    scores: Float32Array.from(kept, (k) => found.scores[k]),
    descriptors: all ? descriptors : new Float32Array(kept.length * DESCRIPTOR_LENGTH),
    rgb: new Uint8Array(kept.length * 3),
  };
  kept.forEach((k, i) => {
    if (!all) features.descriptors.set(descriptors.subarray(k * DESCRIPTOR_LENGTH, (k + 1) * DESCRIPTOR_LENGTH), i * DESCRIPTOR_LENGTH);
    features.rgb.set(data.subarray(pixels[i] * 4, pixels[i] * 4 + 3), i * 3);
  });
  // A number less itself is 0, unless it is infinite or none.
  let invalid = 0;
  for (let i = 0; i < features.descriptors.length; i++) invalid += features.descriptors[i] - features.descriptors[i];
  if (invalid !== 0) throw new Error("The LoMa descriptor returned invalid values.");
  return features;
}

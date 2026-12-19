// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/src/loma.rs: extract_impl, write_body, CoremlMatcher).
import * as ort from "onnxruntime-web/webgpu";
import { LomaGpu } from "./gpu";
import { decodeKeypoints, type Detections } from "./keypoints";
import { mutualMatches, normalizedKeypoints } from "./matches";
import { loadModels, type Model, type ModelName } from "./models";
import { DESCRIPTOR_NORMALIZATION, DETECTOR_NORMALIZATION, detectorSize, halfPlanes, resizeRgb } from "./preprocess";
import { DESCRIPTOR_SIDE, descriptorTaps, type Taps } from "./taps";
import { DESCRIPTOR_LENGTH, type LomaFeatures, type LomaMatches, type RgbaImage } from "./types";

export interface LomaOptions {
  /** Folder that serves `manifest.json` and the model files (tools/loma-bench/convert.py). */
  modelUrl: string | URL;
  /** Folder that serves onnxruntime-web's .wasm file; by default the bundler's copy is used. */
  wasmUrl?: string;
  /** Most features per photo (desktop: 2048). */
  cap?: number;
  /** Long side of the detector's input in pixels (desktop: 1600). */
  maxImageSize?: number;
  /** Matches below this score are dropped (desktop: 0.2). */
  minScore?: number;
  /** Bytes of the model download; cached files count at once. */
  onProgress?: (loadedBytes: number, totalBytes: number) => void;
  signal?: AbortSignal;
}

/**
 * LoMa-B on WebGPU: DaD detector, DeDoDe-G descriptor (DINOv2 with 4-bit weights), LoMa matcher.
 * Use it in a dedicated worker. Every method throws `LomaUnsupportedError` when the GPU cannot do it.
 */
export class LomaFrontend {
  private readonly detectors = new Map<string, ort.InferenceSession>();
  private descriptor: ort.InferenceSession | null = null;
  private matcher: ort.InferenceSession | null = null;
  private queue: Promise<unknown> = Promise.resolve();

  private constructor(
    private readonly gpu: LomaGpu,
    private models: Partial<Record<ModelName, Model>>,
    private readonly cap: number,
    private readonly maxImageSize: number,
    private readonly minScore: number
  ) {}

  /** Checks the GPU first, then downloads the models; networks are built when first used. */
  static async create(options: LomaOptions): Promise<LomaFrontend> {
    const gpu = await LomaGpu.open();
    try {
      ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages cannot send
      ort.env.logLevel = "error";
      if (options.wasmUrl) ort.env.wasm.wasmPaths = options.wasmUrl;
      const base = new URL(options.modelUrl, globalThis.location?.href);
      if (!base.pathname.endsWith("/")) base.pathname += "/";
      const models = await loadModels(base, options.onProgress, options.signal);
      return new LomaFrontend(gpu, models, options.cap ?? 2048, options.maxImageSize ?? 1600, options.minScore ?? 0.2);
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
    const resized = resizeRgb(photo, 4, w, h);
    const detectorInput = halfPlanes(resized, DETECTOR_NORMALIZATION);
    // Desktop resizes the detector's image again, not the photo.
    const descriptorInput = halfPlanes(resizeRgb(resized, 3, DESCRIPTOR_SIDE, DESCRIPTOR_SIDE), DESCRIPTOR_NORMALIZATION);

    return this.exclusive(async () => {
      const detector = await this.detectorFor(w, h);
      const { logits } = await this.run("detect keypoints", detector, {
        image: new ort.Tensor("float16", detectorInput, [1, 3, h, w]),
      });
      const detections = decodeKeypoints(logits.data as Float32Array, w, h, this.cap);
      const descriptors = await this.describe(descriptorInput, detections.points);
      return collect(photo, mask, detections, descriptors);
    });
  }

  private async describe(image: Uint16Array, points: Float32Array): Promise<Float32Array> {
    if (points.length === 0) return new Float32Array(0);
    this.descriptor ??= await this.session("descriptor", {});
    delete this.models.descriptor; // its weights are on the GPU now
    const taps = descriptorTaps(points);
    const { descriptors } = await this.run("describe keypoints", this.descriptor, {
      image: new ort.Tensor("float16", image, [1, 3, DESCRIPTOR_SIDE, DESCRIPTOR_SIDE]),
      ...mapTaps("fine", taps.fine),
      ...mapTaps("middle", taps.middle),
      ...mapTaps("coarse", taps.coarse),
      inside: new ort.Tensor("float32", taps.inside, [1, taps.inside.length]),
    });
    return descriptors.data as Float32Array;
  }

  /** Frees the memory of the detector and descriptor. No photo can be extracted afterwards. */
  releaseExtractor(): Promise<void> {
    return this.exclusive(async () => {
      for (const session of [...this.detectors.values(), this.descriptor]) await session?.release();
      this.detectors.clear();
      this.descriptor = null;
      delete this.models.detector;
      delete this.models.descriptor;
    });
  }

  async match(a: LomaFeatures, b: LomaFeatures): Promise<LomaMatches> {
    return (await this.matchBatch([[a, b]]))[0];
  }

  /** Matches several pairs; those with equal feature counts run as one batch on the GPU. */
  async matchBatch(pairs: readonly (readonly [LomaFeatures, LomaFeatures])[]): Promise<LomaMatches[]> {
    const results = pairs.map((): LomaMatches => ({ matches: new Uint32Array(0), confidence: new Float32Array(0) }));
    const groups = new Map<string, number[]>();
    pairs.forEach(([a, b], k) => {
      if (a.count === 0 || b.count === 0) return;
      const key = `${a.count}x${b.count}`;
      groups.set(key, [...(groups.get(key) ?? []), k]);
    });
    await this.exclusive(async () => {
      this.matcher ??= await this.session("matcher", {});
      for (const group of groups.values()) {
        const sides = [0, 1].map((side) => group.map((k) => pairs[k][side]));
        const { best0, best1, score0 } = await this.run("match features", this.matcher, {
          ...matcherInputs("0", sides[0]),
          ...matcherInputs("1", sides[1]),
        });
        const [n0, n1] = [sides[0][0].count, sides[1][0].count];
        group.forEach((k, i) => {
          results[k] = mutualMatches(
            (best0.data as Int32Array).subarray(i * n0, (i + 1) * n0),
            (best1.data as Int32Array).subarray(i * n1, (i + 1) * n1),
            (score0.data as Float32Array).subarray(i * n0, (i + 1) * n0),
            this.minScore
          );
        });
      }
    });
    return results;
  }

  /** Frees everything, the GPU device included. The object cannot be used afterwards. */
  async dispose(): Promise<void> {
    await this.releaseExtractor();
    await this.exclusive(async () => {
      await this.matcher?.release();
      this.matcher = null;
      this.models = {};
      this.gpu.device.destroy();
    });
  }

  /** ONNX Runtime runs one thing at a time. */
  private exclusive<T>(work: () => Promise<T>): Promise<T> {
    const result = this.queue.then(work);
    this.queue = result.catch(() => undefined);
    return result;
  }

  /** The detector is built for one image size: its shaders and buffers are then made once. */
  private async detectorFor(width: number, height: number): Promise<ort.InferenceSession> {
    const key = `${width}x${height}`;
    let session = this.detectors.get(key);
    if (!session) {
      session = await this.session("detector", { height, width });
      this.detectors.set(key, session);
    }
    return session;
  }

  private session(name: ModelName, freeDimensionOverrides: Record<string, number>): Promise<ort.InferenceSession> {
    const model = this.models[name];
    if (!model) throw new Error(`The LoMa ${name} was released.`);
    return this.gpu.run(`load the LoMa ${name}`, () =>
      ort.InferenceSession.create(model.graph, {
        // ONNX Runtime puts these on the GPU without a copy in its own memory, which never shrinks.
        externalData: model.weights,
        // Keeping no spare buffers between runs halves the peak memory and costs about 5% time.
        executionProviders: [{ name: "webgpu", device: this.gpu.device as never, storageBufferCacheMode: "lazyRelease" }],
        freeDimensionOverrides,
        graphOptimizationLevel: "all",
        logSeverityLevel: 3, // errors; it warns about shape arithmetic on the CPU, which is meant to be there
      })
    );
  }

  private run(what: string, session: ort.InferenceSession, feeds: Record<string, ort.Tensor>) {
    return this.gpu.run(what, () => session.run(feeds));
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
  const features: LomaFeatures = {
    width,
    height,
    count: kept.length,
    keypoints: Float32Array.from(keypoints),
    scores: Float32Array.from(kept, (k) => found.scores[k]),
    descriptors: new Float32Array(kept.length * DESCRIPTOR_LENGTH),
    rgb: new Uint8Array(kept.length * 3),
  };
  kept.forEach((k, i) => {
    const descriptor = descriptors.subarray(k * DESCRIPTOR_LENGTH, (k + 1) * DESCRIPTOR_LENGTH);
    if (!descriptor.every(Number.isFinite)) throw new Error("The LoMa descriptor returned invalid values.");
    features.descriptors.set(descriptor, i * DESCRIPTOR_LENGTH);
    features.rgb.set(data.subarray(pixels[i] * 4, pixels[i] * 4 + 3), i * 3);
  });
  return features;
}

function mapTaps(name: string, { index, weight }: Taps): Record<string, ort.Tensor> {
  return {
    [`${name}_index`]: new ort.Tensor("int32", index, [index.length]),
    [`${name}_weight`]: new ort.Tensor("float32", weight, [weight.length]),
  };
}

/** One side of a batch of pairs; every photo has the same number of features. */
function matcherInputs(side: "0" | "1", photos: LomaFeatures[]): Record<string, ort.Tensor> {
  const { count } = photos[0];
  const batch = photos.length;
  const keypoints = new Float32Array(batch * count * 2);
  const descriptors = new Float32Array(batch * count * DESCRIPTOR_LENGTH);
  photos.forEach((photo, i) => {
    keypoints.set(normalizedKeypoints(photo), i * count * 2);
    descriptors.set(photo.descriptors, i * count * DESCRIPTOR_LENGTH);
  });
  const positions = BigInt64Array.from({ length: batch * count }, (_, i) => BigInt(i));
  return {
    [`kpts${side}`]: new ort.Tensor("float32", keypoints, [batch, count, 2]),
    [`desc${side}`]: new ort.Tensor("float32", descriptors, [batch, count, DESCRIPTOR_LENGTH]),
    [`position${side}`]: new ort.Tensor("int64", positions, [batch, count]),
  };
}

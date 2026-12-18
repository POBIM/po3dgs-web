import type { ExternalFeaturesPayload } from "./types.js";

/**
 * Pluggable interface for external neural feature extractors/matchers
 * (for example `onnxruntime-web` running XFeat, SuperPoint+LightGlue, or LoMa on WebGPU).
 *
 * No `.onnx` model weights are bundled in `po3dgs-web`; callers supply model URLs and
 * retain their own upstream model-weight license compliance.
 */
export interface FeatureMatcherFrontend {
  readonly name: string;
  extractAndMatch(
    imageNames: string[],
    imageBlobs: Uint8Array[],
    onProgress?: (stage: string, progress: number) => void
  ): Promise<ExternalFeaturesPayload>;
}

/**
 * Optional pluggable sky/foreground mask generator (e.g. `skyseg.onnx` MIT via `onnxruntime-web`).
 * Returns per-pixel alpha mask (`0 = ignore/sky, 255 = keep`) of length `width * height`.
 */
export interface MaskFrontend {
  readonly name: string;
  predictAlphaMask(rgba: Uint8Array, width: number, height: number): Promise<Uint8Array>;
}

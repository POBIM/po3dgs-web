// SPDX-License-Identifier: MIT
import type { SplatCloud } from "../viewer/types";

export type SplatFormat = "ply" | "spz" | "sog";

export interface ConvertOptions {
  /** Leave out splats less opaque than this, 0 to 1: the "reduce dust" action, with `DUST_MIN_OPACITY`. */
  minOpacity?: number;
  signal?: AbortSignal;
  onProgress?: (progress: number) => void;
}

/**
 * Converts a trained `.ply` in a worker, so that the page stays responsive.
 *
 * The model is handed over to the worker instead of copied, as it can take more than a gigabyte:
 * `ply` is empty afterwards. Pass `ply.slice()` to keep it. Fails with a `SplatFormatError`.
 */
export type ConvertSplats = (ply: Uint8Array, to: SplatFormat, options?: ConvertOptions) => Promise<{ bytes: Uint8Array; splats: number }>;

/** Reads a model file of any of the formats back into a `.ply`, to look at it. Fails with a `SplatFormatError`. */
export type ReadSplats = (file: Blob) => Promise<Uint8Array>;

/** Reads a model file of any of the formats for a `SceneViewer`. Fails with a `SplatFormatError`. */
export type ViewSplats = (file: Blob, options?: Pick<ConvertOptions, "minOpacity" | "signal">) => Promise<SplatCloud>;

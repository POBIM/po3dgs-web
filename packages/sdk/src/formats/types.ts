// SPDX-License-Identifier: MIT
export type SplatFormat = "ply" | "spz" | "sog";

export interface ConvertOptions {
  /** Leave out splats less opaque than this, 0 to 1: the "reduce dust" action. */
  minOpacity?: number;
  signal?: AbortSignal;
  onProgress?: (progress: number) => void;
}

/** Converts a trained `.ply` in a worker, so that the page stays responsive. */
export type ConvertSplats = (ply: Uint8Array, to: SplatFormat, options?: ConvertOptions) => Promise<{ bytes: Uint8Array; splats: number }>;

/** Reads a model file of any of the formats back into a `.ply`, to look at it. */
export type ReadSplats = (file: File) => Promise<Uint8Array>;

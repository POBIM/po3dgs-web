// SPDX-License-Identifier: MIT
/**
 * What a web page can know about the computer. Browsers do not tell how busy the whole machine is,
 * so these numbers are about this app, except `pressure`. A number that a browser does not offer is
 * null: show it as unavailable, never as zero.
 */
export interface ResourceSample {
  /** `performance.now()` of the sample. */
  at: number;
  cpu: {
    /** Share of one core the app's threads used since the last sample; over 1 with several threads. */
    cores: number | null;
    /** Logical cores of the computer. */
    total: number | null;
    /** How loaded the whole computer is (Compute Pressure API). */
    pressure: "nominal" | "fair" | "serious" | "critical" | null;
  };
  gpu: {
    /**
     * Share of the time since the last sample in which the GPU had work of this app waiting or
     * running, 0 to 1. The GPU itself can be less busy, while the browser prepares that work. Null
     * while a video is decoded, because that work cannot be measured.
     */
    busy: number | null;
    /** Bytes in GPU buffers and textures the app holds. */
    bytes: number | null;
  };
  ram: {
    /** Bytes the app holds in main memory, as far as the browser tells: the sum of `parts`. */
    bytes: number;
    /** The computer's memory, as coarse as the browser gives it. */
    total: number | null;
    parts: Array<{ part: "trainer" | "mapper" | "script" | "photos"; bytes: number }>;
  };
}

export interface ResourceMonitor {
  /** The newest sample, the same object until the next one. */
  readonly latest: ResourceSample | null;
  /** Samples once a second while someone listens and the page is visible. */
  subscribe(listener: () => void): () => void;
}

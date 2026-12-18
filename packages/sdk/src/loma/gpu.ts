// SPDX-License-Identifier: Apache-2.0
import { LomaUnsupportedError } from "./types";

// The parts of WebGPU used here; TypeScript's DOM library does not declare them yet.
interface Adapter {
  features: ReadonlySet<string>;
  limits: Record<string, number>;
  requestDevice(descriptor: { requiredFeatures: string[]; requiredLimits: Record<string, number> }): Promise<Device>;
}
interface Device extends EventTarget {
  lost: Promise<{ reason: string; message: string }>;
  destroy(): void;
}

/** Limits ONNX Runtime makes use of when the adapter offers more than the WebGPU minimum. */
const LIMITS = [
  "maxBufferSize",
  "maxStorageBufferBindingSize",
  "maxStorageBuffersPerShaderStage",
  "maxComputeWorkgroupStorageSize",
  "maxComputeInvocationsPerWorkgroup",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupsPerDimension",
];

/** A GPU device of our own, so that `destroy` returns all its memory, and its first error. */
export class LomaGpu {
  private failure: string | null = null;

  private constructor(readonly device: Device) {
    device.addEventListener("uncapturederror", (event) => {
      this.failure ??= (event as Event & { error: { message: string } }).error.message;
    });
    void device.lost.then(({ reason, message }) => {
      this.failure ??= reason === "destroyed" ? "the device was released" : message || "the device was lost";
    });
  }

  static async open(): Promise<LomaGpu> {
    const gpu = (globalThis.navigator as Navigator & { gpu?: { requestAdapter(o: object): Promise<Adapter | null> } })?.gpu;
    if (!gpu) throw new LomaUnsupportedError("This browser has no WebGPU.");
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new LomaUnsupportedError("WebGPU found no usable GPU.");
    if (!adapter.features.has("shader-f16")) {
      throw new LomaUnsupportedError("This GPU does not offer 16-bit shaders (shader-f16).");
    }
    const requiredFeatures = ["shader-f16", "subgroups"].filter((f) => adapter.features.has(f));
    const requiredLimits = Object.fromEntries(LIMITS.filter((l) => adapter.limits[l]).map((l) => [l, adapter.limits[l]]));
    try {
      return new LomaGpu(await adapter.requestDevice({ requiredFeatures, requiredLimits }));
    } catch (cause) {
      throw new LomaUnsupportedError("The GPU device could not be opened.", { cause });
    }
  }

  /** Runs GPU work; anything that goes wrong there means this GPU cannot run the networks. */
  async run<T>(what: string, work: () => Promise<T>): Promise<T> {
    let result: T;
    try {
      result = await work();
    } catch (cause) {
      const reason = this.failure ?? (cause instanceof Error ? cause.message : String(cause));
      throw new LomaUnsupportedError(`The GPU could not ${what}: ${reason}`, { cause });
    }
    // Out-of-memory and validation errors do not reject the run; its output would be garbage.
    if (this.failure) throw new LomaUnsupportedError(`The GPU could not ${what}: ${this.failure}`);
    return result;
  }
}

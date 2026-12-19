// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap shaders/project_cube.wgsl and src/projection.rs (f4d9086); see NOTICE.
/// <reference types="@webgpu/types" />
/**
 * Cuts panoramas into flat views on the GPU. The panorama goes there without passing through
 * JavaScript, and only finished JPEG files come back.
 */
import { viewCameras, type ViewPlan } from "./layout";

// Pixel centres are at 0.5. The four nearest pixels are weighted as they are stored, as the desktop
// does; a sampler would round the weights. Left and right edge of a panorama are one place.
const SHADER = /* wgsl */ `
struct View { r0: vec4f, r1: vec4f, r2: vec4f, lens: vec4f }
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> view: View;

@vertex
fn cover(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn blend(uv: vec2f, wrap: bool) -> vec4f {
  let size = vec2i(textureDimensions(source));
  let base = vec2i(floor(uv));
  let part = fract(uv);
  var x = vec2i(base.x, base.x + 1);
  x = select(clamp(x, vec2i(0), vec2i(size.x - 1)), (x % size.x + size.x) % size.x, wrap);
  let y = clamp(vec2i(base.y, base.y + 1), vec2i(0), vec2i(size.y - 1));
  let top = mix(textureLoad(source, vec2i(x.x, y.x), 0), textureLoad(source, vec2i(x.y, y.x), 0), part.x);
  let bottom = mix(textureLoad(source, vec2i(x.x, y.y), 0), textureLoad(source, vec2i(x.y, y.y), 0), part.x);
  return vec4f(mix(top, bottom, part.y).rgb, 1.0);
}

@fragment
fn project(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let camera = vec3f((at.xy - view.lens.xy) / view.lens.z, 1.0);
  let ray = vec3f(dot(view.r0.xyz, camera), dot(view.r1.xyz, camera), dot(view.r2.xyz, camera));
  let turn = vec2f(atan2(ray.x, ray.z) / 6.283185307179586, atan2(ray.y, length(ray.xz)) / 3.141592653589793);
  return blend((turn + 0.5) * vec2f(textureDimensions(source)) - 0.5, true);
}

/** The whole panorama smaller, like the resize in front of the feature detector. */
@fragment
fn reduce(@builtin(position) at: vec4f) -> @location(0) vec4f {
  return blend(max(at.xy * vec2f(textureDimensions(source)) / view.lens.xy - 0.5, vec2f(0.0)), false);
}`;

interface Target {
  canvas: OffscreenCanvas;
  context: GPUCanvasContext;
  pipeline: GPURenderPipeline;
  bindings: GPUBindGroup;
}

export interface ProjectedPanorama {
  /** In the order of `viewCameras`. */
  views: Blob[];
  /** The whole panorama at the size the features are looked for. */
  small: Blob;
}

/** Width of the panoramas that the cameras are placed with: the feature detector's input. */
export const PANORAMA_WIDTH = 1600;

export class PanoramaProjector {
  private failure: string | null = null;
  private readonly device: GPUDevice;
  private readonly source: GPUTexture;
  private readonly targets: Target[];

  private constructor(device: GPUDevice, source: GPUTexture, targets: Target[]) {
    this.device = device;
    this.source = source;
    this.targets = targets;
    device.addEventListener("uncapturederror", (event) => {
      this.failure ??= event.error.message;
    });
    void device.lost.then(({ reason, message }) => {
      if (reason !== "destroyed") this.failure ??= message || "the GPU was lost";
    });
  }

  /** For panoramas of one size. */
  static async open(width: number, height: number, plan: ViewPlan): Promise<PanoramaProjector> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("WebGPU found no usable GPU.");
    if (width > adapter.limits.maxTextureDimension2D) {
      throw new Error(`This GPU takes pictures up to ${adapter.limits.maxTextureDimension2D} pixels wide; these are ${width}.`);
    }
    const device = await adapter.requestDevice({ requiredLimits: { maxTextureDimension2D: Math.max(8192, width) } });
    const source = device.createTexture({
      size: [width, height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const format = navigator.gpu.getPreferredCanvasFormat();
    const module = device.createShaderModule({ code: SHADER });
    const pipeline = (entryPoint: string) =>
      device.createRenderPipelineAsync({ layout: "auto", vertex: { module, entryPoint: "cover" }, fragment: { module, entryPoint, targets: [{ format }] } });
    const [project, reduce] = await Promise.all([pipeline("project"), pipeline("reduce")]);

    const target = (pipeline: GPURenderPipeline, w: number, h: number, uniform: number[]): Target => {
      const canvas = new OffscreenCanvas(w, h);
      const context = canvas.getContext("webgpu");
      if (!context) throw new Error("This browser cannot draw with WebGPU in a worker.");
      context.configure({ device, format, alphaMode: "opaque" });
      const buffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, new Float32Array(uniform));
      const entries = [{ binding: 0, resource: source.createView() }, { binding: 1, resource: { buffer } }];
      return { canvas, context, pipeline, bindings: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) };
    };
    const rows = (rotation: readonly (readonly number[])[]) => rotation.flatMap((row) => [...row, 0]);
    const small = Math.min(width, PANORAMA_WIDTH);
    return new PanoramaProjector(device, source, [
      ...viewCameras(plan).map((v) => target(project, v.width, v.height, [...rows(v.rotation), v.width / 2, v.height / 2, v.focal, 0])),
      target(reduce, small, small / 2, [...rows([[0, 0, 0], [0, 0, 0], [0, 0, 0]]), small, small / 2, 0, 0]),
    ]);
  }

  /** The picture is free again as soon as this returns its promise. One call at a time. */
  async project(panorama: VideoFrame | ImageBitmap, quality: number): Promise<ProjectedPanorama> {
    const { device, source } = this;
    device.queue.copyExternalImageToTexture({ source: panorama }, { texture: source }, [source.width, source.height]);
    const encoder = device.createCommandEncoder();
    for (const { context, pipeline, bindings } of this.targets) {
      const view = context.getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.draw(3);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    // The canvases hold these pictures until this task ends, so all have to be asked for now.
    const files = await Promise.all(this.targets.map(({ canvas }) => canvas.convertToBlob({ type: "image/jpeg", quality })));
    if (this.failure) throw new Error(this.failure);
    const small = files.pop()!;
    return { views: files, small };
  }

  close(): void {
    this.device.destroy();
  }
}

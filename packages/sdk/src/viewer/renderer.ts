// SPDX-License-Identifier: MIT
import { dot, type Picture, type Pose, type Vec3 } from "./camera";
import { BYTES_PER_SPLAT } from "./cloud";
import { BACKDROP, CAMERAS, LINES, LINES_PER_CAMERA, PHOTO, POINTS, RESOLVE, SPLATS } from "./shaders";

/** Overlapping splats add up in float; only the finished picture is cut to 8 bits. */
const BLEND_FORMAT: GPUTextureFormat = "rgba16float";
const DEPTH_FORMAT: GPUTextureFormat = "depth32float";
const OVER: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
  alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
};
const VIEW_FLOATS = 32;
const FRAME_FLOATS = 12;
export const FLOATS_PER_CAMERA = 10;
export const FLOATS_PER_LINE = 11;

/** What one picture shows. Sizes are in CSS pixels, distances in the scene's units. */
export interface Scene {
  pose: Pose;
  backdrop: readonly [top: Vec3, bottom: Vec3];
  splatScale: number;
  pointSize: number;
  focus: number;
  cameraDepth: number;
  cameraAlpha: number;
  now: number;
  selected: number;
  /** Draw the splats exactly as they are trained. */
  trained: boolean;
}

/** The picture of the camera looked through, in pixels of the canvas. */
export interface Frame {
  picture: Picture;
  /** Half its width and height at a distance of 1. */
  slope: ArrayLike<number>;
  /** Share of it that shows the photo, from the left. */
  split: number;
  /** Distortion of the photo. */
  k: number;
  /** How solid the dark around it is, 0 to 1. */
  shade: number;
}

/** A cloud on the GPU with the order to draw it in. */
export interface GpuCloud {
  count: number;
  splats: GPUBuffer;
  order: GPUBuffer;
  group: GPUBindGroup;
}

/** The textures a picture is blended in, of one size. */
export class Target {
  readonly color: GPUTexture;
  readonly resolve: GPUBindGroup;
  private depthTexture: GPUTexture | null = null;
  private readonly sizeBuffer: GPUBuffer;

  constructor(
    private readonly renderer: Renderer,
    readonly width: number,
    readonly height: number,
    outWidth: number,
    outHeight: number
  ) {
    const { device } = renderer;
    this.color = device.createTexture({
      size: [width, height],
      format: BLEND_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.sizeBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.sizeBuffer, 0, new Float32Array([outWidth, outHeight, 0, 0]));
    this.resolve = device.createBindGroup({
      layout: renderer.resolveLayout,
      entries: [
        { binding: 0, resource: this.color.createView() },
        { binding: 1, resource: renderer.sampler },
        { binding: 2, resource: { buffer: this.sizeBuffer } },
      ],
    });
  }

  /** Only points need to know what is in front; splats are drawn in order. */
  get depth(): GPUTexture {
    this.depthTexture ??= this.renderer.device.createTexture({
      size: [this.width, this.height],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return this.depthTexture;
  }

  destroy(): void {
    this.color.destroy();
    this.depthTexture?.destroy();
    this.sizeBuffer.destroy();
  }
}

/** Draws points, splats, cameras and lines with WebGPU. It decides nothing about when. */
export class Renderer {
  readonly sampler: GPUSampler;
  readonly resolveLayout: GPUBindGroupLayout;
  private readonly viewLayout: GPUBindGroupLayout;
  private readonly splatLayout: GPUBindGroupLayout;
  private readonly pointLayout: GPUBindGroupLayout;
  private readonly backdrop: GPURenderPipeline;
  private readonly backdropWithDepth: GPURenderPipeline;
  private readonly splatPipeline: GPURenderPipeline;
  private readonly pointPipeline: GPURenderPipeline;
  private readonly resolvePipeline: GPURenderPipeline;
  private readonly cameraPipeline: GPURenderPipeline;
  private readonly linePipeline: GPURenderPipeline;
  private readonly photoPipeline: GPURenderPipeline;

  /** The view of the picture, and of the lines drawn over it at the canvas's own size. */
  private readonly views: Array<{ buffer: GPUBuffer; group: GPUBindGroup }>;
  private points: { buffer: GPUBuffer; group: GPUBindGroup; count: number } | null = null;
  private cameras: { buffer: GPUBuffer; count: number } | null = null;
  private lines: { buffer: GPUBuffer; count: number } | null = null;
  private readonly frame: GPUBuffer;
  private photo: { texture: GPUTexture; group: GPUBindGroup } | null = null;

  private constructor(
    readonly device: GPUDevice,
    readonly format: GPUTextureFormat
  ) {
    const layout = (...types: GPUBufferBindingType[]) =>
      device.createBindGroupLayout({
        entries: types.map((type, binding) => ({
          binding,
          visibility: type === "uniform" ? GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT : GPUShaderStage.VERTEX,
          buffer: { type },
        })),
      });
    this.viewLayout = layout("uniform");
    this.splatLayout = layout("read-only-storage", "read-only-storage");
    this.pointLayout = layout("read-only-storage");
    this.resolveLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });

    const pipeline = (
      label: string,
      code: string,
      groups: GPUBindGroupLayout[],
      target: GPUColorTargetState,
      more: Partial<GPURenderPipelineDescriptor> & { buffers?: GPUVertexBufferLayout[] } = {}
    ) => {
      const module = device.createShaderModule({ label, code });
      const { buffers, ...rest } = more;
      return device.createRenderPipeline({
        label,
        layout: device.createPipelineLayout({ bindGroupLayouts: groups }),
        vertex: { module, buffers },
        fragment: { module, targets: [target] },
        primitive: { topology: "triangle-strip" },
        ...rest,
      });
    };
    const triangles: GPUPrimitiveState = { topology: "triangle-list" };
    const depth = (depthWriteEnabled: boolean): GPUDepthStencilState => ({
      format: DEPTH_FORMAT,
      depthWriteEnabled,
      // Near is large: the far distance keeps its precision.
      depthCompare: depthWriteEnabled ? "greater" : "always",
    });
    const attributes = (...sizes: number[]): GPUVertexBufferLayout => {
      let offset = 0;
      return {
        stepMode: "instance",
        attributes: sizes.map((size, shaderLocation) => {
          const format = (size === 1 ? "float32" : `float32x${size}`) as GPUVertexFormat;
          const attribute = { shaderLocation, offset, format };
          offset += size * 4;
          return attribute;
        }),
        arrayStride: sizes.reduce((a, b) => a + b) * 4,
      };
    };
    const over = { format, blend: OVER };
    this.backdrop = pipeline("backdrop", BACKDROP, [this.viewLayout], { format: BLEND_FORMAT }, { primitive: triangles });
    this.backdropWithDepth = pipeline("backdrop", BACKDROP, [this.viewLayout], { format: BLEND_FORMAT }, { primitive: triangles, depthStencil: depth(false) });
    this.splatPipeline = pipeline("splats", SPLATS, [this.viewLayout, this.splatLayout], { format: BLEND_FORMAT, blend: OVER });
    this.pointPipeline = pipeline("points", POINTS, [this.viewLayout, this.pointLayout], { format: BLEND_FORMAT }, { depthStencil: depth(true) });
    this.resolvePipeline = pipeline("resolve", RESOLVE, [this.resolveLayout], { format }, { primitive: triangles });
    this.cameraPipeline = pipeline("cameras", CAMERAS, [this.viewLayout], over, { primitive: triangles, buffers: [attributes(3, 4, 2, 1)] });
    this.linePipeline = pipeline("lines", LINES, [this.viewLayout], over, { buffers: [attributes(4, 3, 4)] });
    this.photoPipeline = pipeline("photo", PHOTO, [this.resolveLayout], over, { primitive: triangles });
    this.frame = device.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.views = [0, 1].map(() => {
      const buffer = device.createBuffer({ size: VIEW_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      return { buffer, group: device.createBindGroup({ layout: this.viewLayout, entries: [{ binding: 0, resource: { buffer } }] }) };
    });
  }

  static async create(): Promise<Renderer> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("This browser cannot draw in 3D: WebGPU is missing or turned off.");
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
    const device = await adapter.requestDevice({ label: "viewer", requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
    return new Renderer(device, navigator.gpu.getPreferredCanvasFormat());
  }

  /** How many splats fit into one buffer of this graphics card. */
  get maxSplats(): number {
    const { maxBufferSize, maxStorageBufferBindingSize } = this.device.limits;
    return Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / BYTES_PER_SPLAT);
  }

  private storage(size: number): GPUBuffer {
    return this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }

  // ---- What is drawn -------------------------------------------------------------------

  /** Room for `count` splats, to be written by the caller. */
  createCloud(count: number, splats = this.storage(count * BYTES_PER_SPLAT)): GpuCloud {
    const order = this.storage(count * 4);
    const entries = [splats, order].map((buffer, binding) => ({ binding, resource: { buffer } }));
    return { count, splats, order, group: this.device.createBindGroup({ layout: this.splatLayout, entries }) };
  }

  setPoints(points: Float32Array, colors: Uint8Array): void {
    const count = Math.min(points.length, colors.length) / 3;
    if (count === 0) {
      this.points?.buffer.destroy();
      this.points = null;
      return;
    }
    const size = count * 16;
    if (!this.points || this.points.buffer.size < size) {
      this.points?.buffer.destroy();
      // Points arrive in growing batches: leave room for the next ones.
      const buffer = this.storage(Math.min(Math.ceil(size * 1.5), this.device.limits.maxStorageBufferBindingSize) & ~15);
      const entries = [{ binding: 0, resource: { buffer } }];
      this.points = { buffer, count, group: this.device.createBindGroup({ layout: this.pointLayout, entries }) };
    }
    const words = new Uint32Array(count * 4);
    const floats = new Float32Array(words.buffer);
    for (let i = 0, from = 0, to = 0; i < count; i++, from += 3, to += 4) {
      floats[to] = points[from];
      floats[to + 1] = points[from + 1];
      floats[to + 2] = points[from + 2];
      words[to + 3] = colors[from] | (colors[from + 1] << 8) | (colors[from + 2] << 16) | 0xff000000;
    }
    this.device.queue.writeBuffer(this.points.buffer, 0, words);
    this.points.count = count;
  }

  /** `FLOATS_PER_CAMERA` each: centre, rotation, slopes of the picture's edges, time of arrival. */
  setCameras(data: Float32Array<ArrayBuffer>): void {
    this.cameras = this.vertices(this.cameras, data, FLOATS_PER_CAMERA);
  }

  /** `FLOATS_PER_LINE` each: both ends, width, dash, gap, colour; in CSS pixels. */
  setLines(data: Float32Array<ArrayBuffer>): void {
    this.lines = this.vertices(this.lines, data, FLOATS_PER_LINE);
  }

  /** The photo to compare with, or null for none. */
  setPhoto(image: ImageBitmap | null): void {
    this.photo?.texture.destroy();
    const { device } = this;
    const size = image ? [image.width, image.height] : [1, 1];
    const texture = device.createTexture({
      size,
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (image) device.queue.copyExternalImageToTexture({ source: image }, { texture }, size);
    const group = device.createBindGroup({
      layout: this.resolveLayout,
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: { buffer: this.frame } },
      ],
    });
    this.photo = { texture, group };
  }

  private vertices(old: { buffer: GPUBuffer; count: number } | null, data: Float32Array<ArrayBuffer>, floats: number) {
    let buffer = old?.buffer;
    if (data.byteLength > (buffer?.size ?? 0)) {
      buffer?.destroy();
      buffer = this.device.createBuffer({ size: data.byteLength * 2, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (!buffer) return null;
    this.device.queue.writeBuffer(buffer, 0, data);
    return { buffer, count: data.length / floats };
  }

  // ---- Drawing -------------------------------------------------------------------------

  private writeView(index: number, s: Scene, width: number, height: number, cssHeight: number): void {
    const { pose } = s;
    const ratio = height / cssHeight;
    const row = (v: Vec3) => [...v, -dot(v, pose.eye)];
    this.device.queue.writeBuffer(
      this.views[index].buffer,
      0,
      new Float32Array([
        ...row(pose.right),
        ...row(pose.down),
        ...row(pose.forward),
        ...s.backdrop[0],
        1,
        ...s.backdrop[1],
        1,
        width,
        height,
        pose.focal * height,
        ratio,
        s.splatScale,
        s.pointSize * ratio,
        s.focus,
        s.cameraDepth,
        s.cameraAlpha,
        s.now,
        s.selected,
        Number(s.trained),
      ])
    );
  }

  /** The backdrop with the splats, or with the points when there are none, into `target`. */
  drawScene(encoder: GPUCommandEncoder, target: Target, scene: Scene, cloud: GpuCloud | null, cssHeight: number): void {
    this.writeView(0, scene, target.width, target.height, cssHeight);
    const points = cloud ? null : this.points;
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.color.createView(), loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: points
        ? { view: target.depth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "discard" }
        : undefined,
    });
    pass.setBindGroup(0, this.views[0].group);
    pass.setPipeline(points ? this.backdropWithDepth : this.backdrop);
    pass.draw(3);
    if (cloud) {
      pass.setPipeline(this.splatPipeline);
      pass.setBindGroup(1, cloud.group);
      pass.draw(4, cloud.count);
    } else if (points) {
      pass.setPipeline(this.pointPipeline);
      pass.setBindGroup(1, points.group);
      pass.draw(4, points.count);
    }
    pass.end();
  }

  /** The finished picture onto `view`, with the cameras, the lines and the photo over it. */
  drawOver(
    encoder: GPUCommandEncoder,
    view: GPUTextureView,
    target: Target,
    scene: Scene,
    size: { width: number; height: number; cssHeight: number },
    show: { cameras: boolean; lines: boolean; frame: Frame | null }
  ): void {
    this.writeView(1, scene, size.width, size.height, size.cssHeight);
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(this.resolvePipeline);
    pass.setBindGroup(0, target.resolve);
    pass.draw(3);
    pass.setBindGroup(0, this.views[1].group);
    if (show.cameras && this.cameras?.count) {
      pass.setPipeline(this.cameraPipeline);
      pass.setVertexBuffer(0, this.cameras.buffer);
      pass.draw(6 * LINES_PER_CAMERA, this.cameras.count);
    }
    if (show.lines && this.lines?.count) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.lines.buffer);
      pass.draw(4, this.lines.count);
    }
    if (show.frame) {
      const { picture, slope, split, k, shade } = show.frame;
      if (!this.photo) this.setPhoto(null);
      const numbers = [picture.left, picture.top, picture.width, picture.height, slope[0], slope[1], split, k, shade];
      this.device.queue.writeBuffer(this.frame, 0, new Float32Array(numbers));
      pass.setPipeline(this.photoPipeline);
      pass.setBindGroup(0, this.photo!.group);
      pass.draw(3);
    }
    pass.end();
  }
}

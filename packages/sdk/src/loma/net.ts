// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py).
/// <reference types="@webgpu/types" />
import * as wgsl from "./shaders";
import type { Stored } from "./models";
import { DESCRIPTOR_NORMALIZATION, DETECTOR_NORMALIZATION, type Normalization } from "./preprocess";
import { DESCRIPTOR_SIDE, type DescriptorTaps } from "./taps";
import { attention, ATTENTION_ROWS, GELU, layerNorm, linear, NORM_ROWS, TOKEN_WIDTH, VIT_HEADS, VIT_LAYERS } from "./vit";

/** The weights of a network on the GPU. */
export type Weights = Stored<GPUBuffer>;

export function uploadWeights(device: GPUDevice, { index, parts }: Stored<Uint8Array<ArrayBuffer>>): Weights {
  const buffers = parts.map((data) => {
    const buffer = device.createBuffer({ size: data.length, usage: USAGE.STORAGE | USAGE.COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  });
  return { index, parts: buffers };
}

/** A feature map: `c` groups of four channels. */
export interface Map2 {
  buffer: GPUBuffer;
  offset?: number;
  w: number;
  h: number;
  c: number;
}

/** What a run brings along that decides how much there is to do. */
export interface Extent {
  rows: number;
  first: number;
  second: number;
}
type Size = [x: number, y: number, z?: number];
/** Workgroups along each axis: always the same, or depending on the run. */
type Groups = Size | [(extent: Extent) => Size];
interface Pass {
  kind: string;
  code: string;
  bindings: GPUBindingResource[];
  groups: Groups;
}

export const USAGE = { STORAGE: 0x80, UNIFORM: 0x40, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1, QUERY_RESOLVE: 0x200 };
/** Memory for one half of the numbers between the steps of a Winograd convolution. */
const STRIP_BYTES = 48e6;
const { ceil, floor, max, min } = Math;

/** A fixed sequence of compute passes; buffers are shared by maps that are not needed at the same time. */
export class Program {
  readonly passes: Pass[] = [];
  private readonly made: GPUBuffer[] = [];
  private readonly idle: GPUBuffer[] = [];
  private strips: Record<"in" | "out", GPUBuffer> | null = null;
  private readonly prepared: Pass[] = [];
  readonly tile: wgsl.Tile;
  private groups: { kind: string; pipeline: GPUComputePipeline; group: GPUBindGroup; groups: Pass["groups"] }[] = [];

  constructor(
    readonly device: GPUDevice,
    private readonly weights: Weights
  ) {
    this.tile = wgsl.tileFor(device.adapterInfo?.vendor);
  }

  buffer(size: number, usage = 0): GPUBuffer {
    const buffer = this.device.createBuffer({ size: ceil(size / 16) * 16, usage: USAGE.STORAGE | usage });
    this.made.push(buffer);
    return buffer;
  }

  map(w: number, h: number, c: number): Map2 {
    const size = wgsl.padded(w * h) * c * 8;
    const fits = this.idle.filter((b) => b.size >= size).sort((a, b) => a.size - b.size)[0];
    if (fits) this.idle.splice(this.idle.indexOf(fits), 1);
    return { buffer: fits ?? this.buffer(size, USAGE.COPY_DST | USAGE.COPY_SRC), w, h, c };
  }

  free(...maps: (Map2 | undefined)[]) {
    for (const map of maps) if (map && !this.idle.includes(map.buffer)) this.idle.push(map.buffer);
  }

  /** The weights `name`: `groups` vectors of four 16-bit numbers, if given. */
  weight(name: string, groups?: number): GPUBufferBinding {
    const at = this.weights.index[name];
    if (!at) throw new Error(`The LoMa weights have no ${name}.`);
    if (groups !== undefined && at[2] !== groups * 8) throw new Error(`${name} has ${at[2] / 8} vectors, not ${groups}.`);
    return { buffer: this.weights.parts[at[0]], offset: at[1], size: at[2] };
  }

  has(name: string): boolean {
    return name in this.weights.index;
  }

  add(kind: string, code: string, bindings: (GPUBindingResource | Map2)[], ...groups: Groups) {
    this.passes.push({ kind, code, bindings: bindings.map(binding), groups });
  }

  /** 1x1 convolution of one or more maps, summed up. */
  dense(name: string | string[], from: Map2 | Map2[], outputs: number, options: { relu?: boolean; plus?: Map2; scale?: number } = {}): Map2 {
    const names = [name].flat();
    const maps = [from].flat();
    const { w, h } = maps[0];
    const to = this.map(w, h, outputs);
    const bias = `${names[names.length - 1]}.b`;
    const shape = { count: w * h, inputs: maps.map((m) => m.c), outputs, bias: this.has(bias), relu: options.relu, add: !!options.plus, scale: options.scale };
    this.add(
      "1x1",
      wgsl.dense(shape, this.tile),
      [...maps.flatMap((m, i) => [this.weight(`${names[i]}.w`, m.c * outputs * 4), m]), to, ...(shape.bias ? [this.weight(bias, outputs)] : []), ...(options.plus ? [options.plus] : [])],
      ...wgsl.productGroups(outputs, wgsl.padded(w * h), this.tile)
    );
    return to;
  }

  depthwise(name: string, from: Map2): Map2 {
    const { w, h, c } = from;
    const to = this.map(w, h, c);
    this.add("5x5", wgsl.depthwise(w, h, c), [this.weight(`${name}.w`, c * 25), from, to, this.weight(`${name}.b`, c)], c / 8, w / 16, h / 4);
    return to;
  }

  /** 3x3 convolution with a ReLU. */
  convolution(name: string, from: Map2, outputs: number): Map2 {
    const { w, h, c } = from;
    const to = this.map(w, h, outputs);
    const [across, down] = [ceil(w / 4), ceil(h / 4)];
    this.strips ??= { in: this.buffer(STRIP_BYTES), out: this.buffer(STRIP_BYTES) };
    const high = min(down, floor(STRIP_BYTES / (36 * 8 * max(c, outputs) * across + 36 * 8 * 16 * max(c, outputs))));
    const tiles = wgsl.padded(high * across);
    const matrices = this.buffer(36 * c * outputs * 32);
    this.prepared.push({ kind: "weights", code: wgsl.winogradWeights(c, outputs), bindings: [this.weight(`${name}.w`, c * outputs * 36), { buffer: matrices }], groups: [ceil((c * outputs) / 64), 1, 1] });
    for (let first = 0; first < down; first += high) {
      const strip = this.device.createBuffer({ size: 16, usage: USAGE.UNIFORM | USAGE.COPY_DST });
      this.made.push(strip);
      this.device.queue.writeBuffer(strip, 0, new Uint32Array([first, 0, 0, 0]));
      const rows = min(high, down - first);
      const [input, output] = [{ buffer: this.strips.in, size: 36 * 8 * tiles * c }, { buffer: this.strips.out, size: 36 * 8 * tiles * outputs }];
      // One invocation makes one tile of one group of channels.
      this.add("3x3 in", wgsl.winogradIn(w, h, c, tiles), [from, input, { buffer: strip }], c / 8, across / 8, rows);
      this.add("3x3 mul", wgsl.dense({ count: tiles, inputs: [c], outputs, batch: 36 }, this.tile), [{ buffer: matrices }, input, output], ...wgsl.productGroups(outputs, wgsl.padded(rows * across), this.tile), 36);
      this.add("3x3 out", wgsl.winogradOut(w, h, outputs, tiles), [output, to, { buffer: strip }, this.weight(`${name}.b`, outputs)], outputs / 8, across / 8, rows);
    }
    return to;
  }

  maxPool(from: Map2): Map2 {
    const { w, h, c } = from;
    const to = this.map(w >> 1, h >> 1, c);
    this.add("pool", wgsl.maxPool(w, h, c), [from, to], c / 8, to.w / 4, to.h / 2);
    return to;
  }

  resize(from: Map2, w: number, h: number): Map2 {
    const to = this.map(w, h, from.c);
    this.add("resize", wgsl.resize(from.w, from.h, from.c, w, h), [from, to], from.c / 8, w / 4, h / 2);
    return to;
  }

  /** The VGG layers: the maps before each pool. `layers` holds names and output channels of each stage. */
  encoder(image: GPUBuffer, w: number, h: number, stages: [string, number][][], normalization: Normalization): Map2[] {
    const maps: Map2[] = [];
    for (const stage of stages) {
      let x: Map2 | undefined = maps.length ? this.maxPool(maps[maps.length - 1]) : undefined;
      for (const [name, channels] of stage) {
        let y: Map2;
        if (x) y = this.convolution(name, x, channels / 4);
        else {
          y = this.map(w, h, channels / 4);
          this.add("image", wgsl.imageConvolution(w, h, y.c, normalization.mean, normalization.std), [this.weight(`${name}.w`), { buffer: image }, y, this.weight(`${name}.b`)], y.c / 8, w / 16, h / 4);
        }
        this.free(x);
        x = y;
      }
      maps.push(x!);
    }
    return maps;
  }

  /** One decoder stage: two 1x1 convolutions, then blocks of a depthwise one and a 1x1 one with a residual. */
  stage(name: string, inputs: Map2[], channels: number, blocks: number): Map2 {
    const c = channels / 4;
    const joined = this.dense(inputs.map((_, i) => `${name}.in${i}`), inputs, c, { relu: true });
    this.free(...inputs);
    const first = this.dense(`${name}.mid`, joined, c);
    this.free(joined);
    let x = first;
    for (let k = 0; k < blocks; k++) {
      const spread = this.depthwise(`${name}.dw${k}`, x);
      if (x !== first) this.free(x);
      const last = k === blocks - 1;
      x = this.dense(`${name}.pw${k}`, spread, c, last ? { plus: first, scale: 1 / 1.4 } : {});
      this.free(spread);
    }
    this.free(first);
    return x;
  }

  /** Compiles all shaders and converts the weights of the 3x3 convolutions. */
  async build(): Promise<void> {
    const pipelines = new Map<string, Promise<GPUComputePipeline>>();
    const pipeline = ({ kind, code }: Pass) => {
      let made = pipelines.get(code);
      if (!made) {
        made = this.device.createComputePipelineAsync({ label: kind, layout: "auto", compute: { module: this.device.createShaderModule({ label: kind, code }), entryPoint: "main" } });
        pipelines.set(code, made);
      }
      return made;
    };
    const ready = (passes: Pass[]) =>
      Promise.all(
        passes.map(async (pass) => {
          const made = await pipeline(pass);
          const entries = pass.bindings.map((resource, at) => ({ binding: at, resource }));
          return { kind: pass.kind, pipeline: made, group: this.device.createBindGroup({ label: pass.kind, layout: made.getBindGroupLayout(0), entries }), groups: pass.groups };
        })
      );
    const [prepared, groups] = await Promise.all([ready(this.prepared), ready(this.passes)]);
    this.groups = groups;
    const encoder = this.device.createCommandEncoder();
    this.encode(encoder, prepared);
    this.device.queue.submit([encoder.finish()]);
  }

  private encode(encoder: GPUCommandEncoder, groups: Program["groups"], extent?: Extent) {
    const pass = encoder.beginComputePass();
    for (const { pipeline, group, groups: size } of groups) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...workgroups(size, extent));
    }
    pass.end();
  }

  /** Runs everything and reads `result`. */
  async run(result: GPUBuffer, bytes: number, extent?: Extent): Promise<ArrayBuffer> {
    const encoder = this.device.createCommandEncoder();
    this.encode(encoder, this.groups, extent);
    const copy = this.device.createBuffer({ size: bytes, usage: USAGE.MAP_READ | USAGE.COPY_DST });
    encoder.copyBufferToBuffer(result, 0, copy, 0, bytes);
    this.device.queue.submit([encoder.finish()]);
    await copy.mapAsync(USAGE.MAP_READ);
    const data = copy.getMappedRange().slice(0);
    copy.destroy();
    return data;
  }

  /** Milliseconds of every kind of pass, each pass on its own. Needs `timestamp-query`. */
  async clock(extent?: Extent): Promise<Record<string, number>> {
    const count = this.groups.length * 2;
    const querySet = this.device.createQuerySet({ type: "timestamp", count });
    const resolved = this.device.createBuffer({ size: count * 8, usage: USAGE.QUERY_RESOLVE | USAGE.COPY_SRC });
    const copy = this.device.createBuffer({ size: count * 8, usage: USAGE.MAP_READ | USAGE.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    this.groups.forEach(({ pipeline, group, groups }, i) => {
      const pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...workgroups(groups, extent));
      pass.end();
    });
    encoder.resolveQuerySet(querySet, 0, count, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, copy, 0, count * 8);
    this.device.queue.submit([encoder.finish()]);
    await copy.mapAsync(USAGE.MAP_READ);
    const times = new BigUint64Array(copy.getMappedRange());
    const ms: Record<string, number> = {};
    this.groups.forEach(({ kind }, i) => (ms[kind] = (ms[kind] ?? 0) + Number(times[2 * i + 1] - times[2 * i]) / 1e6));
    for (const b of [resolved, copy, querySet]) b.destroy();
    return ms;
  }

  get bytes(): number {
    return this.made.reduce((sum, b) => sum + b.size, 0);
  }

  destroy() {
    for (const buffer of this.made) buffer.destroy();
  }
}

function workgroups(groups: Groups, extent?: Extent): [number, number, number] {
  const [x, y, z = 1] = typeof groups[0] === "function" ? groups[0](extent!) : (groups as Size);
  return [ceil(x), ceil(y), ceil(z)];
}

const binding = (resource: GPUBindingResource | Map2): GPUBindingResource =>
  "w" in resource && "c" in resource ? { buffer: resource.buffer, offset: resource.offset ?? 0 } : (resource as GPUBindingResource);

/** DaD: a VGG of six layers and a decoder; gives one logit per pixel. */
export class DetectorNet {
  readonly program: Program;
  private readonly image: GPUBuffer;
  private readonly logits: GPUBuffer;

  private constructor(
    device: GPUDevice,
    weights: Weights,
    private readonly w: number,
    private readonly h: number
  ) {
    const p = (this.program = new Program(device, weights));
    this.image = p.buffer(w * h * 4, USAGE.COPY_DST);
    this.logits = p.buffer(w * h * 4, USAGE.COPY_SRC);
    const layer = (k: number, channels: number): [string, number] => [`det.enc${k}`, channels];
    const [full, half, quarter, eighth] = p.encoder(this.image, w, h, [[layer(0, 64)], [layer(4, 128)], [layer(8, 256), layer(11, 256)], [layer(15, 512), layer(18, 512)]], DETECTOR_NORMALIZATION);
    let y = p.stage("det.8", [eighth], 512, 3);
    let logit = p.dense("det.8.logit", y, 1);
    for (const [stride, below, channels, name] of [[4, quarter, 256, "det.8"], [2, half, 64, "det.4"], [1, full, 32, "det.2"]] as const) {
      const small = p.dense(`${name}.context`, y, { 4: 64, 2: 32, 1: 8 }[stride]);
      p.free(y);
      const context = p.resize(small, below.w, below.h);
      p.free(small);
      y = p.stage(`det.${stride}`, [below, context], channels, 3);
      if (stride === 1) break;
      const before = p.resize(logit, below.w, below.h);
      p.free(logit);
      logit = p.dense(`det.${stride}.logit`, y, 1, { plus: before });
      p.free(before);
    }
    p.add("logits", wgsl.logits(w, h, y.c, logit.w, logit.h), [p.weight("det.1.logit.w"), y, { buffer: this.logits }, p.weight("det.1.logit.b"), logit], w / 8, h / 8);
  }

  static async create(device: GPUDevice, weights: Weights, width: number, height: number): Promise<DetectorNet> {
    const net = new DetectorNet(device, weights, width, height);
    await net.program.build();
    return net;
  }

  destroy() {
    this.program.destroy();
  }

  /** `image`: RGBA bytes of the size the network was made for. */
  async run(image: Uint8Array<ArrayBuffer>): Promise<Float32Array> {
    this.program.device.queue.writeBuffer(this.image, 0, image);
    return new Float32Array(await this.program.run(this.logits, this.w * this.h * 4));
  }
}

/** DeDoDe-G: a VGG-19 beside DINOv2 ViT-L/14 with 4-bit weights, and a decoder; gives 256 numbers per keypoint. */
export class DescriptorNet {
  readonly program: Program;
  private readonly image: GPUBuffer;
  private readonly taps: GPUBuffer;
  private readonly descriptors: GPUBuffer;

  private constructor(
    device: GPUDevice,
    weights: Weights,
    grid: number,
    private readonly most: number
  ) {
    const p = (this.program = new Program(device, weights));
    const side = DESCRIPTOR_SIDE;
    const D = 64;
    this.image = p.buffer(side * side * 4, USAGE.COPY_DST);
    this.taps = p.buffer(most * 23 * 8, USAGE.COPY_DST);
    this.descriptors = p.buffer(most * D * 16, USAGE.COPY_SRC);

    let y = p.stage("desc.14", [this.transformer(p, grid)], 768, 5);
    const layers = (names: number[], channels: number) => names.map((k): [string, number] => [`desc.enc${k}`, channels]);
    const below = p.encoder(this.image, side, side, [layers([0, 3], 64), layers([7, 10], 128), layers([14, 17, 20, 23], 256), layers([27, 30, 33, 36], 512)], DESCRIPTOR_NORMALIZATION);
    let total = p.dense("desc.14.found", y, D);
    let middle: Map2 | undefined;
    for (const [stride, before, channels, context] of [[8, 14, 512, 512], [4, 8, 256, 256], [2, 4, 64, 128], [1, 2, 32, 32]]) {
      const map = below.pop()!;
      const small = p.dense(`desc.${before}.context`, y, context / 4);
      if (stride === 1) middle = y;
      else p.free(y);
      const large = p.resize(small, map.w, map.h);
      p.free(small);
      y = p.stage(`desc.${stride}`, [map, large], channels, 5);
      if (stride < 4) continue;
      const enlarged = p.resize(total, map.w, map.h);
      p.free(total);
      total = p.dense(`desc.${stride}.found`, y, D, { plus: enlarged });
      p.free(enlarged);
    }
    const maps = [total, middle!, y].map((m, i) => ({ cells: m.w * m.h, c: m.c, taps: [9, 9, 4][i] }));
    p.add("sample", wgsl.sample(most, D, maps), [total, middle!, y, p.weight("desc.2.found.w"), p.weight("desc.1.found.w"), p.weight("desc.shift"), { buffer: this.taps }, { buffer: this.descriptors }], most / 32, 1);
  }

  /** `grid`: patches along each side of the photo; `most`: keypoints at once. */
  static async create(device: GPUDevice, weights: Weights, grid: number, most: number): Promise<DescriptorNet> {
    const net = new DescriptorNet(device, weights, grid, most);
    await net.program.build();
    return net;
  }

  destroy() {
    this.program.destroy();
  }

  /** DINOv2 on the photo: one token of 1024 numbers for each patch. */
  private transformer(p: Program, grid: number): Map2 {
    const count = grid * grid + 1;
    const row = TOKEN_WIDTH * 2;
    const rows = wgsl.ROWS;
    const half = TOKEN_WIDTH / 4;
    const cut = p.map(grid, grid, 147);
    p.add("patches", wgsl.patches(DESCRIPTOR_SIDE, grid), [{ buffer: this.image }, cut], 147 / 64, grid * grid);
    const position = p.weight("vit.position");
    // The class token is the first row; the patches follow it.
    const tokens = p.map(count + rows, 1, half);
    p.add("patches", wgsl.dense({ count: grid * grid, inputs: [147], outputs: half, bias: true, add: true }, p.tile), [p.weight("vit.patch.w"), cut, { buffer: tokens.buffer, offset: row }, p.weight("vit.patch.b"), position], ...wgsl.productGroups(half, wgsl.padded(grid * grid), p.tile));
    p.add("patches", wgsl.copy(half), [p.weight("vit.class"), { buffer: tokens.buffer }], half / 64, 1);
    p.free(cut);
    const x = { buffer: tokens.buffer };
    const held = [1, 3, 1, 4].map((times) => p.map(count + rows, times, half));
    const [h, qkv, a, up] = held.map(({ buffer }) => ({ buffer }));
    const matrix = (name: string) => [p.weight(`${name}.w`), p.weight(`${name}.s`), p.weight(`${name}.b`)];
    // Weights of 4 bits have to be unpacked, so as many rows as possible make use of that.
    const tile = p.tile.wide ? p.tile : { ...p.tile, rows: 16, columns: 1 };
    const product = (width: number) => wgsl.productGroups(width, count, tile);
    const gamma = "@group(0) @binding(5) var<storage, read> gamma: array<vec4<f16>>;";
    const residual = `y[row * ${half}u + col] += v * gamma[col];`;
    const norm = layerNorm(count, half, 1e-6);
    const part = TOKEN_WIDTH / VIT_HEADS / 4;
    for (let k = 0; k < VIT_LAYERS; k++) {
      const name = `vit.${k}`;
      p.add("norm", norm, [x, p.weight(`${name}.norm1.s`), p.weight(`${name}.norm1.b`), h], count / NORM_ROWS, 1);
      p.add("qkv", linear(count, TOKEN_WIDTH, tile, `y[((col / ${part}u) * N + row) * ${part}u + col % ${part}u] = v;`), [h, ...matrix(`${name}.qkv`), qkv], ...product(3 * half));
      p.add("attention", attention({ tokens: count, heads: VIT_HEADS }, p.tile), [qkv, a], count / ATTENTION_ROWS, VIT_HEADS);
      p.add("proj", linear(count, TOKEN_WIDTH, tile, residual, gamma), [a, ...matrix(`${name}.proj`), x, p.weight(`${name}.ls1`)], ...product(half));
      p.add("norm", norm, [x, p.weight(`${name}.norm2.s`), p.weight(`${name}.norm2.b`), h], count / NORM_ROWS, 1);
      p.add("fc1", linear(count, TOKEN_WIDTH, tile, `y[row * ${4 * half}u + col] = gelu(v);`, "", GELU), [h, ...matrix(`${name}.fc1`), up], ...product(4 * half));
      p.add("fc2", linear(count, 4 * TOKEN_WIDTH, tile, residual, gamma), [up, ...matrix(`${name}.fc2`), x, p.weight(`${name}.ls2`)], ...product(half));
    }
    p.add("norm", norm, [x, p.weight("vit.norm.s"), p.weight("vit.norm.b"), h], count / NORM_ROWS, 1);
    const side = DESCRIPTOR_SIDE / 14;
    const patches = p.resize({ ...held[0], offset: row, w: grid, h: grid }, side, side);
    p.free(tokens, ...held);
    return patches;
  }

  /** `image`: RGBA bytes, 784 x 784. */
  async run(image: Uint8Array<ArrayBuffer>, taps: DescriptorTaps): Promise<Float32Array> {
    const count = taps.inside.length;
    if (count > this.most) throw new Error(`The descriptor takes at most ${this.most} keypoints.`);
    const { queue } = this.program.device;
    queue.writeBuffer(this.image, 0, image);
    const cells = new Uint32Array(this.most * 23 * 2);
    const weights = new Float32Array(cells.buffer);
    for (let k = 0, at = 0; k < count; k++) {
      for (const [{ index, weight }, n] of [[taps.coarse, 9], [taps.middle, 9], [taps.fine, 4]] as const) {
        for (let t = k * n; t < (k + 1) * n; t++, at += 2) {
          cells[at] = index[t];
          weights[at + 1] = weight[t];
        }
      }
      weights[2 * (this.most * 22 + k) + 1] = taps.inside[k];
    }
    queue.writeBuffer(this.taps, 0, cells);
    return new Float32Array(await this.program.run(this.descriptors, count * 256 * 4));
  }
}

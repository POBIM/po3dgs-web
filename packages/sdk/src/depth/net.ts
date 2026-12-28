// SPDX-License-Identifier: Apache-2.0
// The network is Depth Anything 3 (ByteDance, Apache-2.0), https://github.com/ByteDance-Seed/Depth-Anything-3.
/// <reference types="@webgpu/types" />
import { type Map2, Program, Room, USAGE, type Weights } from "../loma/net";
import { halfBits } from "../loma/preprocess";
import * as wgsl from "../loma/shaders";
import { type Attending, Transformer } from "../loma/transformer";
import { ATTENTION_ROWS } from "../loma/vit";
import * as own from "./shaders";

const { ceil, floor, max } = Math;

export const PATCH = 14;
const WIDTH = 768;
const HEADS = 12;
const LAYERS = 12;
/** From this layer on every second one looks at all photos, and all know the places of the patches. */
const ALTERNATE = 4;
/** Channels of the four maps that the depth is made from, and of what they are made into. */
const LEVELS = [96, 192, 384, 768];
const FEATURES = 128;
/** Bytes of a token. */
const TOKEN = 2 * WIDTH;
/** Keys from which on 16 bits are too few for their sums. */
const MANY = 1500;
/** Products of queries and keys, for each of a head's numbers, that a graphics card gets at a time; Windows ends what takes longer than two seconds. */
const AT_ONCE = 2 ** 29;
/** Pieces of work that wait for the graphics card, so that it always has some and the page can still stop it. */
const AHEAD = 2;

export interface DepthMap {
  /** Along the optical axis, in a unit that all photos of a group share. */
  depth: Float32Array;
  /** How sure the network is, from 1 up. */
  confidence: Float32Array;
}

/** 16-bit numbers for a buffer. */
const halves = (values: ArrayLike<number>) => Uint16Array.from(values, (v) => halfBits(v));

/** Cosines and sines for the places 0 to `most`, sixteen of each. */
function turns(most: number): Uint16Array<ArrayBuffer> {
  const out: number[] = [];
  for (let at = 0; at <= most; at++) {
    const angles = Array.from({ length: 16 }, (_, i) => at / 100 ** (i / 16));
    out.push(...angles.map(Math.cos), ...angles.map(Math.sin));
  }
  return halves(out);
}

/** The waves of every column, then of every row, for a map of `channels` over a photo that is `aspect` times as wide as high. */
function waves(w: number, h: number, channels: number, aspect: number): Uint16Array<ArrayBuffer> {
  const quarter = channels / 4;
  const diagonal = Math.hypot(aspect, 1);
  const out: number[] = [];
  for (const [n, span] of [[w, aspect / diagonal], [h, 1 / diagonal]]) {
    for (let i = 0; i < n; i++) {
      const at = (span * (2 * i + 1 - n)) / n;
      const phases = Array.from({ length: quarter }, (_, k) => at / 100 ** (k / quarter));
      out.push(...phases.map((p) => 0.1 * Math.sin(p)), ...phases.map((p) => 0.1 * Math.cos(p)));
    }
  }
  return halves(out);
}

/** The depth of a photo from the four maps the transformer leaves. */
class Head {
  readonly program: Program;
  readonly inputs: GPUBuffer[];
  readonly result: GPUBuffer;

  constructor(device: GPUDevice, weights: Weights, room: Room, w: number, h: number) {
    const p = (this.program = new Program(device, weights, room));
    const [width, height] = [w * PATCH, h * PATCH];
    this.inputs = LEVELS.map((c) => p.buffer(wgsl.padded(w * h) * c * 2, USAGE.COPY_DST));
    this.result = p.buffer(width * height * 8, USAGE.COPY_SRC);
    const upload = (data: Uint16Array<ArrayBuffer>) => {
      const buffer = p.buffer(data.byteLength, USAGE.COPY_DST);
      device.queue.writeBuffer(buffer, 0, data);
      return { buffer };
    };
    const place = (map: Map2) => p.add("place", own.place(map.w, map.h, map.c), [upload(waves(map.w, map.h, 4 * map.c, w / h)), map], map.c / 16, map.w / 8, map.h);
    const f = FEATURES / 4;

    const maps = this.inputs.map((buffer, k): Map2 => ({ buffer, w, h, c: LEVELS[k] / 4 }));
    maps.forEach(place);
    const enlarged = (k: number, side: number) => {
      const { c } = maps[k];
      const rows = p.dense(`depth.enlarge${k}`, maps[k], side * side * c);
      const to = p.map(w * side, h * side, c);
      p.add("spread", own.spread(w, h, c, side), [rows, to], c / 16, to.w / 8, to.h);
      p.free(rows);
      return to;
    };
    const reduced = () => {
      const { c } = maps[3];
      const near = p.map(ceil(w / 2), ceil(h / 2), 9 * c);
      p.add("gather", own.gather(w, h, c), [maps[3], near], c / 128, near.w * near.h);
      const to = p.dense("depth.reduce", near, c);
      p.free(near);
      return to;
    };
    /** Two convolutions whose result is added to where they began, and to `plus`. */
    const unit = (name: string, x: Map2, plus: Map2[] = []) => {
      const middle = p.convolution(`${name}.1`, x, f, { before: true });
      const to = p.convolution(`${name}.2`, middle, f, { relu: false, plus: [x, ...plus] });
      p.free(middle);
      return to;
    };
    // From the coarsest map to the finest, each made as large as the next.
    let y: Map2 | undefined;
    for (const k of [3, 2, 1, 0]) {
      const from = k === 3 ? reduced() : k === 2 ? maps[2] : enlarged(k, k ? 2 : 4);
      let level = p.convolution(`depth.level${k}`, from, f, { relu: false });
      if (k !== 2) p.free(from);
      if (y) {
        const joined = unit(`depth.fuse${k}.1`, level, [y]);
        p.free(level, y);
        level = joined;
      }
      const fused = unit(`depth.fuse${k}.2`, level);
      p.free(level);
      // The network enlarges first; the result is the same.
      const mixed = p.dense(`depth.fuse${k}.out`, fused, f);
      p.free(fused);
      const side = 8 >> k;
      y = p.resize(mixed, w * side, h * side, undefined, true);
      p.free(mixed);
    }
    const narrow = p.convolution("depth.narrow", y!, f / 2, { relu: false });
    p.free(y);
    const full = p.resize(narrow, width, height, undefined, true);
    p.free(narrow);
    place(full);
    const last = p.convolution("depth.last", full, 8);
    p.free(full);
    p.add("values", own.values(width, height, last.c), [p.weight("depth.values.w"), p.weight("depth.values.b"), last, { buffer: this.result }], width / 8, height / 8);
    p.free(last);
  }
}

/** Depth Anything 3 (Base) for groups of `photos` photos of `w` x `h` patches, without the parts that look for the cameras. */
export class DepthNet {
  private readonly program: Program;
  private readonly head: Head;
  /** RGBA bytes of the photos, `picture` bytes each. */
  private readonly images: GPUBuffer;
  private readonly picture: number;
  /** The four maps of all photos. */
  private readonly levels: GPUBuffer[] = [];
  /** Where the work can be cut into pieces. */
  private readonly cuts = [0];

  private constructor(
    private readonly device: GPUDevice,
    weights: Weights,
    readonly photos: number,
    private readonly w: number,
    private readonly h: number,
    room: Room
  ) {
    const p = (this.program = new Program(device, weights, room));
    const cells = w * h;
    const row = rowsOf(w, h);
    const rows: own.Rows = { photos, row, count: cells + 1, w, h };
    const groups = WIDTH / 4;
    const each = Array.from({ length: photos }, (_, i) => i);
    const cut = () => void (this.cuts.at(-1)! < p.passes.length && this.cuts.push(p.passes.length));

    this.picture = ceil((cells * PATCH * PATCH * 4) / 256) * 256;
    this.images = p.buffer(photos * this.picture, USAGE.COPY_DST);
    const vit = new Transformer(p, photos * row, WIDTH, HEADS);
    const { buffer } = vit.tokens;
    const patches = p.map(w, h, 147);
    const position = p.map(w, h, groups);
    p.add("patches", own.position(groups, w, h), [p.weight("vit.position"), position], groups / 64, cells);
    const first = { code: wgsl.patches(w * PATCH, h * PATCH, w, h), size: [147 / 64, cells] as const };
    const second = wgsl.dense({ count: cells, inputs: [147], outputs: groups, bias: true, add: true }, p.tile);
    for (const i of each) {
      p.add("patches", first.code, [{ buffer: this.images, offset: i * this.picture, size: this.picture }, patches], ...first.size);
      p.add("patches", second, [p.woven("vit.patch.w", 2 * 147, wgsl.wovenColumns(groups, p.tile)), patches, { buffer, offset: (i * row + 1) * TOKEN }, p.weight("vit.patch.b"), position], ...wgsl.productGroups(groups, wgsl.padded(cells), p.tile));
    }
    p.free(patches, position);
    /** Puts one token before the patches of every photo. */
    const lead = (name: (photo: number) => string) => each.forEach((i) => p.add("patches", wgsl.copy(groups), [p.weight(name(i)), { buffer, offset: i * row * TOKEN }], groups / 64, 1));
    lead(() => "vit.class");
    // The rows below a photo's tokens are left out of every sum, but times nothing is only nothing for a number.
    p.add("patches", own.blank(rows, groups), [{ buffer }], (photos * row) / 64, 1);

    const table = p.buffer((max(w, h) + 1) * own.TURN_GROUPS * 8, USAGE.COPY_DST);
    device.queue.writeBuffer(table, 0, turns(max(w, h)));
    const before = p.map(photos * row, 1, groups);
    const alone = this.attending(row, `let begin = first / ${row}u * ${row}u; let stop = begin + ${cells + 1}u; let end = N;`);
    const together = this.attending(photos * row, undefined, `t / ${row}u * ${row}u + ${cells + 1}u`);
    for (let k = 0; k < LAYERS; k++) {
      const all = k > ALTERNATE && k % 2 === 1;
      if (k === ALTERNATE) lead((i) => (i ? "vit.other" : "vit.first"));
      if (all) p.add("copy", own.keep(photos * row, groups), [{ buffer }, before], (photos * row) / 64, 1);
      cut();
      vit.layer(`vit.${k}`, all ? together : alone, k < ALTERNATE ? undefined : () => {
        p.add("turn", own.turnHeads(rows, vit.room, HEADS, all, p.tile), [p.weight(`vit.${k}.heads`), { buffer: table }, vit.heads], (photos * row) / 64, 2 * HEADS);
      }, cut);
      if (!all) continue;
      // The middle of the layer is not needed any more, and has room for tokens of twice the length.
      p.add("join", own.join(photos * row, groups), [before, { buffer }, p.weight("depth.norms"), vit.wide], (photos * row) / 64, 1);
      const [n, c] = [this.levels.length, LEVELS[this.levels.length] / 4];
      const level = p.buffer(photos * wgsl.padded(cells) * c * 8, USAGE.COPY_SRC);
      this.levels.push(level);
      const project = wgsl.dense({ count: cells, inputs: [2 * groups], outputs: c, bias: true }, p.tile);
      for (const i of each) {
        p.add("project", project, [
          p.woven(`depth.project${n}.w`, 4 * groups, wgsl.wovenColumns(c, p.tile)),
          { buffer: vit.wide.buffer, offset: (i * row + 1) * 2 * TOKEN },
          { buffer: level, offset: i * wgsl.padded(cells) * c * 8, size: wgsl.padded(cells) * c * 8 },
          p.weight(`depth.project${n}.b`, c),
        ], ...wgsl.productGroups(c, wgsl.padded(cells), p.tile));
      }
      cut();
    }
    p.free(before);
    vit.free();
    this.head = new Head(device, weights, room, w, h);
  }

  /** `room`: memory that no other network uses at the same time. */
  static async create(device: GPUDevice, weights: Weights, photos: number, w: number, h: number, room = new Room()): Promise<DepthNet> {
    const net = new DepthNet(device, weights, photos, w, h, room);
    await Promise.all([net.program.build(), net.head.program.build()]);
    return net;
  }

  /** The attention of all tokens, each to `keys` others, in passes that a graphics card makes in a moment. */
  private attending(keys: number, span?: string, last?: string): Attending[] {
    const { program: p, photos } = this;
    const rows = photos * rowsOf(this.w, this.h);
    const heads = max(1, floor(AT_ONCE / (rows * keys)));
    const some = heads > 1 ? rows : ceil(AT_ONCE / keys / ATTENTION_ROWS) * ATTENTION_ROWS;
    const passes: Attending[] = [];
    for (let head = 0; head < HEADS; head += heads) {
      for (let token = 0; token < rows; token += some) {
        passes.push({
          options: { span, last, many: keys > MANY, from: ["part.x", "part.y"], extra: "@group(0) @binding(2) var<uniform> part: vec4u;" },
          bindings: [p.strip(token, head)],
          tokens: Math.min(some, rows - token),
          heads: Math.min(heads, HEADS - head),
        });
      }
    }
    return passes;
  }

  /** `photo(i)`: RGBA bytes of photo `i` of the group. `take` gets the depth of one after the other. */
  async run(photo: (i: number) => Uint8Array<ArrayBuffer>, take: (i: number, map: DepthMap) => void, signal?: AbortSignal): Promise<void> {
    const { program, head, cuts } = this;
    const { queue } = this.device;
    for (let i = 0; i < this.photos; i++) queue.writeBuffer(this.images, i * this.picture, photo(i));
    const waiting: Promise<undefined>[] = [];
    for (let k = 0; k < cuts.length; k++) {
      program.part(cuts[k], cuts[k + 1] ?? program.passes.length);
      waiting.push(queue.onSubmittedWorkDone());
      if (waiting.length > AHEAD) await waiting.shift();
      signal?.throwIfAborted();
    }
    const size = this.w * this.h * PATCH * PATCH;
    const heads: Promise<ArrayBuffer>[] = [];
    for (let i = 0; i < this.photos; i++) {
      // The next ones are on their way before this one is back.
      for (let next = i + heads.length; heads.length < AHEAD && next < this.photos; next++) {
        const depth = head.program.run(head.result, size * 8, undefined, 0, (encoder) =>
          this.levels.forEach((level, n) => encoder.copyBufferToBuffer(level, next * head.inputs[n].size, head.inputs[n], 0, head.inputs[n].size))
        );
        depth.catch(() => undefined);
        heads.push(depth);
      }
      const both = new Float32Array(await heads.shift()!);
      signal?.throwIfAborted();
      const map = { depth: new Float32Array(size), confidence: new Float32Array(size) };
      for (let k = 0; k < size; k++) {
        map.depth[k] = both[2 * k];
        map.confidence[k] = both[2 * k + 1];
      }
      take(i, map);
    }
  }

  destroy() {
    this.program.destroy();
    this.head.program.destroy();
  }
}

/** Rows for the tokens of a photo: no workgroup of the attention makes tokens of two of them. */
const rowsOf = (w: number, h: number) => ceil((w * h + 1) / ATTENTION_ROWS) * ATTENTION_ROWS;

/** The largest buffer that a group of `photos` photos needs. */
export const largestBuffer = (photos: number, w: number, h: number) => (photos * rowsOf(w, h) + wgsl.ROWS) * 4 * TOKEN;

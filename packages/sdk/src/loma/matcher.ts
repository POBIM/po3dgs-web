// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py).
/// <reference types="@webgpu/types" />
import { type Extent, type Map2, Program, USAGE, type Weights } from "./net";
import { CONVERT, dense, EIGHT, FOUR, productGroups, type Tile, tokenAt, wovenColumns } from "./shaders";
import { DESCRIPTOR_LENGTH } from "./types";
import { attention, ATTENTION_ROWS, GELU, HEAD_GROUPS, layerNorm, NORM_ROWS } from "./vit";

const LAYERS = 9;
const HEADS = 4;
/** Groups of four channels of a token. */
const GROUPS = HEADS * HEAD_GROUPS;
/** 128 bits at a time. */
const WIDTH = GROUPS / 2;
/** Vectors of a token's cosines and sines. */
const PHASES = 16;
/** Bytes of a vector of four 16-bit numbers. */
const VECTOR = 8;
/** Photos whose first layer stays on the GPU, 1.3 MB each. Most pairs are neighbours in time. */
const KEPT = 48;
/** Rows for `count` tokens: no workgroup of the attention makes tokens of both photos. */
const padded = (count: number) => Math.ceil(count / ATTENTION_ROWS) * ATTENTION_ROWS;

/*
 * The tokens of both photos lie in the same buffers, one row each: first those of the first photo,
 * filled up to whole blocks of rows, then those of the second. So one pass does both photos.
 */
const pairAt = (binding: number) => `struct Pair { counts: vec2u, second: u32, rows: u32 }
@group(0) @binding(${binding}) var<uniform> pair: Pair;`;
/** The keys of token `first`: the tokens of its own photo, or those of the other one. */
const span = (own: boolean) => `let late = first >= pair.second; let other = late ${own ? "==" : "!="} true;
  let begin = select(0u, pair.second, other); let stop = begin + select(pair.counts.x, pair.counts.y, other); let end = pair.rows;`;

const toHalf = (room: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<vec4f, ${room * GROUPS}>;
@group(0) @binding(1) var<storage, read_write> y: array<${FOUR}, ${room * GROUPS}>;
@compute @workgroup_size(${GROUPS}) fn main(@builtin(workgroup_id) row: vec3u, @builtin(local_invocation_index) k: u32) {
  let at = row.x * ${GROUPS}u + k; if (row.x < ${room}u) { y[at] = bits(vec4<f16>(a[at])); }
}`;

/** Cosines, then sines, of the 32 phases of every keypoint. */
const phases = (room: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> points: array<vec2f, ${room}>;
@group(0) @binding(1) var<storage, read> frequencies: array<vec4f, 16>;
@group(0) @binding(2) var<storage, read_write> y: array<${FOUR}, ${room * 16}>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.y >= ${room}u) { return; }
  let phase = frequencies[id.x] * points[id.y].x + frequencies[8u + id.x] * points[id.y].y;
  y[id.y * 16u + id.x] = bits(vec4<f16>(cos(phase))); y[id.y * 16u + 8u + id.x] = bits(vec4<f16>(sin(phase)));
}`;

/** Turns the queries and keys of every head by the phases of their keypoints. */
const rotary = (room: number, tile: Tile) => `${CONVERT}
@group(0) @binding(0) var<storage, read> turn: array<${EIGHT}, ${room * 8}>;
@group(0) @binding(1) var<storage, read_write> qk: array<${EIGHT}>;
@compute @workgroup_size(4, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.y >= ${room}u) { return; }
  let start = id.z * ${room * 8}u; let one = start + ${tokenAt("id.y", "id.x", tile)}; let two = start + ${tokenAt("id.y", "id.x + 4u", tile)};
  let a = qk[one]; let b = qk[two]; let c = turn[id.y * 8u + id.x]; let s = turn[id.y * 8u + 4u + id.x];
  let a0 = half(a.xy); let a1 = half(a.zw); let b0 = half(b.xy); let b1 = half(b.zw); let c0 = half(c.xy); let c1 = half(c.zw); let s0 = half(s.xy); let s1 = half(s.zw);
  qk[one] = both(a0 * c0 - b0 * s0, a1 * c1 - b1 * s1); qk[two] = both(b0 * c0 + a0 * s0, b1 * c1 + a1 * s1);
}`;

/** Dot products of all tokens of the first photo with all of the second, in 32 bits: a row for each of the first. */
const similarity = (most: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<${EIGHT}, ${2 * most * WIDTH}>;
@group(0) @binding(1) var<storage, read_write> s: array<vec4f, ${(most * most) / 4}>;
${pairAt(2)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.y * 4u; let j = id.x * 4u;
  if (i >= pair.counts.x || j >= pair.counts.y) { return; }
  let one = i * ${WIDTH}u; let two = (pair.second + j) * ${WIDTH}u;
  var s0 = vec4f(); var s1 = vec4f(); var s2 = vec4f(); var s3 = vec4f();
  for (var g = 0u; g < ${WIDTH}u; g++) {
    ${[0, 1, 2, 3].map((k) => `let p${k} = a[one + ${k * WIDTH}u + g]; let q${k} = a[two + ${k * WIDTH}u + g];`).join(" ")}
    ${["xy", "zw"].map((side) => `{ let m = mat4x4f(${[0, 1, 2, 3].map((k) => `vec4f(half(q${k}.${side}))`).join(", ")}); ${[0, 1, 2, 3].map((k) => `s${k} += vec4f(half(p${k}.${side})) * m;`).join(" ")} }`).join("\n    ")}
  }
  let at = i * ${most / 4}u + id.x;
  s[at] = s0; s[at + ${most / 4}u] = s1; s[at + ${most / 2}u] = s2; s[at + ${(3 * most) / 4}u] = s3;
}`;

/*
 * A match's score is its share of the row times its share of the column, exp(2 s - row - column)
 * with the logarithms of both sums. What is past the end of the second photo counts as nothing.
 */
const scores = (most: number, output: string, body: string) => `
@group(0) @binding(0) var<storage, read> s: array<vec4f, ${(most * most) / 4}>;
${pairAt(1)}
${output}
const NONE = -1e9;
fn row(i: u32, k: u32) -> vec4f { return select(vec4f(NONE), s[i * ${most / 4}u + k], vec4u(4u * k) + vec4u(0, 1, 2, 3) < vec4u(pair.counts.y)); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  ${body}
}`;
const rowSums = (most: number) =>
  scores(most, `@group(0) @binding(2) var<storage, read_write> y: array<f32, ${most}>;`, `if (id.x >= pair.counts.x) { return; }
  var top = NONE; var sum = 0.0;
  for (var k = 0u; 4u * k < pair.counts.y; k++) {
    let v = row(id.x, k); let n = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    sum = sum * exp(top - n) + dot(exp(v - n), vec4f(1)); top = n;
  }
  y[id.x] = top + log(sum);`);
const columnSums = (most: number) =>
  scores(most, `@group(0) @binding(2) var<storage, read_write> y: array<vec4f, ${most / 4}>;`, `if (4u * id.x >= pair.counts.y) { return; }
  var top = vec4f(NONE); var sum = vec4f();
  for (var i = 0u; i < pair.counts.x; i++) {
    let v = s[i * ${most / 4}u + id.x]; let n = max(top, v);
    sum = sum * exp(top - n) + exp(v - n); top = n;
  }
  y[id.x] = top + log(sum);`);
/** The best partner of every token of the first photo and its score. */
const rowBest = (most: number) =>
  scores(most, `@group(0) @binding(2) var<storage, read> rows: array<f32, ${most}>;
@group(0) @binding(3) var<storage, read> columns: array<vec4f, ${most / 4}>;
@group(0) @binding(4) var<storage, read_write> y: array<u32, ${3 * most}>;`, `if (id.x >= pair.counts.x) { return; }
  var best = 2 * NONE; var at = 0u;
  for (var k = 0u; 4u * k < pair.counts.y; k++) {
    let v = 2 * row(id.x, k) - columns[k];
    for (var c = 0u; c < 4u; c++) { if (4u * k + c < pair.counts.y && v[c] > best) { best = v[c]; at = 4u * k + c; } }
  }
  y[id.x] = at; y[${most}u + id.x] = bitcast<u32>(exp(best - rows[id.x]));`);
/** The best partner of every token of the second photo. */
const columnBest = (most: number) =>
  scores(most, `@group(0) @binding(2) var<storage, read> rows: array<f32, ${most}>;
@group(0) @binding(3) var<storage, read_write> y: array<u32, ${3 * most}>;`, `if (4u * id.x >= pair.counts.y) { return; }
  var best = vec4f(2 * NONE); var at = vec4u();
  for (var i = 0u; i < pair.counts.x; i++) {
    let v = 2 * s[i * ${most / 4}u + id.x] - rows[i]; at = select(at, vec4u(i), v > best); best = max(best, v);
  }
  for (var c = 0u; c < 4u; c++) { y[${2 * most}u + 4u * id.x + c] = at[c]; }`);

export interface MatcherInput {
  /** The same object for all pairs of a photo, and never for another photo. */
  photo: object;
  count: number;
  /** The keypoints, from -1 to 1, and the descriptors of as many; only asked for when the photo is not at hand. */
  read(): { keypoints: Float32Array<ArrayBuffer>; descriptors: Float32Array };
}

export interface MatcherOutput {
  /** The best partner of every keypoint of the first photo, and how sure it is. */
  best0: Int32Array;
  score0: Float32Array;
  best1: Int32Array;
}

/** LoMa-B's matcher: nine layers of attention within each photo and across both, with rotary positions. */
export class MatcherNet {
  readonly program: Program;
  /** Rows for one photo. */
  private readonly most: number;
  private readonly pair: GPUBuffer;
  private readonly points: GPUBuffer;
  private readonly descriptors: GPUBuffer;
  private readonly result: GPUBuffer;
  /** The tokens after the first layer within their photo, and the phases of its keypoints. */
  private readonly tokens: GPUBuffer;
  private readonly turn: GPUBuffer;
  /** Passes up to there: they see one photo only, so what they make of it serves all its pairs. */
  private readonly alone: number;
  /** Tokens, then phases, of the photos used last, in order of their use. */
  private readonly kept = new Map<object, GPUBuffer>();

  private constructor(device: GPUDevice, weights: Weights, cap: number) {
    const p = (this.program = new Program(device, weights));
    const most = (this.most = padded(cap));
    const room = 2 * most;
    this.pair = p.buffer(16, USAGE.UNIFORM | USAGE.COPY_DST);
    this.points = p.buffer(room * 8, USAGE.COPY_DST);
    this.descriptors = p.buffer(room * GROUPS * 16, USAGE.COPY_DST);
    this.result = p.buffer(3 * most * 4, USAGE.COPY_SRC);
    const pair = { buffer: this.pair, size: 16 };

    const layer = (name: string, from: Map2[], to: Map2, options: { relu?: boolean; plus?: Map2; scale?: number; sets?: number } = {}) => {
      const inputs = from.map((map, i) => [p.woven(from.length > 1 ? `${name}${i}.w` : `${name}.w`, 2 * map.c, wovenColumns(to.c, p.tile), map.c * to.c * 4), map]).flat();
      const bias = p.weight(from.length > 1 ? `${name}${from.length - 1}.b` : `${name}.b`, to.c);
      const { plus, scale, sets } = options;
      const code = dense({ count: room, inputs: from.map((map) => map.c), outputs: to.c, bias: true, add: !!plus, scale, sets }, p.tile);
      p.add("linear", code, [...inputs, to, bias, ...(plus ? [plus] : [])], ({ rows }) => productGroups(to.c, rows, p.tile));
    };
    const copied = (c: number): Map2 => ({ buffer: p.buffer(room * c * VECTOR, USAGE.COPY_SRC | USAGE.COPY_DST), w: room, h: 1, c });
    let [x, next] = [p.map(room, 1, GROUPS), copied(GROUPS)];
    const turn = copied(PHASES);
    [this.tokens, this.turn] = [next.buffer, turn.buffer];
    const [heads, message, wide] = [3 * GROUPS, GROUPS, 2 * GROUPS].map((c) => p.map(room, 1, c));
    let alone = 0;
    p.add("input", toHalf(room), [{ buffer: this.descriptors }, x], ({ rows }) => [rows, 1]);
    p.add("input", phases(room), [{ buffer: this.points }, p.weight("frequencies"), turn], ({ rows }) => [1, rows / 8]);
    for (let k = 0; k < LAYERS; k++) {
      for (const kind of ["self", "cross"]) {
        const own = kind === "self";
        const name = `${k}.${kind}`;
        const sets = own ? 3 : 2; // across the photos, queries and keys are the same
        layer(`${name}.heads`, [x], { ...heads, c: sets * GROUPS }, { sets: (sets - 1) * HEADS });
        if (own) p.add("rotary", rotary(room, p.tile), [turn, heads], ({ rows }) => [1, rows / 16, 2 * HEADS]);
        const code = attention({ tokens: room, heads: HEADS, keys: sets - 2, values: sets - 1, extra: pairAt(2), span: span(own) }, p.tile);
        p.add("attention", code, [heads, message, pair], ({ rows }) => [rows / ATTENTION_ROWS, HEADS]);
        layer(`${name}.in`, [x, message], wide);
        p.add("norm", layerNorm(room, 2 * GROUPS, 1e-5, "gelu", GELU), [wide, p.weight(`${name}.norm.s`), p.weight(`${name}.norm.b`)], ({ rows }) => [rows / NORM_ROWS, 1]);
        layer(`${name}.out`, [wide], next, { plus: x });
        [x, next] = [next, x];
        alone ||= p.passes.length;
      }
    }
    this.alone = alone;
    layer("final", [x], next, { scale: 0.25 });
    const [all, rows, columns] = [most * most * 4, most * 4, most * 4].map((bytes) => ({ buffer: p.buffer(bytes) }));
    const result = { buffer: this.result };
    const [first, second]: ((extent: Extent) => [number, number])[] = [(e) => [e.first / 64, 1], (e) => [e.second / 4 / 64, 1]];
    p.add("scores", similarity(most), [next, all, pair], (e) => [e.second / 4 / 8, e.first / 4 / 8]);
    p.add("scores", rowSums(most), [all, pair, rows], first);
    p.add("scores", columnSums(most), [all, pair, columns], second);
    p.add("scores", rowBest(most), [all, pair, rows, columns, result], first);
    p.add("scores", columnBest(most), [all, pair, rows, result], second);
  }

  /** `cap`: most keypoints of a photo. */
  static async create(device: GPUDevice, weights: Weights, cap: number): Promise<MatcherNet> {
    const net = new MatcherNet(device, weights, cap);
    await net.program.build();
    return net;
  }

  destroy() {
    this.program.destroy();
    for (const buffer of this.kept.values()) buffer.destroy();
    this.kept.clear();
  }

  /** The first layer of a photo, made now if it is not at hand. */
  private layerOf({ photo, count, read }: MatcherInput): GPUBuffer {
    const { device } = this.program;
    let made = this.kept.get(photo);
    if (made) this.kept.delete(photo);
    else {
      const rows = padded(count);
      const [tokens, phases] = [GROUPS, PHASES].map((c) => rows * c * VECTOR);
      const buffer = (made = device.createBuffer({ size: tokens + phases, usage: USAGE.COPY_SRC | USAGE.COPY_DST }));
      const { keypoints, descriptors } = read();
      device.queue.writeBuffer(this.pair, 0, new Uint32Array([count, 0, rows, rows]));
      device.queue.writeBuffer(this.points, 0, keypoints, 0, count * 2);
      device.queue.writeBuffer(this.descriptors, 0, descriptors as Float32Array<ArrayBuffer>, 0, count * DESCRIPTOR_LENGTH);
      this.program.begin(this.alone, { first: count, second: 0, rows }, (encoder) => {
        encoder.copyBufferToBuffer(this.tokens, 0, buffer, 0, tokens);
        encoder.copyBufferToBuffer(this.turn, 0, buffer, tokens, phases);
      });
    }
    this.kept.set(photo, made);
    if (this.kept.size > KEPT) {
      const [oldest, unused] = this.kept.entries().next().value!;
      this.kept.delete(oldest);
      unused.destroy();
    }
    return made;
  }

  async run(a: MatcherInput, b: MatcherInput): Promise<MatcherOutput> {
    const { most } = this;
    if (Math.max(a.count, b.count) > most) throw new Error(`The matcher takes at most ${most} keypoints of a photo.`);
    const second = padded(a.count);
    const extent = { first: a.count, second: b.count, rows: second + padded(b.count) };
    const photos = [{ from: this.layerOf(a), row: 0, rows: second }, { from: this.layerOf(b), row: second, rows: padded(b.count) }];
    this.program.device.queue.writeBuffer(this.pair, 0, new Uint32Array([a.count, b.count, second, extent.rows]));
    const out = await this.program.run(this.result, 3 * most * 4, extent, this.alone, (encoder) => {
      for (const { from, row, rows } of photos) {
        const [tokens, phases] = [GROUPS, PHASES].map((c) => c * VECTOR);
        encoder.copyBufferToBuffer(from, 0, this.tokens, row * tokens, rows * tokens);
        encoder.copyBufferToBuffer(from, rows * tokens, this.turn, row * phases, rows * phases);
      }
    });
    return { best0: new Int32Array(out, 0, a.count), score0: new Float32Array(out, most * 4, a.count), best1: new Int32Array(out, most * 8, b.count) };
  }
}

// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py).
/// <reference types="@webgpu/types" />
import { type Extent, type Map2, Program, USAGE, type Weights } from "./net";
import { dense, ROWS } from "./shaders";
import { DESCRIPTOR_LENGTH } from "./types";
import { attention, ATTENTION_ROWS, GELU, HEAD_GROUPS } from "./vit";

const LAYERS = 9;
const HEADS = 4;
/** Groups of four channels of a token. */
const GROUPS = HEADS * HEAD_GROUPS;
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

const toHalf = (room: number) => `enable f16;
@group(0) @binding(0) var<storage, read> a: array<vec4f, ${room * GROUPS}>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f16>, ${room * GROUPS}>;
@compute @workgroup_size(${GROUPS}) fn main(@builtin(workgroup_id) row: vec3u, @builtin(local_invocation_index) k: u32) {
  let at = row.x * ${GROUPS}u + k; if (row.x < ${room}u) { y[at] = vec4<f16>(a[at]); }
}`;

/** Cosines, then sines, of the 32 phases of every keypoint. */
const phases = (room: number) => `enable f16;
@group(0) @binding(0) var<storage, read> points: array<vec2f, ${room}>;
@group(0) @binding(1) var<storage, read> frequencies: array<vec4f, 16>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f16>, ${room * 16}>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.y >= ${room}u) { return; }
  let phase = frequencies[id.x] * points[id.y].x + frequencies[8u + id.x] * points[id.y].y;
  y[id.y * 16u + id.x] = vec4<f16>(cos(phase)); y[id.y * 16u + 8u + id.x] = vec4<f16>(sin(phase));
}`;

/** Turns the queries and keys of every head by the phases of their keypoints. */
const rotary = (room: number) => `enable f16;
@group(0) @binding(0) var<storage, read> turn: array<vec4<f16>, ${room * 16}>;
@group(0) @binding(1) var<storage, read_write> qk: array<vec4<f16>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.y >= ${room}u) { return; }
  let at = (id.z * ${room}u + id.y) * 16u + id.x; let a = qk[at]; let b = qk[at + 8u];
  let c = turn[id.y * 16u + id.x]; let s = turn[id.y * 16u + 8u + id.x];
  qk[at] = a * c - b * s; qk[at + 8u] = b * c + a * s;
}`;

/** Layer norm and GELU of `c` groups, in place. */
const normalize = (room: number, c: number) => `enable f16;
@group(0) @binding(0) var<storage, read_write> y: array<vec4<f16>, ${room * c}>;
@group(0) @binding(1) var<storage, read> scale: array<vec4<f16>, ${c}>;
@group(0) @binding(2) var<storage, read> shift: array<vec4<f16>, ${c}>;
${GELU}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${room}u) { return; }
  let at = id.x * ${c}u; var sum = vec4f(); var squares = vec4f();
  for (var i = 0u; i < ${c}u; i++) { let v = vec4f(y[at + i]); sum += v; squares += v * v; }
  let mean = dot(sum, vec4f(1)) / ${4 * c}.0; let f = inverseSqrt(dot(squares, vec4f(1)) / ${4 * c}.0 - mean * mean + 1e-5);
  for (var i = 0u; i < ${c}u; i++) { y[at + i] = gelu(vec4<f16>((vec4f(y[at + i]) - mean) * f) * scale[i] + shift[i]); }
}`;

/** Dot products of all tokens of the first photo with all of the second, in 32 bits: a row for each of the first. */
const similarity = (most: number) => `enable f16;
@group(0) @binding(0) var<storage, read> a: array<vec4<f16>, ${2 * most * GROUPS}>;
@group(0) @binding(1) var<storage, read_write> s: array<vec4f, ${(most * most) / 4}>;
${pairAt(2)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.y * 4u; let j = id.x * 4u;
  if (i >= pair.counts.x || j >= pair.counts.y) { return; }
  let one = i * ${GROUPS}u; let two = (pair.second + j) * ${GROUPS}u;
  var s0 = vec4f(); var s1 = vec4f(); var s2 = vec4f(); var s3 = vec4f();
  for (var g = 0u; g < ${GROUPS}u; g++) {
    let m = mat4x4f(vec4f(a[two + g]), vec4f(a[two + ${GROUPS}u + g]), vec4f(a[two + ${2 * GROUPS}u + g]), vec4f(a[two + ${3 * GROUPS}u + g]));
    s0 += vec4f(a[one + g]) * m; s1 += vec4f(a[one + ${GROUPS}u + g]) * m; s2 += vec4f(a[one + ${2 * GROUPS}u + g]) * m; s3 += vec4f(a[one + ${3 * GROUPS}u + g]) * m;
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

/** The keypoints of a photo, from -1 to 1, and the descriptors of as many. */
export interface MatcherInput {
  count: number;
  keypoints: Float32Array<ArrayBuffer>;
  descriptors: Float32Array;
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

  private constructor(device: GPUDevice, weights: Weights, cap: number) {
    const p = (this.program = new Program(device, weights));
    const most = (this.most = padded(cap));
    const room = 2 * most;
    this.pair = p.buffer(16, USAGE.UNIFORM | USAGE.COPY_DST);
    this.points = p.buffer(room * 8, USAGE.COPY_DST);
    this.descriptors = p.buffer(room * GROUPS * 16, USAGE.COPY_DST);
    this.result = p.buffer(3 * most * 4, USAGE.COPY_SRC);
    const pair = { buffer: this.pair, size: 16 };

    const layer = (name: string, from: Map2[], to: Map2, options: { relu?: boolean; plus?: Map2; scale?: number; set?: number } = {}) => {
      const inputs = from.map((map, i) => [p.weight(from.length > 1 ? `${name}${i}.w` : `${name}.w`, map.c * to.c * 4), map]).flat();
      const bias = p.weight(from.length > 1 ? `${name}${from.length - 1}.b` : `${name}.b`, to.c);
      const { plus, scale, set } = options;
      const code = dense({ count: room, inputs: from.map((map) => map.c), outputs: to.c, bias: true, add: !!plus, scale, set });
      p.add("linear", code, [...inputs, to, bias, ...(plus ? [plus] : [])], ({ rows }) => [to.c / 8, rows / ROWS / 8]);
    };
    let [x, next] = [p.map(room, 1, GROUPS), p.map(room, 1, GROUPS)];
    const [turn, heads, message, wide] = [16, 3 * GROUPS, GROUPS, 2 * GROUPS].map((c) => p.map(room, 1, c));
    p.add("input", toHalf(room), [{ buffer: this.descriptors }, x], ({ rows }) => [rows, 1]);
    p.add("input", phases(room), [{ buffer: this.points }, p.weight("frequencies"), turn], ({ rows }) => [1, rows / 8]);
    for (let k = 0; k < LAYERS; k++) {
      for (const kind of ["self", "cross"]) {
        const own = kind === "self";
        const name = `${k}.${kind}`;
        const sets = own ? 3 : 2; // across the photos, queries and keys are the same
        layer(`${name}.heads`, [x], { ...heads, c: sets * GROUPS }, { set: HEAD_GROUPS });
        if (own) p.add("rotary", rotary(room), [turn, heads], ({ rows }) => [1, rows / 8, 2 * HEADS]);
        const code = attention({ tokens: room, heads: HEADS, keys: sets - 2, values: sets - 1, extra: pairAt(2), span: span(own) });
        p.add("attention", code, [heads, message, pair], ({ rows }) => [rows / ATTENTION_ROWS, HEADS]);
        layer(`${name}.in`, [x, message], wide);
        p.add("norm", normalize(room, 2 * GROUPS), [wide, p.weight(`${name}.norm.s`), p.weight(`${name}.norm.b`)], ({ rows }) => [rows / 64, 1]);
        layer(`${name}.out`, [wide], next, { plus: x });
        [x, next] = [next, x];
      }
    }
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
  }

  async run(a: MatcherInput, b: MatcherInput): Promise<MatcherOutput> {
    const { most } = this;
    if (Math.max(a.count, b.count) > most) throw new Error(`The matcher takes at most ${most} keypoints of a photo.`);
    const { queue } = this.program.device;
    const second = padded(a.count);
    const extent = { first: a.count, second: b.count, rows: second + padded(b.count) };
    queue.writeBuffer(this.pair, 0, new Uint32Array([a.count, b.count, second, extent.rows]));
    for (const [{ count, keypoints, descriptors }, row] of [[a, 0], [b, second]] as const) {
      queue.writeBuffer(this.points, row * 8, keypoints, 0, count * 2);
      queue.writeBuffer(this.descriptors, row * DESCRIPTOR_LENGTH * 4, descriptors as Float32Array<ArrayBuffer>, 0, count * DESCRIPTOR_LENGTH);
    }
    const out = await this.program.run(this.result, 3 * most * 4, extent);
    return { best0: new Int32Array(out, 0, a.count), score0: new Float32Array(out, most * 4, a.count), best1: new Int32Array(out, most * 8, b.count) };
  }
}

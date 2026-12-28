// SPDX-License-Identifier: Apache-2.0
/** WGSL for the layers of DINOv2 with 4-bit weights and 16-bit arithmetic. */
import { BESIDE, CONVERT, EIGHT, FOUR, numbers, SET, type Tile } from "./shaders";

export const TOKEN_WIDTH = 1024;
export const VIT_HEADS = 16;
export const VIT_LAYERS = 24;
/** Groups of four channels of a head: 64 channels in both transformers. */
export const HEAD_GROUPS = SET;
const range = (n: number) => [...Array(n).keys()];

/** Where a product of `linear` goes, and what becomes of it first. */
export interface Store {
  /** The place of a group of four columns `col` of `row`; two groups that follow each other lie side by side. */
  at: string;
  /** What is stored for the product `v` of group `col`, given what was there before (`old`). */
  value: string;
  /** Declarations. */
  extra?: string;
}

/**
 * y = a W + bias for `N` tokens of `K` numbers. W has 4 bits a number, and a scale and an offset for
 * every 32 numbers of a column. `a` has room for whole tiles of rows.
 */
export const linear = (N: number, K: number, tile: Tile, { at, value, extra = "" }: Store) => {
  const [rows, columns] = [range(tile.rows), range(tile.columns)];
  const K4 = K / 4;
  const four = (word: string) => `fma(V(unpack4xU8(${word} & 0x0f0f0f0fu)), q[0], q[1]), fma(V(unpack4xU8((${word} >> 4u) & 0x0f0f0f0fu)), q[0], q[1])`;
  const old = value.includes("old");
  return `${CONVERT}
${numbers(tile)}
@group(0) @binding(0) var<storage, read> a: array<vec4u>;
@group(0) @binding(1) var<storage, read> w: array<vec4u>;
@group(0) @binding(2) var<storage, read> scales: array<vec4u>;
@group(0) @binding(3) var<storage, read> bias: array<${FOUR}>;
@group(0) @binding(4) var<storage, read_write> y: array<${tile.columns === 2 ? EIGHT : FOUR}>;
${extra}
const N = ${N}u;
fn made(col: u32, v: vec4<f16>, old: vec4<f16>) -> vec4<f16> { return ${value}; }
${
  tile.columns === 2
    ? `fn store(row: u32, col: u32, v: vec4<f16>, w: vec4<f16>) { if (row < N) { let at = (${at}) / 2u; let old = ${old ? "y[at]" : "vec4u()"}; y[at] = both(made(col, v, half(old.xy)), made(col + 1u, w, half(old.zw))); } }`
    : `fn store(row: u32, col: u32, v: vec4<f16>) { if (row < N) { let at = ${at}; y[at] = bits(made(col, v, ${old ? "half(y[at])" : "vec4<f16>()"})); } }`
}
fn scale(q: vec4u) -> array<V, 2> { return array<V, 2>(low(q), high(q)); }
@compute @workgroup_size(8, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x * ${tile.columns}u; let row = id.y * ${tile.rows}u;
  if (row >= N) { return; }
  ${rows.flatMap((r) => columns.map((c) => `var s${r}_${c} = V();`)).join(" ")}
  for (var block = 0u; block < ${K4 / 8}u; block++) {
    ${columns.map((c) => `let q${c} = scale(scales[(col + ${c}u) * ${K4 / 8}u + block]);`).join(" ")}
    for (var i = block * 4u; i < block * 4u + 4u; i++) {
      ${columns.map((c) => `let p${c} = w[(col + ${c}u) * ${K4 / 2}u + i]; let m${c} = M(${four(`p${c}.x`)}, ${four(`p${c}.y`)}); let n${c} = M(${four(`p${c}.z`)}, ${four(`p${c}.w`)});`.replaceAll("q[", `q${c}[`)).join("\n      ")}
      ${rows.map((r) => `{ let v = a[(row + ${r}u) * ${K4 / 2}u + i]; let v0 = low(v); let v1 = high(v); ${columns.map((c) => `s${r}_${c} = add(add(s${r}_${c}, m${c}, v0), n${c}, v1);`).join(" ")} }`).join("\n      ")}
    }
  }
  ${columns.map((c) => `let b${c} = V(half(bias[col + ${c}u]));`).join(" ")}
  ${rows.map((r) => `store(row + ${r}u, col, ${columns.map((c) => `vec4<f16>(s${r}_${c} + b${c})`).join(", ")});`).join(" ")}
}`;
};

export const GELU = `fn gelu(v: vec4<f16>) -> vec4<f16> {
  let x = vec4f(v); let z = abs(x) * 0.7071067811865476; let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return vec4<f16>(0.5 * (x + abs(x) * e));
}`;

/** Tokens of a workgroup of the layer norm, and invocations that share a token: few tokens would keep few threads busy. */
export const NORM_ROWS = 8;
/** Layer norm of `N` tokens of `groups` groups of four, from `x` to `y` or, with `after`, in place. `after` goes over each result. */
export const layerNorm = (N: number, groups: number, epsilon: number, after = "", setup = "") => {
  const part = groups / 16;
  const made = (v: string, at: string) => `${after}(vec4<f16>((${v} - mean) * f) * half(scale[${at}]) + half(shift[${at}]))`;
  return `${CONVERT}
@group(0) @binding(0) var<storage, ${after ? "read_write" : "read"}> x: array<${EIGHT}>;
@group(0) @binding(1) var<storage, read> scale: array<${FOUR}, ${groups}>;
@group(0) @binding(2) var<storage, read> shift: array<${FOUR}, ${groups}>;
${after ? "" : `@group(0) @binding(3) var<storage, read_write> y: array<${EIGHT}>;`}
var<workgroup> parts: array<vec2f, ${NORM_ROWS * 8}>;
${setup}
@compute @workgroup_size(${NORM_ROWS * 8}) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
  let token = id.x * ${NORM_ROWS}u + (me >> 3u);
  if (id.x * ${NORM_ROWS}u >= ${N}u) { return; }
  let first = (me & 7u) * ${part}u; let at = token * ${groups / 2}u + first;
  var sum = vec4f(); var squares = 0f;
  for (var i = 0u; i < ${part}u; i++) { let v = x[at + i]; let a = vec4f(half(v.xy)); let b = vec4f(half(v.zw)); sum += a + b; squares += dot(a, a) + dot(b, b); }
  parts[me] = vec2f(dot(sum, vec4f(1)), squares);
  workgroupBarrier();
  var all = vec2f();
  for (var i = 0u; i < 8u; i++) { all += parts[(me & ~7u) + i]; }
  if (token >= ${N}u) { return; }
  let mean = all.x / ${4 * groups}; let f = inverseSqrt(all.y / ${4 * groups} - mean * mean + ${epsilon});
  for (var i = 0u; i < ${part}u; i++) { let v = x[at + i]; let g = 2u * (first + i); ${after ? "x" : "y"}[at + i] = both(${made("vec4f(half(v.xy))", "g")}, ${made("vec4f(half(v.zw))", "g + 1u")}); }
}`;
};

export interface Attention {
  tokens: number;
  /** Tokens that each set of the input has room for; as many as there are, if not given. */
  room?: number;
  heads: number;
  /** Where the keys and the values are in the input, in sets of all heads. Queries come first. */
  keys?: number;
  values?: number;
  /** Declarations, and what gives the `ATTENTION_ROWS` tokens from `first` their keys `begin`..`stop`; tokens end at `end`. */
  extra?: string;
  span?: string;
  /** The end of the keys among those from `t` on that the shader takes at a time; `stop`, if not given. */
  last?: string;
  /** The first token and the first head of a pass that makes only some of them. */
  from?: [token: string, head: string];
  /** For thousands of keys: what each step adds would be lost next to a sum of 16 bits, so the sum has 32. */
  many?: boolean;
}

/** Tokens that a workgroup of the attention makes; all of them see the same keys. */
export const ATTENTION_ROWS = 64;
/** The factor that makes products of queries and keys fit in 16 bits. */
const SCALE = 1024;

/**
 * Softmax attention of one head. A workgroup takes 32 keys at a time: first each invocation makes
 * the scores of 8 tokens and 4 keys, then the exponentials of one token, then it adds the values to
 * 8 tokens and 8 channels. The sums are relative to a token's largest score so far.
 * `qkv` holds queries, keys and values, each as head, token, 16 groups of four. The matcher's scores
 * pass four million, so their sums are 32-bit numbers.
 */
export const attention = (options: Attention, tile: Tile) => (tile.woven ? wovenAttention(options, tile) : plainAttention(options, tile));

const SPAN = "let begin = 0u; let stop = N; let end = N;";
const START: [string, string] = ["0u", "0u"];

/** The type of the sums over all keys, the names of those of one step, and what adds these to them. */
const sums = (many: boolean) =>
  many
    ? { SUM: "vec4f", o: "p", u: "q", gathered: range(8).map((r) => `o${r} += vec4f(p${r}); u${r} += vec4f(q${r});`).join(" ") }
    : { SUM: "V", o: "o", u: "u", gathered: "" };

const plainAttention = ({ tokens: N, room = N, heads, keys = 1, values = 2, extra = "", span = SPAN, last = "stop", from = START, many = false }: Attention, tile: Tile) => {
  const J2 = HEAD_GROUPS / 2;
  const rows = range(8);
  const quads = range(8); // of keys
  const matrix = (name: string, side: string) => `M(${range(4).map((i) => `${side}(${name}${i})`).join(", ")})`;
  const down = tile.wide ? 1 : 1 / SCALE;
  const { SUM, o, u, gathered } = sums(many);
  return `${CONVERT}
${numbers(tile)}
@group(0) @binding(0) var<storage, read> qkv: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}>;
${extra}
const N = ${N}u; const ROOM = ${room}u; const J = ${J2}u;
var<workgroup> shares: array<vec4f, ${ATTENTION_ROWS * 8}>;
var<workgroup> row: array<f32, ${ATTENTION_ROWS}>;
@compute @workgroup_size(${ATTENTION_ROWS}) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
  let first = ${from[0]} + id.x * ${ATTENTION_ROWS}u; let head = ${from[1]} + id.y;
  ${span}
  if (first >= end) { return; }
  let over = me & 7u; let tokens = me & ~7u; let mine = tokens * 8u;
  let queries = (head * ROOM + first + tokens) * J; let keys = ((${keys * heads}u + head) * ROOM + 4u * over) * J; let values = (${values * heads}u + head) * ROOM * J + over;
  ${rows.map((r) => `var o${r} = ${SUM}(); var u${r} = ${SUM}();`).join(" ")}
  var top = -1e9f; var sum = 0f;
  for (var t = begin; t < stop; t += 32u) {
    let last = ${last};
    {
      ${rows.map((r) => `var s${r} = vec4f();`).join(" ")}
      for (var g = 0u; g < J; g++) {
        let k = keys + t * J + g; let q = queries + g; ${range(4).map((i) => `let k${i} = qkv[k + ${i * J2}u];`).join(" ")}
        let m = transpose(${matrix("k", "low")}); let n = transpose(${matrix("k", "high")});
        ${rows.map((r) => `{ let v = qkv[q + ${r * J2}u]; ${tile.wide ? `s${r} = add(add(s${r}, m, low(v)), n, high(v));` : `s${r} += vec4f(m * (low(v) * ${down})); s${r} += vec4f(n * (high(v) * ${down}));`} }`).join("\n        ")}
      }
      ${rows.map((r) => `shares[mine + ${8 * r}u + over] = s${r};`).join(" ")}
    }
    workgroupBarrier();
    {
      let at = me * 8u;
      ${quads.map((c) => `let f${c} = select(vec4f(-1e9), ${1 / down / 8} * shares[at + ${c}u], vec4u(t) + vec4u(${range(4).map((i) => 4 * c + i).join(", ")}) < vec4u(last));`).join("\n      ")}
      let best = ${quads.reduce((a, c) => (c ? `max(${a}, f${c})` : "f0"), "")};
      let n = max(top, max(max(best.x, best.y), max(best.z, best.w)));
      let fade = exp(top - n); row[me] = fade; sum *= fade; top = n;
      ${quads.map((c) => `{ let e = exp(f${c} - n); sum += dot(e, vec4f(1)); shares[at + ${c}u] = e; }`).join("\n      ")}
    }
    workgroupBarrier();
    {
      ${rows.map((r) => `{ let fade = ${SUM}(vec4f(row[tokens + ${r}u])); o${r} *= fade; u${r} *= fade; }`).join(" ")}
      ${many ? rows.map((r) => `var p${r} = V(); var q${r} = V();`).join(" ") : ""}
      for (var c = 0u; c < 8u; c++) {
        let v = values + (t + 4u * c) * J; let p = mine + c; ${range(4).map((i) => `let v${i} = qkv[v + ${i * J2}u];`).join(" ")}
        let a = ${matrix("v", "low")}; let b = ${matrix("v", "high")};
        ${rows.map((r) => `{ let w = V(shares[p + ${8 * r}u]); ${o}${r} = add(${o}${r}, a, w); ${u}${r} = add(${u}${r}, b, w); }`).join(" ")}
      }
      ${gathered}
    }
    workgroupBarrier();
  }
  row[me] = 1 / sum;
  workgroupBarrier();
  ${rows.map((r) => `{ let t = first + tokens + ${r}u; if (t < N) { let f = row[tokens + ${r}u]; y[(t * ${heads}u + head) * J + over] = both(vec4<f16>(vec4f(o${r}) * f), vec4<f16>(vec4f(u${r}) * f)); } }`).join("\n  ")}
}`;
};

/**
 * The same for large tiles, with queries and keys as `tokenAt` places them: 64 keys at a time, of which
 * an invocation compares 8 with 8 tokens. Neighbours read numbers that lie side by side. The shares of
 * eight keys are packed into 128 bits before the values are added up.
 */
const wovenAttention = ({ tokens: N, room = N, heads, keys = 1, values = 2, extra = "", span = SPAN, last = "stop", from = START, many = false }: Attention, tile: Tile) => {
  const J = HEAD_GROUPS / 2;
  const rows = range(8);
  const [halves, quads, eights] = [range(2), range(BESIDE / 4), range(BESIDE / 8)];
  const matrix = (names: string[], side: string) => `M(${names.map((name) => `${side}(${name})`).join(", ")})`;
  const { SUM, o, u, gathered } = sums(many);
  return `${CONVERT}
${numbers(tile)}
@group(0) @binding(0) var<storage, read> qkv: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}>;
${extra}
const N = ${N}u; const J = ${J}u; const SET = ${room * J}u;
var<workgroup> shares: array<vec4u, ${ATTENTION_ROWS * quads.length}>;
var<workgroup> row: array<f32, ${ATTENTION_ROWS}>;
@compute @workgroup_size(${ATTENTION_ROWS}) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
  let first = ${from[0]} + id.x * ${ATTENTION_ROWS}u; let head = ${from[1]} + id.y;
  ${span}
  if (first >= end) { return; }
  let over = me & 7u; let tokens = me & ~7u; let mine = tokens * ${quads.length}u;
  let queries = head * SET + first * J + tokens / 8u; let values = (${values * heads}u + head) * SET + over;
  ${rows.map((r) => `var o${r} = ${SUM}(); var u${r} = ${SUM}();`).join(" ")}
  var top = -1e9f; var sum = 0f;
  for (var t = begin; t < stop; t += ${BESIDE}u) {
    let last = ${last};
    {
      ${rows.map((r) => halves.map((h) => `var s${r}_${h} = vec4f();`).join(" ")).join(" ")}
      let keys = (${keys * heads}u + head) * SET + t * J + over;
      for (var g = 0u; g < J * 64u; g += 64u) {
        ${halves.map((h) => `${range(4).map((i) => `let k${h}_${i} = qkv[keys + g + ${(4 * h + i) * 8}u];`).join(" ")} let m${h} = transpose(${matrix(range(4).map((i) => `k${h}_${i}`), "low")}); let n${h} = transpose(${matrix(range(4).map((i) => `k${h}_${i}`), "high")});`).join("\n        ")}
        ${rows.map((r) => `{ let v = qkv[queries + g + ${r * 8}u]; let v0 = low(v); let v1 = high(v); ${halves.map((h) => `s${r}_${h} = add(add(s${r}_${h}, m${h}, v0), n${h}, v1);`).join(" ")} }`).join("\n        ")}
      }
      ${rows.map((r) => halves.map((h) => `shares[mine + ${r * quads.length + h}u + 2u * over] = bitcast<vec4u>(s${r}_${h});`).join(" ")).join(" ")}
    }
    workgroupBarrier();
    {
      let at = me * ${quads.length}u;
      ${quads.map((c) => `let f${c} = select(vec4f(-1e9), 0.125 * bitcast<vec4f>(shares[at + ${c}u]), vec4u(t) + vec4u(${range(4).map((i) => 4 * c + i).join(", ")}) < vec4u(last));`).join("\n      ")}
      let best = ${quads.reduce((a, c) => (c ? `max(${a}, f${c})` : "f0"), "")};
      let n = max(top, max(max(best.x, best.y), max(best.z, best.w)));
      let fade = exp(top - n); row[me] = fade; sum *= fade; top = n;
      ${eights.map((c) => `{ let e = exp(f${2 * c} - n); let g = exp(f${2 * c + 1} - n); sum += dot(e + g, vec4f(1)); shares[at + ${c}u] = both(vec4<f16>(e), vec4<f16>(g)); }`).join("\n      ")}
    }
    workgroupBarrier();
    {
      ${rows.map((r) => `{ let fade = ${SUM}(vec4f(row[tokens + ${r}u])); o${r} *= fade; u${r} *= fade; }`).join(" ")}
      ${many ? rows.map((r) => `var p${r} = V(); var q${r} = V();`).join(" ") : ""}
      for (var c = 0u; c < ${eights.length}u; c++) {
        // What lies past the last key has no share, but might be no number at all.
        ${range(8).map((i) => `let v${i} = qkv[values + min(t + 8u * c + ${i}u, last - 1u) * J];`).join(" ")}
        ${halves.map((h) => `let a${h} = ${matrix(range(4).map((i) => `v${4 * h + i}`), "low")}; let b${h} = ${matrix(range(4).map((i) => `v${4 * h + i}`), "high")};`).join(" ")}
        ${rows.map((r) => `{ let p = shares[mine + ${r * quads.length}u + c]; let w0 = low(p); let w1 = high(p); ${o}${r} = add(add(${o}${r}, a0, w0), a1, w1); ${u}${r} = add(add(${u}${r}, b0, w0), b1, w1); }`).join(" ")}
      }
      ${gathered}
    }
    workgroupBarrier();
  }
  row[me] = 1 / sum;
  workgroupBarrier();
  ${rows.map((r) => `{ let t = first + tokens + ${r}u; if (t < N) { let f = row[tokens + ${r}u]; y[(t * ${heads}u + head) * J + over] = both(vec4<f16>(vec4f(o${r}) * f), vec4<f16>(vec4f(u${r}) * f)); } }`).join("\n  ")}
}`;
};

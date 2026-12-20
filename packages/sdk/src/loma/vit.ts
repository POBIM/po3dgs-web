// SPDX-License-Identifier: Apache-2.0
/** WGSL for the layers of DINOv2 ViT-L/14 with 4-bit weights and 16-bit arithmetic. */
export const TOKEN_WIDTH = 1024;
export const VIT_HEADS = 16;
export const VIT_LAYERS = 24;
/** Groups of four channels of a head: 64 channels in both transformers. */
export const HEAD_GROUPS = 16;
const DIM4 = HEAD_GROUPS;
const range = (n: number) => [...Array(n).keys()];

/**
 * y = a W + bias for `N` tokens of `K` numbers. Each invocation makes `rows` rows of four columns.
 * W has 4 bits a number, and a scale and an offset for every 32 numbers of a column. `store` is the
 * statement that puts `v` away for `row` and `col`, a group of four columns.
 */
export const linear = (N: number, K: number, rows: number, store: string, extra = "", setup = "") => `enable f16;
@group(0) @binding(0) var<storage, read> a: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> w: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<mat2x4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f16>>;
${extra}
const N = ${N}u; const K4 = ${K / 4}u;
${setup}
fn store(row: u32, col: u32, v: vec4<f16>) { if (row < N) { ${store} } }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x; let row = id.y * ${rows}u;
  if (row >= N) { return; }
  ${range(rows).map((r) => `let a${r} = min(row + ${r}u, N - 1u) * K4; var s${r} = vec4<f16>();`).join("\n  ")}
  for (var block = 0u; block < K4 / 8u; block++) {
    let q = scales[col * (K4 / 8u) + block];
    for (var i = block * 8u; i < block * 8u + 8u; i++) {
      let p = w[col * K4 + i];
      let m = mat4x4<f16>(
        vec4<f16>(unpack4xU8(p.x & 0x0f0f0f0fu)) * q[0] + q[1], vec4<f16>(unpack4xU8((p.x >> 4u) & 0x0f0f0f0fu)) * q[0] + q[1],
        vec4<f16>(unpack4xU8(p.y & 0x0f0f0f0fu)) * q[0] + q[1], vec4<f16>(unpack4xU8((p.y >> 4u) & 0x0f0f0f0fu)) * q[0] + q[1]);
      ${range(rows).map((r) => `s${r} += m * a[a${r} + i];`).join(" ")}
    }
  }
  let b = bias[col];
  ${range(rows).map((r) => `store(row + ${r}u, col, s${r} + b);`).join(" ")}
}`;

export const GELU = `fn gelu(v: vec4<f16>) -> vec4<f16> {
  let x = vec4f(v); let z = abs(x) * 0.7071067811865476; let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return vec4<f16>(0.5 * (x + abs(x) * e));
}`;

export const layerNorm = (N: number) => `enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> scale: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> shift: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${N}u) { return; }
  let at = id.x * ${TOKEN_WIDTH / 4}u; var sum = vec4f(); var squares = vec4f();
  for (var i = 0u; i < ${TOKEN_WIDTH / 4}u; i++) { let v = vec4f(x[at + i]); sum += v; squares += v * v; }
  let mean = dot(sum, vec4f(1)) / ${TOKEN_WIDTH}.0; let f = inverseSqrt(dot(squares, vec4f(1)) / ${TOKEN_WIDTH}.0 - mean * mean + 1e-6);
  for (var i = 0u; i < ${TOKEN_WIDTH / 4}u; i++) { y[at + i] = vec4<f16>((vec4f(x[at + i]) - mean) * f) * scale[i] + shift[i]; }
}`;

export interface Attention {
  /** Tokens there is room for. */
  tokens: number;
  heads: number;
  /** Where the keys and the values are in the input, in sets of all heads. Queries come first. */
  keys?: number;
  values?: number;
  /** Declarations, and what gives the `ATTENTION_ROWS` tokens from `first` their keys `begin`..`stop`; tokens end at `end`. */
  extra?: string;
  span?: string;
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
export const attention = ({ tokens: N, heads, keys = 1, values = 2, extra = "", span = "let begin = 0u; let stop = N; let end = N;" }: Attention) => {
  const rows = range(8);
  const quads = range(8); // of keys
  const block = (at: string) => `mat4x4<f16>(${range(4).map((i) => `qkv[${at} + ${i * DIM4}u]`).join(", ")})`;
  return `enable f16;
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f16>>;
${extra}
const N = ${N}u; const J = ${DIM4}u;
var<workgroup> shares: array<vec4f, ${ATTENTION_ROWS * 8}>;
var<workgroup> row: array<f32, ${ATTENTION_ROWS}>;
@compute @workgroup_size(${ATTENTION_ROWS}) fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
  let first = id.x * ${ATTENTION_ROWS}u; let head = id.y;
  ${span}
  if (first >= end) { return; }
  let down = me >> 3u; let over = me & 7u; let mine = down * 64u;
  let queries = (head * N + first + 8u * down) * J; let keys = ((${keys * heads}u + head) * N + 4u * over) * J; let values = (${values * heads}u + head) * N * J + 2u * over;
  ${rows.map((r) => `var o${r} = vec4<f16>(); var u${r} = vec4<f16>();`).join(" ")}
  var top = -1e9f; var sum = 0f;
  for (var t = begin; t < stop; t += 32u) {
    {
      ${rows.map((r) => `var s${r} = vec4f();`).join(" ")}
      for (var g = 0u; g < J; g++) {
        let k = keys + t * J + g; let q = queries + g; let m = ${block("k")};
        ${rows.map((r) => `s${r} += vec4f(qkv[q + ${r * DIM4}u] * ${1 / SCALE}h * m);`).join(" ")}
      }
      ${rows.map((r) => `shares[mine + ${8 * r}u + over] = s${r};`).join(" ")}
    }
    workgroupBarrier();
    {
      let at = me * 8u;
      ${quads.map((c) => `let f${c} = select(vec4f(-1e9), ${SCALE / 8} * vec4f(shares[at + ${c}u]), vec4u(t) + vec4u(${range(4).map((i) => 4 * c + i).join(", ")}) < vec4u(stop));`).join("\n      ")}
      let best = ${quads.reduce((a, c) => (c ? `max(${a}, f${c})` : "f0"), "")};
      let n = max(top, max(max(best.x, best.y), max(best.z, best.w)));
      let fade = exp(top - n); row[me] = fade; sum *= fade; top = n;
      ${quads.map((c) => `{ let e = exp(f${c} - n); sum += dot(e, vec4f(1)); shares[at + ${c}u] = e; }`).join("\n      ")}
    }
    workgroupBarrier();
    {
      ${rows.map((r) => `{ let fade = f16(row[8u * down + ${r}u]); o${r} *= fade; u${r} *= fade; }`).join(" ")}
      for (var c = 0u; c < 8u; c++) {
        let v = values + (t + 4u * c) * J; let p = mine + c;
        let a = ${block("v")}; let b = ${block("v + 1u")};
        ${rows.map((r) => `{ let w = vec4<f16>(shares[p + ${8 * r}u]); o${r} += a * w; u${r} += b * w; }`).join(" ")}
      }
    }
    workgroupBarrier();
  }
  row[me] = 1 / sum;
  workgroupBarrier();
  ${rows.map((r) => `{ let t = first + 8u * down + ${r}u; if (t < N) { let at = t * ${heads * DIM4}u + head * J + 2u * over; let f = row[8u * down + ${r}u]; y[at] = vec4<f16>(vec4f(o${r}) * f); y[at + 1u] = vec4<f16>(vec4f(u${r}) * f); } }`).join("\n  ")}
}`;
};

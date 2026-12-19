// SPDX-License-Identifier: Apache-2.0
/** WGSL for the layers of DINOv2 ViT-L/14 with 4-bit weights and 16-bit arithmetic. */
export const TOKEN_WIDTH = 1024;
export const VIT_HEADS = 16;
export const VIT_LAYERS = 24;
const DIM4 = TOKEN_WIDTH / VIT_HEADS / 4;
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

/**
 * Softmax attention without keeping the scores: the sums are relative to the largest score so far.
 * Each invocation makes one head of `R` tokens. `qkv` holds queries, keys and values, each as head,
 * token, 16 groups of four.
 */
export const attention = (N: number, R: number) => `enable f16;
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f16>>;
const N = ${N}u; const J = ${DIM4}u;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let first = id.x * ${R}u; let head = id.y;
  if (first >= N) { return; }
  let keys = (${VIT_HEADS}u + head) * N * J; let values = (${2 * VIT_HEADS}u + head) * N * J;
  ${range(R).map((r) => `let t${r} = min(first + ${r}u, N - 1u); let q${r} = (head * N + t${r}) * J; var top${r} = -1e9f; var all${r} = 0f;
  ${range(DIM4).map((j) => `let q${r}_${j} = qkv[q${r} + ${j}u] * 0.125h; var o${r}_${j} = vec4<f16>();`).join(" ")}`).join("\n  ")}
  for (var t = 0u; t < N; t += 4u) {
    let k0 = keys + t * J; let k1 = k0 + J; let k2 = k1 + J; let k3 = k2 + J;
    ${range(R).map((r) => `var s${r} = vec4<f16>();`).join(" ")}
    ${range(DIM4).map((j) => `{ let m = mat4x4<f16>(qkv[k0 + ${j}u], qkv[k1 + ${j}u], qkv[k2 + ${j}u], qkv[k3 + ${j}u]); ${range(R).map((r) => `s${r} += q${r}_${j} * m;`).join(" ")} }`).join("\n    ")}
    let there = vec4u(t, t + 1u, t + 2u, t + 3u) < vec4u(N);
    ${range(R).map((r) => `let f${r} = select(vec4f(-1e9), vec4f(s${r}), there); let n${r} = max(top${r}, max(max(f${r}.x, f${r}.y), max(f${r}.z, f${r}.w)));
    let fade${r} = exp(top${r} - n${r}); let e${r} = exp(f${r} - n${r}); top${r} = n${r}; all${r} = all${r} * fade${r} + dot(e${r}, vec4f(1)); let d${r} = f16(fade${r}); let p${r} = vec4<f16>(e${r});`).join("\n    ")}
    let v0 = values + t * J; let v1 = v0 + J; let v2 = v1 + J; let v3 = v2 + J;
    ${range(DIM4).map((j) => `{ let m = mat4x4<f16>(${range(4).map((k) => `qkv[v${k} + ${j}u]`).join(", ")}); ${range(R).map((r) => `o${r}_${j} = o${r}_${j} * d${r} + m * p${r};`).join(" ")} }`).join("\n    ")}
  }
  ${range(R).map((r) => `if (first + ${r}u < N) { let at = t${r} * ${TOKEN_WIDTH / 4}u + head * J; ${range(DIM4).map((j) => `y[at + ${j}u] = vec4<f16>(vec4f(o${r}_${j}) / all${r});`).join(" ")} }`).join("\n  ")}
}`;

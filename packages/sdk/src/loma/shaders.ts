// SPDX-License-Identifier: Apache-2.0
/**
 * WGSL for the layers of the LoMa detector and descriptor. Everything computes with 16-bit floats.
 *
 * Feature maps are rows of pixels, each pixel `c` groups of four channels: `(y * w + x) * c + group`.
 * Matrices are 4x4 blocks: output group, input group, then input channel (column) and output channel
 * (row), so that `block * input` gives four outputs. Every buffer has room for a multiple of `ROWS`
 * pixels: a shader that makes `ROWS` pixels at once needs no test for the last ones.
 */
export const ROWS = 16;

const range = (n: number) => [...Array(n).keys()];
const lines = (n: number, line: (k: number) => string, between = "\n  ") => range(n).map(line).join(between);
/** `count` rounded up to whole blocks of `ROWS` pixels. */
export const padded = (count: number) => Math.ceil(count / ROWS) * ROWS;

type Access = "read" | "read_write";
const storage = (binding: number, name: string, type: string, count: number, access: Access = "read") =>
  `@group(0) @binding(${binding}) var<storage, ${access}> ${name}: array<${type}, ${count}>;`;
const MAT = "mat4x4<f16>";
const VEC = "vec4<f16>";

export interface Dense {
  /** Pixels, tokens or tiles. */
  count: number;
  /** Groups of input channels, one number for each input; the results of the inputs are summed up. */
  inputs: number[];
  /** Groups of output channels. */
  outputs: number;
  bias?: boolean;
  relu?: boolean;
  /** Adds this buffer to the result, then scales the sum. */
  add?: boolean;
  scale?: number;
  /** Independent products, one after the other in each buffer. */
  batch?: number;
  /** Stores the outputs in sets of this many groups: first all pixels of the first set, and so on. */
  set?: number;
  rows?: number;
}

/** y = relu((a W + b W' + bias + add) * scale): 1x1 convolutions and matrix products. */
export function dense({ count, inputs, outputs, bias, relu, add, scale = 1, batch = 1, set, rows = ROWS }: Dense): string {
  const pixels = padded(count);
  const extra = inputs.length * 2 + 1;
  const wide = Math.min(outputs, 8);
  const result = (r: number) => {
    let v = `s${r}`;
    if (add) v += ` + r[at + ${r * outputs}u]`;
    if (scale !== 1) v = `(${v}) * ${scale}h`;
    return relu ? `max(${v}, ${VEC}())` : v;
  };
  return `enable f16;
${inputs.map((k, i) => `${storage(2 * i, `w${i}`, MAT, batch * outputs * k)} ${storage(2 * i + 1, `a${i}`, VEC, batch * pixels * k)}`).join("\n")}
${storage(2 * inputs.length, "y", VEC, batch * pixels * outputs, "read_write")}
${bias ? storage(extra, "b", VEC, outputs) : ""}
${add ? storage(extra + (bias ? 1 : 0), "r", VEC, pixels * outputs) : ""}
@compute @workgroup_size(${wide}, ${64 / wide}) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.y * ${rows}u;
  if (row >= ${pixels}u || id.x >= ${outputs}u) { return; }
  ${lines(rows, (r) => `var s${r} = ${bias ? "b[id.x]" : `${VEC}()`};`, " ")}
  ${inputs
    .map(
      (k, i) => `{
    let first = (id.z * ${pixels}u + row) * ${k}u; let block = (id.z * ${outputs}u + id.x) * ${k}u;
    for (var i = 0u; i < ${k}u; i++) {
      let m = w${i}[block + i]; let at = first + i;
      ${lines(rows, (r) => `s${r} += m * a${i}[at + ${r * k}u];`, " ")}
    }
  }`
    )
    .join("\n  ")}
  let at = ${set ? `((id.x / ${set}u) * ${pixels}u + row) * ${set}u + id.x % ${set}u` : `(id.z * ${pixels}u + row) * ${outputs}u + id.x`};
  ${lines(rows, (r) => `y[at + ${r * (set ?? outputs)}u] = ${result(r)};`, " ")}
}`;
}

/** Depthwise 5x5 convolution with a ReLU. Each invocation makes 4 x `high` pixels from shared inputs. */
export function depthwise(w: number, h: number, c: number, high = 2): string {
  return `enable f16;
${storage(0, "w", VEC, c * 25)}
${storage(1, "a", VEC, padded(w * h) * c)}
${storage(2, "y", VEC, padded(w * h) * c, "read_write")}
${storage(3, "b", VEC, c)}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let x = id.y * 4u; let y0 = id.z * ${high}u;
  if (c >= ${c}u || x >= ${w}u || y0 >= ${h}u) { return; }
  ${lines(25, (k) => `let k${k} = w[c * 25u + ${k}u];`, " ")}
  ${lines(high * 4, (k) => `var o${k} = b[c];`, " ")}
  ${lines(8, (i) => `let x${i} = x + ${i}u - 2u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u) * ${c}u + c;`)}
  ${lines(
    high + 4,
    (r) => `{
    let row = y0 + ${r}u - 2u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${w * c}u;
    ${lines(8, (i) => `let p${i} = select(${VEC}(), a[first + c${i}], inside && in${i});`, " ")}
    ${range(high)
      .filter((j) => r >= j && r - j < 5)
      .map((j) => lines(4, (i) => `o${j * 4 + i} += ${lines(5, (k) => `k${(r - j) * 5 + k} * p${i + k}`, " + ")};`, " "))
      .join("\n    ")}
  }`
  )}
  ${lines(high * 4, (k) => `if (x + ${k % 4}u < ${w}u && y0 + ${k >> 2}u < ${h}u) { y[((y0 + ${k >> 2}u) * ${w}u + x + ${k % 4}u) * ${c}u + c] = max(o${k}, ${VEC}()); }`)}
}`;
}

/** 3x3 convolution with a ReLU of RGBA bytes, normalized first. */
export function imageConvolution(w: number, h: number, c: number, mean: readonly number[], std: readonly number[]): string {
  const vec = (v: readonly number[]) => `vec4f(${v.join(", ")}, ${v === std ? 1 : 0})`;
  return `enable f16;
${storage(0, "w", MAT, c * 9)}
${storage(1, "a", "u32", w * h)}
${storage(2, "y", VEC, padded(w * h) * c, "read_write")}
${storage(3, "b", VEC, c)}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let x = id.y * 4u; let y0 = id.z * 2u;
  if (c >= ${c}u || x >= ${w}u || y0 >= ${h}u) { return; }
  ${lines(9, (k) => `let k${k} = w[c * 9u + ${k}u];`, " ")}
  ${lines(8, (k) => `var o${k} = b[c];`, " ")}
  ${lines(6, (i) => `let x${i} = x + ${i}u - 1u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u);`)}
  ${lines(
    4,
    (r) => `{
    let row = y0 + ${r}u - 1u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${w}u;
    ${lines(6, (i) => `let p${i} = select(${VEC}(), ${VEC}((vec4f(unpack4x8unorm(a[first + c${i}]).rgb, 0) - ${vec(mean)}) / ${vec(std)}), inside && in${i});`)}
    ${range(2)
      .filter((j) => r >= j && r - j < 3)
      .map((j) => lines(4, (i) => `o${j * 4 + i} += ${lines(3, (k) => `k${(r - j) * 3 + k} * p${i + k}`, " + ")};`, " "))
      .join("\n    ")}
  }`
  )}
  ${lines(8, (k) => `if (x + ${k % 4}u < ${w}u && y0 + ${k >> 2}u < ${h}u) { y[((y0 + ${k >> 2}u) * ${w}u + x + ${k % 4}u) * ${c}u + c] = max(o${k}, ${VEC}()); }`)}
}`;
}

/** 2x2 maximum, stride 2; an odd last row or column is left out. */
export function maxPool(w: number, h: number, c: number): string {
  const [ow, oh] = [w >> 1, h >> 1];
  return `enable f16;
${storage(0, "a", VEC, padded(w * h) * c)}
${storage(1, "y", VEC, padded(ow * oh) * c, "read_write")}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c}u || id.y >= ${ow}u || id.z >= ${oh}u) { return; }
  let at = (id.z * ${2 * w}u + id.y * 2u) * ${c}u + id.x;
  y[(id.z * ${ow}u + id.y) * ${c}u + id.x] = max(max(a[at], a[at + ${c}u]), max(a[at + ${w * c}u], a[at + ${(w + 1) * c}u]));
}`;
}

/** Copies `c` groups of four numbers. */
export function copy(c: number): string {
  return `enable f16;
${storage(0, "a", VEC, c)}
${storage(1, "y", VEC, c, "read_write")}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < ${c}u) { y[id.x] = a[id.x]; } }`;
}

/** The two cells of an axis around an output cell, as ONNX's `half_pixel` resize picks them. */
const cells = (name: string, at: string, from: number, to: number) =>
  `let ${name}s = clamp((f32(${at}) + 0.5) * ${from / to} - 0.5, 0.0, ${from - 1}.0); let ${name}0 = u32(${name}s); let ${name}1 = min(${name}0 + 1u, ${from - 1}u); let ${name}f = ${name}s - f32(${name}0);`;

/** Bilinear resize. */
export function resize(w: number, h: number, c: number, ow: number, oh: number): string {
  return `enable f16;
${storage(0, "a", VEC, padded(w * h) * c)}
${storage(1, "y", VEC, padded(ow * oh) * c, "read_write")}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c}u || id.y >= ${ow}u || id.z >= ${oh}u) { return; }
  ${cells("x", "id.y", w, ow)} ${cells("y", "id.z", h, oh)}
  let fx = f16(xf); let fy = f16(yf); let top = y0 * ${w}u; let low = y1 * ${w}u;
  y[(id.z * ${ow}u + id.y) * ${c}u + id.x] =
    (a[(top + x0) * ${c}u + id.x] * (1h - fx) + a[(top + x1) * ${c}u + id.x] * fx) * (1h - fy) +
    (a[(low + x0) * ${c}u + id.x] * (1h - fx) + a[(low + x1) * ${c}u + id.x] * fx) * fy;
}`;
}

/** The detector's last layer: one 32-bit logit per pixel, added to the enlarged logits of the stage before. */
export function logits(w: number, h: number, c: number, fromW: number, fromH: number): string {
  return `enable f16;
${storage(0, "w", MAT, c)}
${storage(1, "a", VEC, padded(w * h) * c)}
${storage(2, "y", "f32", w * h, "read_write")}
${storage(3, "b", VEC, 1)}
${storage(4, "r", VEC, padded(fromW * fromH))}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${w}u || id.y >= ${h}u) { return; }
  ${cells("x", "id.x", fromW, w)} ${cells("y", "id.y", fromH, h)}
  let at = id.y * ${w}u + id.x; var s = b[0];
  for (var i = 0u; i < ${c}u; i++) { s += w[i] * a[at * ${c}u + i]; }
  y[at] = f32(s.x) + mix(mix(f32(r[y0 * ${fromW}u + x0].x), f32(r[y0 * ${fromW}u + x1].x), xf), mix(f32(r[y1 * ${fromW}u + x0].x), f32(r[y1 * ${fromW}u + x1].x), xf), yf);
}`;
}

/*
 * 3x3 convolutions run as Winograd's F(4x4, 3x3): a tile of 6x6 pixels becomes 36 sums, each of them
 * goes through a matrix of its own, and 36 results become 4x4 pixels. That is a quarter of the
 * multiplications. The sums are the values at 0, +-sqrt(1/2), +-sqrt(2) and infinity, which keeps
 * the numbers close to each other, as 16-bit floats need it.
 */
const P = Math.SQRT1_2;
const Q = Math.SQRT2;
const num = (v: number) => `${v.toPrecision(9)}`;

/** Six values at the points from six pixels. */
export const toPoints = (d: string[], o: string[]) => `
  let e1 = (4h * ${d[2]} - 2h * ${d[4]}) * ${num(1 / 3)}h; let f1 = (${d[1]} * ${num((4 * P) / 3)}h - ${d[3]} * ${num((2 * P) / 3)}h);
  let e2 = (${d[4]} - 0.5h * ${d[2]}) * ${num(1 / 6)}h; let f2 = (${d[3]} * ${num(Q / 6)}h - ${d[1]} * ${num(Q / 12)}h);
  ${o[0]} = ${d[0]} - 2.5h * ${d[2]} + ${d[4]}; ${o[1]} = e1 + f1; ${o[2]} = e1 - f1; ${o[3]} = e2 + f2; ${o[4]} = e2 - f2; ${o[5]} = ${d[1]} - 2.5h * ${d[3]} + ${d[5]};`;

/** Four pixels from six values at the points. */
export const toPixels = (v: string[], o: string[]) => `
  let sum1 = ${v[1]} + ${v[2]}; let dif1 = ${v[1]} - ${v[2]}; let sum2 = ${v[3]} + ${v[4]}; let dif2 = ${v[3]} - ${v[4]};
  ${o[0]} = ${v[0]} + sum1 + sum2; ${o[1]} = dif1 * ${num(P)}h + dif2 * ${num(Q)}h; ${o[2]} = sum1 * 0.5h + sum2 * 2h; ${o[3]} = dif1 * ${num(P ** 3)}h + dif2 * ${num(Q ** 3)}h + ${v[5]};`;

/** Values of a kernel of three taps at the six points. */
export const KERNEL_POINTS = [[1, 0, 0], [1, P, 0.5], [1, -P, 0.5], [1, Q, 2], [1, -Q, 2], [0, 0, 1]];

/** The 36 matrices of a convolution, from its nine. */
export function winogradWeights(inputs: number, outputs: number): string {
  const points = KERNEL_POINTS;
  const sum = (row: number[], name: (k: number) => string) =>
    row.flatMap((v, k) => (v === 0 ? [] : v === 1 ? [name(k)] : [`${num(v)} * ${name(k)}`])).join(" + ");
  const blocks = inputs * outputs;
  return `enable f16;
${storage(0, "w", MAT, blocks * 9)}
${storage(1, "y", MAT, blocks * 36, "read_write")}
fn wide(m: ${MAT}) -> mat4x4f { return mat4x4f(vec4f(m[0]), vec4f(m[1]), vec4f(m[2]), vec4f(m[3])); }
fn half(m: mat4x4f) -> ${MAT} { return ${MAT}(${VEC}(m[0]), ${VEC}(m[1]), ${VEC}(m[2]), ${VEC}(m[3])); }
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  let at = group.x * 64u + local;
  if (at >= ${blocks}u) { return; }
  ${lines(9, (k) => `let k${k} = wide(w[at * 9u + ${k}u]);`, " ")}
  ${lines(18, (k) => `let r${k} = ${sum(points[Math.floor(k / 3)], (j) => `k${j * 3 + (k % 3)}`)};`)}
  ${lines(36, (k) => `y[${k * blocks}u + at] = half(${sum(points[k % 6], (j) => `r${Math.floor(k / 6) * 3 + j}`)});`)}
}`;
}

/** Rows of tiles are worked off in strips, so that the 36 sums need little memory: `strip.x` is the first. */
const STRIP = (binding: number) => `@group(0) @binding(${binding}) var<uniform> strip: vec4u;`;

/** 6x6 pixels of each tile to 36 sums. `tiles`: room for tiles in the buffer. */
export function winogradIn(w: number, h: number, c: number, tiles: number): string {
  const across = Math.ceil(w / 4);
  return `enable f16;
${storage(0, "a", VEC, padded(w * h) * c)}
${storage(1, "y", VEC, 36 * tiles * c, "read_write")}
${STRIP(2)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let down = id.z + strip.x;
  if (c >= ${c}u || id.y >= ${across}u || down >= ${Math.ceil(h / 4)}u) { return; }
  ${lines(36, (k) => `var d${k}: ${VEC};`, " ")}
  ${lines(6, (i) => `let x${i} = id.y * 4u + ${i}u - 1u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u) * ${c}u + c;`)}
  ${lines(
    6,
    (j) => `{
    let row = down * 4u + ${j}u - 1u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${w * c}u;
    ${lines(6, (i) => `let p${i} = select(${VEC}(), a[first + c${i}], inside && in${i});`, " ")}
    ${toPoints(range(6).map((i) => `p${i}`), range(6).map((i) => `d${j * 6 + i}`))}
  }`
  )}
  let at = (id.z * ${across}u + id.y) * ${c}u + c;
  ${lines(
    6,
    (i) => `{
    ${lines(6, (j) => `var q${j}: ${VEC};`, " ")}
    ${toPoints(range(6).map((j) => `d${j * 6 + i}`), range(6).map((j) => `q${j}`))}
    ${lines(6, (j) => `y[${(j * 6 + i) * tiles * c}u + at] = q${j};`, " ")}
  }`
  )}
}`;
}

/** 36 results of each tile to 4x4 pixels, with bias and ReLU. */
export function winogradOut(w: number, h: number, c: number, tiles: number): string {
  const across = Math.ceil(w / 4);
  return `enable f16;
${storage(0, "a", VEC, 36 * tiles * c)}
${storage(1, "y", VEC, padded(w * h) * c, "read_write")}
${STRIP(2)}
${storage(3, "b", VEC, c)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let down = id.z + strip.x;
  if (c >= ${c}u || id.y >= ${across}u || down >= ${Math.ceil(h / 4)}u) { return; }
  let at = (id.z * ${across}u + id.y) * ${c}u + c;
  ${lines(24, (k) => `var d${k}: ${VEC};`, " ")}
  ${lines(
    6,
    (j) => `{
    ${lines(6, (i) => `let p${i} = a[${(j * 6 + i) * tiles * c}u + at];`, " ")}
    ${toPixels(range(6).map((i) => `p${i}`), range(4).map((i) => `d${j * 4 + i}`))}
  }`
  )}
  let x = id.y * 4u; let y0 = down * 4u; let bias = b[c];
  ${lines(
    4,
    (i) => `if (x + ${i}u < ${w}u) {
    ${lines(4, (j) => `var q${j}: ${VEC};`, " ")}
    ${toPixels(range(6).map((j) => `d${j * 4 + i}`), range(4).map((j) => `q${j}`))}
    ${lines(4, (j) => `if (y0 + ${j}u < ${h}u) { y[((y0 + ${j}u) * ${w}u + x + ${i}u) * ${c}u + c] = max(q${j} + bias, ${VEC}()); }`)}
  }`
  )}
}`;
}

/** The photo, resized to `grid` x `grid` patches of 14 x 14 pixels, as a row of numbers for each patch: channel, row, column. */
export function patches(side: number, grid: number): string {
  const to = grid * 14;
  return `enable f16;
${storage(0, "a", "u32", side * side)}
${storage(1, "y", VEC, padded(grid * grid) * 147, "read_write")}
fn pixel(x: u32, y: u32) -> vec3f { return unpack4x8unorm(a[y * ${side}u + x]).rgb; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 147u || id.y >= ${grid * grid}u) { return; }
  var v = vec4f();
  for (var k = 0u; k < 4u; k++) {
    let n = id.x * 4u + k; let cell = n % 196u;
    ${cells("x", `(id.y % ${grid}u) * 14u + cell % 14u`, side, to)} ${cells("y", `(id.y / ${grid}u) * 14u + cell / 14u`, side, to)}
    v[k] = mix(mix(pixel(x0, y0), pixel(x1, y0), xf), mix(pixel(x0, y1), pixel(x1, y1), xf), yf)[n / 196u];
  }
  y[id.y * 147u + id.x] = ${VEC}(v);
}`;
}

/** The descriptors at the keypoints: weighted cells of three maps, two of them through the matrix that the network applies to the whole map. `taps` holds cell and weight of every tap of a keypoint, then the summed weight of each keypoint. */
export function sample(most: number, dims: number, maps: { cells: number; c: number; taps: number }[]): string {
  const [coarse, middle, fine] = maps;
  const all = maps.reduce((n, m) => n + m.taps, 0);
  const read = (name: string, { c, taps }: { c: number; taps: number }, at: number) => `var ${name}: array<vec4f, ${c}>;
  for (var t = 0u; t < ${taps}u; t++) {
    let tap = taps[id.x * ${all}u + ${at}u + t]; let first = tap.x * ${c}u; let f = bitcast<f32>(tap.y);
    for (var i = 0u; i < ${c}u; i++) { ${name}[i] += vec4f(${name}s[first + i]) * f; }
  }`;
  return `enable f16;
${storage(0, "coarses", VEC, padded(coarse.cells) * coarse.c)}
${storage(1, "middles", VEC, padded(middle.cells) * middle.c)}
${storage(2, "fines", VEC, padded(fine.cells) * fine.c)}
${storage(3, "wm", MAT, dims * middle.c)}
${storage(4, "wf", MAT, dims * fine.c)}
${storage(5, "b", VEC, dims)}
${storage(6, "taps", "vec2u", most * (all + 1))}
${storage(7, "y", "vec4f", most * dims, "read_write")}
fn wide(m: ${MAT}) -> mat4x4f { return mat4x4f(vec4f(m[0]), vec4f(m[1]), vec4f(m[2]), vec4f(m[3])); }
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${most}u) { return; }
  ${read("coarse", coarse, 0)}
  ${read("middle", middle, coarse.taps)}
  ${read("fine", fine, coarse.taps + middle.taps)}
  let inside = bitcast<f32>(taps[${most * all}u + id.x].y);
  for (var d = 0u; d < ${dims}u; d++) {
    var v = coarse[d] + vec4f(b[d]) * inside;
    for (var i = 0u; i < ${middle.c}u; i++) { v += wide(wm[d * ${middle.c}u + i]) * middle[i]; }
    for (var i = 0u; i < ${fine.c}u; i++) { v += wide(wf[d * ${fine.c}u + i]) * fine[i]; }
    y[id.x * ${dims}u + d] = v;
  }
}`;
}

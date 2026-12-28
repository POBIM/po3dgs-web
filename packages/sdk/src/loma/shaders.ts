// SPDX-License-Identifier: Apache-2.0
/**
 * WGSL for the layers of the LoMa detector and descriptor, and of other networks. Everything computes with 16-bit floats.
 *
 * Feature maps are rows of pixels, each pixel `c` groups of four channels: `(y * w + x) * c + group`.
 * Matrices are 4x4 blocks: output group, input group, then input channel (column) and output channel
 * (row), so that `block * input` gives four outputs. Every buffer has room for a multiple of `ROWS`
 * pixels: a shader that makes `ROWS` pixels at once needs no test for the last ones.
 *
 * Four 16-bit numbers in a buffer are declared as two 32-bit ones, or eight as four. On Windows a
 * NVIDIA card moves every number of a `vec4<f16>` on its own, and one write of 128 bits takes as long
 * as one of 16.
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
/** Four 16-bit numbers in a buffer, eight of them, and a 4x4 block as two times eight. */
export const FOUR = "vec2u";
export const EIGHT = "vec4u";
export const CONVERT = `enable f16;
fn half(v: vec2u) -> ${VEC} { return bitcast<${VEC}>(v); }
fn bits(v: ${VEC}) -> vec2u { return bitcast<vec2u>(v); }
fn both(a: ${VEC}, b: ${VEC}) -> vec4u { return vec4u(bits(a), bits(b)); }
fn block(a: vec4u, b: vec4u) -> ${MAT} { return ${MAT}(half(a.xy), half(a.zw), half(b.xy), half(b.zw)); }`;

/**
 * What an invocation takes of a pixel: two groups of four channels, or one where their number is
 * odd or `most` is 1. `type` is what lies in the buffer, `of` one of the groups in it.
 */
const lot = (c: number, most = 2) => {
  const size = c % 2 ? 1 : most;
  return {
    size,
    type: size === 2 ? EIGHT : FOUR,
    of: (name: string, k: number) => (size === 2 ? `half(${name}.${k ? "zw" : "xy"})` : `half(${name})`),
    put: (value: (k: number) => string) => (size === 2 ? `both(${value(0)}, ${value(1)})` : `bits(${value(0)})`),
    each: (line: (k: number) => string, between = " ") => lines(size, line, between),
  };
};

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
  /** Stores the outputs in sets of `SET` groups: first all pixels of the first set, and so on. The first so many are queries or keys (`tokenAt`). */
  sets?: number;
}

/** What one invocation makes of a matrix product. */
export interface Tile {
  /** 8 or 16. */
  rows: number;
  /** Groups of four columns, where the product has an even number of them. */
  columns: number;
  /** Sums up in 32 bits. */
  wide: boolean;
  /** Has the weights of neighbours side by side (`wovenColumns`). */
  woven: boolean;
}

/**
 * A product spends its time on reading, and a larger tile makes more of each number read. NVIDIA has
 * the registers for the largest one and computes with 32 bits as fast as with 16; Apple has neither.
 */
export const tileFor = (vendor: string | undefined): Tile =>
  vendor === "nvidia" ? { rows: 16, columns: 2, wide: true, woven: true } : { rows: 8, columns: 2, wide: false, woven: false };

/** Invocations of a workgroup along the columns and the rows, for `outputs` groups of columns. */
const PRODUCT = 32;
const columnsOf = (outputs: number, tile: Tile) => (outputs % tile.columns ? 1 : tile.columns);
/** All workgroups have the same number of columns, because their weights are woven in stretches of one length. */
const across = (outputs: number, tile: Tile) => {
  const n = outputs / columnsOf(outputs, tile);
  return n <= 8 ? n : n % 8 ? n & -n : 8;
};

/**
 * How many groups of columns have their weights side by side: first the first 128 bits of each, then
 * the second and so on, those of the even groups before those of the odd ones. The invocations of a
 * workgroup then read one stretch of memory at a time. 1: one group after the other, as in the file.
 */
export const wovenColumns = (outputs: number, tile: Tile) => (tile.woven && columnsOf(outputs, tile) === 2 ? 2 * across(outputs, tile) : 1);
/** Where 128 bits lie in woven weights: number `j` of the `n` of group `col`. */
const wovenAt = (col: string, n: number, j: string, columns: number) =>
  columns === 1 ? `(${col}) * ${n}u + ${j}` : `((${col}) / ${columns}u * ${n}u + ${j}) * ${columns}u + (${col}) % 2u * ${columns / 2}u + (${col}) % ${columns}u / 2u`;
/** Weaves weights of `count` times 128 bits, `n` for each group of columns. */
export const weave = (count: number, n: number, columns: number) => `${storage(0, "a", EIGHT, count)}
${storage(1, "y", EIGHT, count, "read_write")}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  let at = group.x * 64u + local; if (at >= ${count}u) { return; }
  let col = at / ${n}u; let j = at % ${n}u; y[${wovenAt("col", n, "j", columns)}] = a[at];
}`;
/** The weights that an invocation of a product reads: 128 bits, number `j` of group `c` of its columns. */
export const wovenRead = (name: string, n: number, columns: number) => ({
  setup: columns === 1 ? "" : `let ${name}_run = (id.z * GROUPS + col) / ${columns}u * ${n}u; let ${name}_mine = col % ${columns}u / 2u;`,
  at: (c: number, j: string) => (columns === 1 ? `${name}[(id.z * GROUPS + col + ${c}u) * ${n}u + ${j}]` : `${name}[(${name}_run + ${j}) * ${columns}u + ${(c * columns) / 2}u + ${name}_mine]`),
});
/** Workgroups along the columns and the rows of a product. */
export const productGroups = (outputs: number, count: number, tile: Tile): [number, number] => [
  outputs / columnsOf(outputs, tile) / across(outputs, tile),
  count / tile.rows / (PRODUCT / across(outputs, tile)),
];

/**
 * Numbers of a tile: the two halves of 128 bits as four of them each, as one read of 128 bits costs
 * as much as one of 64; and `add`, s + m v. Chrome on Windows only joins a product and a sum where the shader says `fma`.
 */
export const numbers = ({ wide }: Tile) => `alias V = ${wide ? "vec4f" : VEC}; alias M = ${wide ? "mat4x4f" : MAT};
${wide
  ? `fn low(v: vec4u) -> V { return V(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn high(v: vec4u) -> V { return V(unpack2x16float(v.z), unpack2x16float(v.w)); }`
  : `fn low(v: vec4u) -> V { return bitcast<V>(v.xy); }
fn high(v: vec4u) -> V { return bitcast<V>(v.zw); }`}
fn add(s: V, m: M, v: V) -> V { return fma(m[3], V(v.w), fma(m[2], V(v.z), fma(m[1], V(v.y), fma(m[0], V(v.x), s)))); }`;

/** Groups of four channels of a head of a transformer. */
export const SET = 16;
/** Tokens whose queries or keys lie side by side, where that is done. */
export const BESIDE = 64;
/**
 * Where a token's 128 bits number `g` lie in a set of queries or keys. Woven, 64 tokens are together:
 * first the first bits of all of them, and among those the ones of every eighth token side by side,
 * as the invocations of the attention read them.
 */
export const tokenAt = (token: string, g: string, { woven }: Tile) =>
  woven ? `((${token}) & ~63u) * ${SET / 2}u + (${g}) * 64u + ((${token}) & 7u) * 8u + ((${token}) & 63u) / 8u` : `(${token}) * ${SET / 2}u + ${g}`;

/** Groups of channels at a time in the shaders below: NVIDIA has the registers for two where they take many. */
const together = (tile: Tile) => (tile.wide ? 2 : 1);

/** y = relu((a W + b W' + bias + add) * scale): 1x1 convolutions and matrix products. */
export function dense({ count, inputs, outputs, bias, relu, add, scale = 1, batch = 1, sets }: Dense, tile: Tile): string {
  const { rows, wide } = tile;
  const pixels = padded(count);
  const columns = columnsOf(outputs, tile);
  const extra = inputs.length * 2 + 1;
  const x = across(outputs, tile);
  const each = (line: (r: number, c: number) => string) => lines(rows * columns, (k) => line(Math.floor(k / columns), k % columns), " ");
  const out = lot(outputs, columns);
  const result = (r: number, c: number) => {
    let v = `s${r}_${c}`;
    if (add) v += ` + V(${out.of(`r${r}`, c)})`;
    if (scale !== 1) v = `(${v}) * ${scale}`;
    if (relu) v = `max(${v}, V())`;
    return wide ? `${VEC}(${v})` : v;
  };
  const product = (k: number, i: number) => `{
    let first = (id.z * ${pixels}u + row) * ${k / 2}u; ${read(k, i).setup}
    for (var i = 0u; i < ${k / 2}u; i++) {
      let at = first + i;
      ${lines(columns, (c) => `${lines(4, (t) => `let h${c}_${t} = ${read(k, i).at(c, `i * 4u + ${t}u`)};`, " ")} let m${c} = ${matrix(c, 0)}; let n${c} = ${matrix(c, 2)};`)}
      ${lines(rows, (r) => `{ let v = a${i}[at + ${(r * k) / 2}u]; let v0 = low(v); let v1 = high(v); ${lines(columns, (c) => `s${r}_${c} = add(add(s${r}_${c}, m${c}, v0), n${c}, v1);`, " ")} }`)}
    }
  }`;
  const read = (k: number, i: number) => wovenRead(`w${i}`, 2 * k, wovenColumns(outputs, tile));
  const matrix = (c: number, t: number) => `M(low(h${c}_${t}), high(h${c}_${t}), low(h${c}_${t + 1}), high(h${c}_${t + 1}))`;
  /** An input with an odd number of groups: four numbers at a time. */
  const odd = (k: number, i: number) => `{
    let first = (id.z * ${pixels}u + row) * ${k}u; ${read(k, i).setup}
    for (var i = 0u; i < ${k}u; i++) {
      let at = first + i;
      ${lines(columns, (c) => `let h${c} = block(${read(k, i).at(c, "2u * i")}, ${read(k, i).at(c, "2u * i + 1u")}); let m${c} = M(V(h${c}[0]), V(h${c}[1]), V(h${c}[2]), V(h${c}[3]));`, " ")}
      ${lines(rows, (r) => `{ let v = V(half(a${i}[at + ${r * k}u])); ${lines(columns, (c) => `s${r}_${c} = add(s${r}_${c}, m${c}, v);`, " ")} }`)}
    }
  }`;
  const place = (r: number) => {
    if (sets === undefined) return `at / ${out.size}u + ${(r * outputs) / out.size}u`;
    if (out.size !== 2) throw new Error("A set has an even number of groups.");
    const plain = `(row + ${r}u) * ${SET / 2}u + part`;
    return `start + ${tile.woven ? `select(${plain}, ${tokenAt(`row + ${r}u`, "part", tile)}, col < ${sets * SET}u)` : plain}`;
  };
  return `${CONVERT}
${numbers(tile)}
${inputs.map((k, i) => `${storage(2 * i, `w${i}`, EIGHT, batch * outputs * k * 2)}
${k % 2 ? storage(2 * i + 1, `a${i}`, FOUR, batch * pixels * k) : storage(2 * i + 1, `a${i}`, EIGHT, (batch * pixels * k) / 2)}`).join("\n")}
${storage(2 * inputs.length, "y", out.type, (batch * pixels * outputs) / out.size, "read_write")}
${bias ? storage(extra, "b", FOUR, outputs) : ""}
${add ? storage(extra + (bias ? 1 : 0), "r", out.type, (pixels * outputs) / out.size) : ""}
const GROUPS = ${outputs}u;
@compute @workgroup_size(${x}, ${PRODUCT / x}) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.y * ${rows}u; let col = id.x * ${columns}u;
  if (row >= ${pixels}u || col >= ${outputs}u) { return; }
  ${lines(columns, (c) => `let b${c} = ${bias ? `V(half(b[col + ${c}u]))` : "V()"};`, " ")}
  ${each((r, c) => `var s${r}_${c} = b${c};`)}
  ${inputs.map((k, i) => (k % 2 ? odd : product)(k, i)).join("\n  ")}
  let at = (id.z * ${pixels}u + row) * ${outputs}u + col;
  ${sets === undefined ? "" : `let start = col / ${SET}u * ${(pixels * SET) / 2}u; let part = col % ${SET}u / 2u;`}
  ${add ? lines(rows, (r) => `let r${r} = r[at / ${out.size}u + ${(r * outputs) / out.size}u];`, " ") : ""}
  ${lines(rows, (r) => `y[${place(r)}] = ${out.put((c) => result(r, c))};`)}
}`;
}

/** Depthwise 5x5 convolution with a ReLU. Each invocation makes 4 x `high` pixels from shared inputs. */
export function depthwise(w: number, h: number, c: number, tile: Tile, high = 2): string {
  const part = lot(c, together(tile));
  return `${CONVERT}
${storage(0, "w", FOUR, c * 25)}
${storage(1, "a", part.type, (padded(w * h) * c) / part.size)}
${storage(2, "y", part.type, (padded(w * h) * c) / part.size, "read_write")}
${storage(3, "b", FOUR, c)}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let x = id.y * 4u; let y0 = id.z * ${high}u;
  if (c >= ${c / part.size}u || x >= ${w}u || y0 >= ${h}u) { return; }
  ${part.each((g) => `let g${g} = c * ${part.size}u + ${g}u; let b${g} = half(b[g${g}]); ${lines(25, (k) => `let k${g}_${k} = half(w[g${g} * 25u + ${k}u]);`, " ")}
  ${lines(high * 4, (k) => `var o${g}_${k} = b${g};`, " ")}`, "\n  ")}
  ${lines(8, (i) => `let x${i} = x + ${i}u - 2u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u) * ${c / part.size}u + c;`)}
  ${lines(
    high + 4,
    (r) => `{
    let row = y0 + ${r}u - 2u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${(w * c) / part.size}u;
    ${lines(8, (i) => `let q${i} = select(${part.type}(), a[first + c${i}], inside && in${i}); ${part.each((g) => `let p${g}_${i} = ${part.of(`q${i}`, g)};`)}`, " ")}
    ${range(high)
      .filter((j) => r >= j && r - j < 5)
      .map((j) => part.each((g) => lines(4, (i) => `o${g}_${j * 4 + i} = ${range(5).reduce((sum, k) => `fma(k${g}_${(r - j) * 5 + k}, p${g}_${i + k}, ${sum})`, `o${g}_${j * 4 + i}`)};`, " ")))
      .join("\n    ")}
  }`
  )}
  ${lines(high * 4, (k) => `if (x + ${k % 4}u < ${w}u && y0 + ${k >> 2}u < ${h}u) { y[((y0 + ${k >> 2}u) * ${w}u + x + ${k % 4}u) * ${c / part.size}u + c] = ${part.put((g) => `max(o${g}_${k}, ${VEC}())`)}; }`)}
}`;
}

/** Large maps are worked off in strips of rows, so that they need little memory: `strip.x` is the first one. */
const STRIP = (binding: number) => `@group(0) @binding(${binding}) var<uniform> strip: vec4u;`;

/** 3x3 convolution with a ReLU of RGBA bytes, normalized first: `rows` rows of the result from the strip's first on. */
export function imageConvolution(w: number, h: number, rows: number, c: number, mean: readonly number[], std: readonly number[]): string {
  const vec = (v: readonly number[]) => `vec4f(${v.join(", ")}, ${v === std ? 1 : 0})`;
  const part = lot(c);
  return `${CONVERT}
${storage(0, "w", EIGHT, c * 18)}
${storage(1, "a", "u32", w * h)}
${storage(2, "y", part.type, (padded(w * rows) * c) / part.size, "read_write")}
${storage(3, "b", FOUR, c)}
${STRIP(4)}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let x = id.y * 4u; let y0 = id.z * 2u;
  if (c >= ${c / part.size}u || x >= ${w}u || y0 >= ${rows}u) { return; }
  ${part.each((g) => `let g${g} = c * ${part.size}u + ${g}u; let b${g} = half(b[g${g}]); ${lines(9, (k) => `let k${g}_${k} = block(w[g${g} * 18u + ${2 * k}u], w[g${g} * 18u + ${2 * k + 1}u]);`, " ")}
  ${lines(8, (k) => `var o${g}_${k} = b${g};`, " ")}`, "\n  ")}
  ${lines(6, (i) => `let x${i} = x + ${i}u - 1u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u);`)}
  ${lines(
    4,
    (r) => `{
    let row = strip.x + y0 + ${r}u - 1u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${w}u;
    ${lines(6, (i) => `let p${i} = select(${VEC}(), ${VEC}((vec4f(unpack4x8unorm(a[first + c${i}]).rgb, 0) - ${vec(mean)}) / ${vec(std)}), inside && in${i});`)}
    ${range(2)
      .filter((j) => r >= j && r - j < 3)
      .map((j) => part.each((g) => lines(4, (i) => `o${g}_${j * 4 + i} += ${lines(3, (k) => `k${g}_${(r - j) * 3 + k} * p${i + k}`, " + ")};`, " ")))
      .join("\n    ")}
  }`
  )}
  ${lines(8, (k) => `if (x + ${k % 4}u < ${w}u && y0 + ${k >> 2}u < ${rows}u) { y[((y0 + ${k >> 2}u) * ${w}u + x + ${k % 4}u) * ${c / part.size}u + c] = ${part.put((g) => `max(o${g}_${k}, ${VEC}())`)}; }`)}
}`;
}

/** 2x2 maximum, stride 2; an odd last row or column is left out. With `into`, a strip of a map of so many rows. */
export function maxPool(w: number, h: number, c: number, into?: number): string {
  const [ow, oh] = [w >> 1, into ?? h >> 1];
  const part = lot(c);
  const n = c / part.size;
  return `${CONVERT}
${storage(0, "a", part.type, padded(w * h) * n)}
${storage(1, "y", part.type, padded(ow * oh) * n, "read_write")}
${into ? STRIP(2) : "const strip = vec4u();"}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = strip.x / 2u + id.z;
  if (id.x >= ${n}u || id.y >= ${ow}u || id.z >= ${h >> 1}u || row >= ${oh}u) { return; }
  let at = (id.z * ${2 * w}u + id.y * 2u) * ${n}u + id.x;
  let p = a[at]; let q = a[at + ${n}u]; let r = a[at + ${w * n}u]; let s = a[at + ${(w + 1) * n}u];
  y[(row * ${ow}u + id.y) * ${n}u + id.x] = ${part.put((g) => `max(max(${part.of("p", g)}, ${part.of("q", g)}), max(${part.of("r", g)}, ${part.of("s", g)}))`)};
}`;
}

/** Copies `c` groups of four numbers. */
export function copy(c: number): string {
  return `${storage(0, "a", FOUR, c)}
${storage(1, "y", FOUR, c, "read_write")}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < ${c}u) { y[id.x] = a[id.x]; } }`;
}

/** The two cells of an axis around an output cell, as ONNX's `half_pixel` resize picks them, or with `corners` its `align_corners`. */
const cells = (name: string, at: string, from: number, to: number, corners = false) =>
  `let ${name}s = clamp(${corners ? `f32(${at}) * ${(from - 1) / Math.max(to - 1, 1)}` : `(f32(${at}) + 0.5) * ${from / to} - 0.5`}, 0.0, ${from - 1}.0); let ${name}0 = u32(${name}s); let ${name}1 = min(${name}0 + 1u, ${from - 1}u); let ${name}f = ${name}s - f32(${name}0);`;

/** Bilinear resize; with `rows`, so many rows of the result as a strip. `corners`: the outermost pixels stay in their places. */
export function resize(w: number, h: number, c: number, ow: number, oh: number, rows?: number, corners = false): string {
  const part = lot(c);
  const n = c / part.size;
  return `${CONVERT}
${storage(0, "a", part.type, padded(w * h) * n)}
${storage(1, "y", part.type, padded(ow * (rows ?? oh)) * n, "read_write")}
${rows ? STRIP(2) : "const strip = vec4u();"}
@compute @workgroup_size(8, 4, 2) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${n}u || id.y >= ${ow}u || id.z >= ${rows ?? oh}u) { return; }
  ${cells("x", "id.y", w, ow, corners)} ${cells("y", "(strip.x + id.z)", h, oh, corners)}
  let fx = f16(xf); let fy = f16(yf); let top = y0 * ${w}u; let low = y1 * ${w}u;
  let p = a[(top + x0) * ${n}u + id.x]; let q = a[(top + x1) * ${n}u + id.x]; let r = a[(low + x0) * ${n}u + id.x]; let s = a[(low + x1) * ${n}u + id.x];
  y[(id.z * ${ow}u + id.y) * ${n}u + id.x] = ${part.put(
    (g) => `(${part.of("p", g)} * (1h - fx) + ${part.of("q", g)} * fx) * (1h - fy) + (${part.of("r", g)} * (1h - fx) + ${part.of("s", g)} * fx) * fy`
  )};
}`;
}

/**
 * The detector's last layer: one 32-bit logit per pixel, added to the enlarged logits of the stage
 * before. The map is a strip of `rows` rows, of which those from `strip.y` to `strip.z` count.
 */
export function logits(w: number, h: number, rows: number, c: number, fromW: number, fromH: number): string {
  return `${CONVERT}
${storage(0, "w", EIGHT, 2 * c)}
${storage(1, "a", FOUR, padded(w * rows) * c)}
${storage(2, "y", "f32", w * h, "read_write")}
${storage(3, "b", FOUR, 1)}
${storage(4, "r", FOUR, padded(fromW * fromH))}
${STRIP(5)}
fn before(x: u32, y: u32) -> f32 { return f32(half(r[y * ${fromW}u + x]).x); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = strip.x + id.y;
  if (id.x >= ${w}u || row < strip.y || row >= strip.z) { return; }
  ${cells("x", "id.x", fromW, w)} ${cells("y", "row", fromH, h)}
  let at = id.y * ${w}u + id.x; var s = half(b[0]);
  for (var i = 0u; i < ${c}u; i++) { s += block(w[2u * i], w[2u * i + 1u]) * half(a[at * ${c}u + i]); }
  y[row * ${w}u + id.x] = f32(s.x) + mix(mix(before(x0, y0), before(x1, y0), xf), mix(before(x0, y1), before(x1, y1), xf), yf);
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
export function winogradWeights(inputs: number, outputs: number, tile: Tile): string {
  const points = KERNEL_POINTS;
  const sum = (row: number[], name: (k: number) => string) =>
    row.flatMap((v, k) => (v === 0 ? [] : v === 1 ? [name(k)] : [`${num(v)} * ${name(k)}`])).join(" + ");
  const blocks = inputs * outputs;
  return `${CONVERT}
${storage(0, "w", EIGHT, blocks * 18)}
${storage(1, "y", EIGHT, blocks * 72, "read_write")}
fn wide(m: ${MAT}) -> mat4x4f { return mat4x4f(vec4f(m[0]), vec4f(m[1]), vec4f(m[2]), vec4f(m[3])); }
fn put(at: u32, m: mat4x4f) {
  let col = at / ${inputs}u; let j = at % ${inputs}u * 2u;
  y[${wovenAt("col", 2 * inputs, "j", wovenColumns(outputs, tile))}] = both(${VEC}(m[0]), ${VEC}(m[1])); y[${wovenAt("col", 2 * inputs, "j + 1u", wovenColumns(outputs, tile))}] = both(${VEC}(m[2]), ${VEC}(m[3]));
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
  let at = group.x * 64u + local;
  if (at >= ${blocks}u) { return; }
  ${lines(9, (k) => `let k${k} = wide(block(w[at * 18u + ${2 * k}u], w[at * 18u + ${2 * k + 1}u]));`, " ")}
  ${lines(18, (k) => `let r${k} = ${sum(points[Math.floor(k / 3)], (j) => `k${j * 3 + (k % 3)}`)};`)}
  ${lines(36, (k) => `put(${k * blocks}u + at, ${sum(points[k % 6], (j) => `r${Math.floor(k / 6) * 3 + j}`)});`)}
}`;
}

/** 6x6 pixels of each tile, after a ReLU if asked for, to 36 sums. `tiles`: room for tiles in the buffer. */
export function winogradIn(w: number, h: number, c: number, tiles: number, tile: Tile, relu = false): string {
  const across = Math.ceil(w / 4);
  const part = lot(c, together(tile));
  const n = c / part.size;
  return `${CONVERT}
${storage(0, "a", part.type, padded(w * h) * n)}
${storage(1, "y", part.type, 36 * tiles * n, "read_write")}
${STRIP(2)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let down = id.z + strip.x;
  if (c >= ${n}u || id.y >= ${across}u || down >= ${Math.ceil(h / 4)}u) { return; }
  ${part.each((g) => lines(36, (k) => `var d${g}_${k}: ${VEC};`, " "))}
  ${lines(6, (i) => `let x${i} = id.y * 4u + ${i}u - 1u; let in${i} = x${i} < ${w}u; let c${i} = min(x${i}, ${w - 1}u) * ${n}u + c;`)}
  ${lines(
    6,
    (j) => `{
    let row = down * 4u + ${j}u - 1u; let inside = row < ${h}u; let first = min(row, ${h - 1}u) * ${w * n}u;
    ${lines(6, (i) => `let q${i} = select(${part.type}(), a[first + c${i}], inside && in${i});`, " ")}
    ${part.each((g) => `{ ${toPoints(range(6).map((i) => (relu ? `max(${part.of(`q${i}`, g)}, ${VEC}())` : part.of(`q${i}`, g))), range(6).map((i) => `d${g}_${j * 6 + i}`))} }`)}
  }`
  )}
  let at = (id.z * ${across}u + id.y) * ${n}u + c;
  ${lines(
    6,
    (i) => `{
    ${part.each((g) => `${lines(6, (j) => `var q${g}_${j}: ${VEC};`, " ")}
    { ${toPoints(range(6).map((j) => `d${g}_${j * 6 + i}`), range(6).map((j) => `q${g}_${j}`))} }`)}
    ${lines(6, (j) => `y[${(j * 6 + i) * tiles * n}u + at] = ${part.put((g) => `q${g}_${j}`)};`, " ")}
  }`
  )}
}`;
}

/** 36 results of each tile to 4x4 pixels, with bias and, unless told otherwise, ReLU. `plus`: maps of the same size that are added. */
export function winogradOut(w: number, h: number, c: number, tiles: number, tile: Tile, relu = true, plus = 0): string {
  const across = Math.ceil(w / 4);
  const part = lot(c, together(tile));
  const n = c / part.size;
  const made = (g: number, j: number) => {
    const v = [`q${g}_${j}`, `b${g}`, ...range(plus).map((k) => part.of(`v${k}`, g))].join(" + ");
    return relu ? `max(${v}, ${VEC}())` : v;
  };
  return `${CONVERT}
${storage(0, "a", part.type, 36 * tiles * n)}
${storage(1, "y", part.type, padded(w * h) * n, "read_write")}
${STRIP(2)}
${storage(3, "b", FOUR, c)}
${lines(plus, (i) => storage(4 + i, `r${i}`, part.type, padded(w * h) * n), "\n")}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let down = id.z + strip.x;
  if (c >= ${n}u || id.y >= ${across}u || down >= ${Math.ceil(h / 4)}u) { return; }
  let at = (id.z * ${across}u + id.y) * ${n}u + c;
  ${part.each((g) => `let b${g} = half(b[c * ${part.size}u + ${g}u]); ${lines(24, (k) => `var d${g}_${k}: ${VEC};`, " ")}`)}
  ${lines(
    6,
    (j) => `{
    ${lines(6, (i) => `let p${i} = a[${(j * 6 + i) * tiles * n}u + at];`, " ")}
    ${part.each((g) => `{ ${toPixels(range(6).map((i) => part.of(`p${i}`, g)), range(4).map((i) => `d${g}_${j * 4 + i}`))} }`)}
  }`
  )}
  let x = id.y * 4u; let y0 = down * 4u;
  ${lines(
    4,
    (i) => `if (x + ${i}u < ${w}u) {
    ${part.each((g) => `${lines(4, (j) => `var q${g}_${j}: ${VEC};`, " ")}
    { ${toPixels(range(6).map((j) => `d${g}_${j * 4 + i}`), range(4).map((j) => `q${g}_${j}`))} }`)}
    ${lines(4, (j) => `if (y0 + ${j}u < ${h}u) { let to = ((y0 + ${j}u) * ${w}u + x + ${i}u) * ${n}u + c; ${lines(plus, (k) => `let v${k} = r${k}[to];`, " ")} y[to] = ${part.put((g) => made(g, j))}; }`)}
  }`
  )}
}`;
}

/** The photo, resized to a grid of `gw` x `gh` patches of 14 x 14 pixels, as a row of numbers for each patch: channel, row, column. */
export function patches(w: number, h: number, gw: number, gh: number): string {
  return `${CONVERT}
${storage(0, "a", "u32", w * h)}
${storage(1, "y", FOUR, padded(gw * gh) * 147, "read_write")}
fn pixel(x: u32, y: u32) -> vec3f { return unpack4x8unorm(a[y * ${w}u + x]).rgb; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 147u || id.y >= ${gw * gh}u) { return; }
  var v = vec4f();
  for (var k = 0u; k < 4u; k++) {
    let n = id.x * 4u + k; let cell = n % 196u;
    ${cells("x", `(id.y % ${gw}u) * 14u + cell % 14u`, w, 14 * gw)} ${cells("y", `(id.y / ${gw}u) * 14u + cell / 14u`, h, 14 * gh)}
    v[k] = mix(mix(pixel(x0, y0), pixel(x1, y0), xf), mix(pixel(x0, y1), pixel(x1, y1), xf), yf)[n / 196u];
  }
  y[id.y * 147u + id.x] = bits(${VEC}(v));
}`;
}

/** The descriptors at the keypoints: weighted cells of three maps, two of them through the matrix that the network applies to the whole map. `taps` holds cell and weight of every tap of a keypoint, then the summed weight of each keypoint. */
export function sample(most: number, dims: number, maps: { cells: number; c: number; taps: number }[]): string {
  const [coarse, middle, fine] = maps;
  const all = maps.reduce((n, m) => n + m.taps, 0);
  const read = (name: string, { c, taps }: { c: number; taps: number }, at: number) => `var ${name}: array<vec4f, ${c}>;
  for (var t = 0u; t < ${taps}u; t++) {
    let tap = taps[id.x * ${all}u + ${at}u + t]; let first = tap.x * ${c / 2}u; let f = bitcast<f32>(tap.y);
    for (var i = 0u; i < ${c / 2}u; i++) { let v = ${name}s[first + i]; ${name}[2u * i] += vec4f(half(v.xy)) * f; ${name}[2u * i + 1u] += vec4f(half(v.zw)) * f; }
  }`;
  return `${CONVERT}
${storage(0, "coarses", EIGHT, (padded(coarse.cells) * coarse.c) / 2)}
${storage(1, "middles", EIGHT, (padded(middle.cells) * middle.c) / 2)}
${storage(2, "fines", EIGHT, (padded(fine.cells) * fine.c) / 2)}
${storage(3, "wm", EIGHT, 2 * dims * middle.c)}
${storage(4, "wf", EIGHT, 2 * dims * fine.c)}
${storage(5, "b", FOUR, dims)}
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
    var v = coarse[d] + vec4f(half(b[d])) * inside;
    for (var i = 0u; i < ${middle.c}u; i++) { let m = 2u * (d * ${middle.c}u + i); v += wide(block(wm[m], wm[m + 1u])) * middle[i]; }
    for (var i = 0u; i < ${fine.c}u; i++) { let m = 2u * (d * ${fine.c}u + i); v += wide(block(wf[m], wf[m + 1u])) * fine[i]; }
    y[id.x * ${dims}u + d] = v;
  }
}`;
}

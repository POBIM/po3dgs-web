// SPDX-License-Identifier: Apache-2.0
// The layers are those of Depth Anything 3 (ByteDance, Apache-2.0): model/dinov2 and model/dualdpt.py.
/** WGSL for what Depth Anything 3 has beside the layers of `../loma`. Numbers lie in the buffers as described there. */
import { CONVERT, EIGHT, FOUR, padded, SET, tokenAt, type Tile } from "../loma/shaders";

const VEC = "vec4<f16>";

/** How the tokens of the photos lie below each other: `row` rows for each, of which the first `count` are used. The class token comes first. */
export interface Rows {
  photos: number;
  row: number;
  count: number;
  /** Patches of a photo along each side. */
  w: number;
  h: number;
}

/** The position embedding of the network, 37 x 37 patches, enlarged to the photo's patches the way DINOv2 does it. */
export const position = (groups: number, w: number, h: number, side = 37) => `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<${FOUR}, ${side * side * groups}>;
@group(0) @binding(1) var<storage, read_write> y: array<${FOUR}, ${padded(w * h) * groups}>;
fn cubic(d: f32) -> f32 {
  if (d <= 1) { return ((1.25 * d - 2.25) * d) * d + 1; }
  if (d < 2) { return ((-0.75 * d + 3.75) * d - 6) * d + 3; }
  return 0;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${groups}u || id.y >= ${w * h}u) { return; }
  let at = (vec2f(f32(id.y % ${w}u), f32(id.y / ${w}u)) + 0.5) * ${side}.0 / (vec2f(${w}, ${h}) + 0.1) - 0.5;
  let cell = floor(at); var sum = vec4f();
  for (var j = -1; j < 3; j++) {
    for (var i = -1; i < 3; i++) {
      let near = clamp(vec2i(cell) + vec2i(i, j), vec2i(0), vec2i(${side - 1}));
      let d = abs(at - cell - vec2f(f32(i), f32(j)));
      sum += cubic(d.x) * cubic(d.y) * vec4f(half(a[u32(near.y * ${side} + near.x) * ${groups}u + id.x]));
    }
  }
  y[id.y * ${groups}u + id.x] = bits(${VEC}(sum));
}`;

/** Numbers of a head that turn together with one row or column number: 32, in four groups of cosines and four of sines. */
export const TURN_GROUPS = 8;

/**
 * Norms the queries and keys of every head, and turns them by the place of their patch: half of the
 * numbers by its row, half by its column. With `alike`, all patches turn as if they were at one place.
 */
export const turnHeads = ({ photos, row, count, w, h }: Rows, room: number, heads: number, alike: boolean, tile: Tile) => `${CONVERT}
@group(0) @binding(0) var<storage, read> norms: array<${FOUR}, ${4 * SET}>;
@group(0) @binding(1) var<storage, read> turns: array<${FOUR}, ${(Math.max(w, h) + 1) * TURN_GROUPS}>;
@group(0) @binding(2) var<storage, read_write> qk: array<${EIGHT}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${photos * row}u) { return; }
  let start = id.y * ${(room * SET) / 2}u; let kind = select(0u, ${2 * SET}u, id.y >= ${heads}u);
  var v: array<vec4f, ${SET}>; var sum = vec4f(); var squares = 0f;
  for (var g = 0u; g < ${SET / 2}u; g++) {
    let pair = qk[start + ${tokenAt("id.x", "g", tile)}]; let a = vec4f(half(pair.xy)); let b = vec4f(half(pair.zw));
    v[2u * g] = a; v[2u * g + 1u] = b; sum += a + b; squares += dot(a, a) + dot(b, b);
  }
  let mean = dot(sum, vec4f(1)) / ${4 * SET}; let f = inverseSqrt(squares / ${4 * SET} - mean * mean + 1e-5);
  for (var g = 0u; g < ${SET}u; g++) { v[g] = (v[g] - mean) * f * vec4f(half(norms[kind + g])) + vec4f(half(norms[kind + ${SET}u + g])); }
  let token = id.x % ${row}u; var place = vec2u();
  if (token > 0u && token < ${count}u) { place = ${alike ? "vec2u(1)" : `vec2u((token - 1u) / ${w}u, (token - 1u) % ${w}u) + 1u`}; }
  for (var side = 0u; side < 2u; side++) {
    let turn = place[side] * ${TURN_GROUPS}u;
    for (var g = 0u; g < ${SET / 4}u; g++) {
      let one = side * ${SET / 2}u + g; let two = one + ${SET / 4}u; let a = v[one]; let b = v[two];
      let c = vec4f(half(turns[turn + g])); let s = vec4f(half(turns[turn + ${TURN_GROUPS / 2}u + g]));
      v[one] = a * c - b * s; v[two] = b * c + a * s;
    }
  }
  for (var g = 0u; g < ${SET / 2}u; g++) { qk[start + ${tokenAt("id.x", "g", tile)}] = both(${VEC}(v[2u * g]), ${VEC}(v[2u * g + 1u])); }
}`;

/** Fills the rows that no photo uses with zeros. */
export const blank = ({ photos, row, count }: Rows, groups: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read_write> y: array<${EIGHT}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${photos * row}u || id.x % ${row}u < ${count}u) { return; }
  for (var i = 0u; i < ${groups / 2}u; i++) { y[id.x * ${groups / 2}u + i] = ${EIGHT}(); }
}`;

/** Copies rows of `groups` vectors. */
export const keep = (rows: number, groups: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<${EIGHT}>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${rows}u) { return; }
  for (var at = id.x * ${groups / 2}u; at < (id.x + 1u) * ${groups / 2}u; at++) { y[at] = a[at]; }
}`;

/**
 * What the depth is made of: the tokens before a layer that looks at all photos beside those after it,
 * these normed; then a norm over both. `norms` holds scale and shift of the one, then of the other.
 */
export const join = (rows: number, groups: number) => {
  const wide = groups / 2; // times eight numbers
  const loop = (body: string) => `for (var i = 0u; i < ${wide}u; i++) { ${body} }`;
  const normed = (part: string, g: string) => `((vec4f(half(${part})) - mean) * f * vec4f(half(norms[${g}])) + vec4f(half(norms[${groups}u + ${g}])))`;
  const all = (value: string, g: string) => `${VEC}((${value} - mid) * k * vec4f(half(norms[${2 * groups}u + ${g}])) + vec4f(half(norms[${4 * groups}u + ${g}])))`;
  return `${CONVERT}
@group(0) @binding(0) var<storage, read> before: array<${EIGHT}>;
@group(0) @binding(1) var<storage, read> after: array<${EIGHT}>;
@group(0) @binding(2) var<storage, read> norms: array<${FOUR}, ${6 * groups}>;
@group(0) @binding(3) var<storage, read_write> y: array<${EIGHT}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${rows}u) { return; }
  let at = id.x * ${wide}u; var sum = vec4f(); var squares = 0f; let one = vec4f(1);
  ${loop("let v = after[at + i]; let a = vec4f(half(v.xy)); let b = vec4f(half(v.zw)); sum += a + b; squares += dot(a, a) + dot(b, b);")}
  let mean = dot(sum, one) / ${4 * groups}; let f = inverseSqrt(squares / ${4 * groups} - mean * mean + 1e-6);
  sum = vec4f(); squares = 0;
  ${loop(`let u = before[at + i]; let v = after[at + i]; let a = vec4f(half(u.xy)); let b = vec4f(half(u.zw));
    let c = ${normed("v.xy", "2u * i")}; let d = ${normed("v.zw", "2u * i + 1u")}; sum += a + b + c + d; squares += dot(a, a) + dot(b, b) + dot(c, c) + dot(d, d);`)}
  let mid = dot(sum, one) / ${8 * groups}; let k = inverseSqrt(squares / ${8 * groups} - mid * mid + 1e-5); let to = 2u * at;
  ${loop(`let u = before[at + i]; let v = after[at + i];
    y[to + i] = both(${all("vec4f(half(u.xy))", "2u * i")}, ${all("vec4f(half(u.zw))", "2u * i + 1u")});
    y[to + ${wide}u + i] = both(${all(normed("v.xy", "2u * i"), `${groups}u + 2u * i`)}, ${all(normed("v.zw", "2u * i + 1u"), `${groups}u + 2u * i + 1u`)});`)}
}`;
};

/** Adds to every pixel waves that tell its place: those of its column to the first half of the channels, those of its row to the rest. */
export const place = (w: number, h: number, c: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> waves: array<${EIGHT}, ${((w + h) * c) / 4}>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}, ${(padded(w * h) * c) / 2}>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c / 2}u || id.y >= ${w}u || id.z >= ${h}u) { return; }
  let wave = waves[select(id.y * ${c / 4}u + id.x, (${w}u + id.z) * ${c / 4}u + id.x - ${c / 4}u, id.x >= ${c / 4}u)];
  let at = (id.z * ${w}u + id.y) * ${c / 2}u + id.x; let v = y[at];
  y[at] = both(half(v.xy) + half(wave.xy), half(v.zw) + half(wave.zw));
}`;

/** Lays out patches of `side` x `side` pixels, each patch in one row, as a map of `c` groups of channels. */
export const spread = (w: number, h: number, c: number, side: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<${EIGHT}, ${(padded(w * h) * side * side * c) / 2}>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}, ${(padded(w * h * side * side) * c) / 2}>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c / 2}u || id.y >= ${w * side}u || id.z >= ${h * side}u) { return; }
  let patch_ = id.z / ${side}u * ${w}u + id.y / ${side}u; let pixel = id.z % ${side}u * ${side}u + id.y % ${side}u;
  y[(id.z * ${w * side}u + id.y) * ${c / 2}u + id.x] = a[(patch_ * ${side * side}u + pixel) * ${c / 2}u + id.x];
}`;

/** For every second pixel of every second row, the 3 x 3 pixels around it side by side; nothing lies outside the map. */
export const gather = (w: number, h: number, c: number) => {
  const [ow, oh] = [Math.ceil(w / 2), Math.ceil(h / 2)];
  return `${CONVERT}
@group(0) @binding(0) var<storage, read> a: array<${EIGHT}, ${(padded(w * h) * c) / 2}>;
@group(0) @binding(1) var<storage, read_write> y: array<${EIGHT}, ${(padded(ow * oh) * 9 * c) / 2}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${c / 2}u || id.y >= ${ow * oh}u) { return; }
  let middle = 2u * vec2u(id.y % ${ow}u, id.y / ${ow}u);
  for (var k = 0u; k < 9u; k++) {
    let near = middle + vec2u(k % 3u, k / 3u) - 1u; var v = ${EIGHT}();
    if (near.x < ${w}u && near.y < ${h}u) { v = a[(near.y * ${w}u + near.x) * ${c / 2}u + id.x]; }
    y[(id.y * 9u + k) * ${c / 2}u + id.x] = v;
  }
}`;
};

/** The last layer, in 32 bits: the depth of every pixel, and how sure the network is of it, from 1 up. */
export const values = (w: number, h: number, c: number) => `${CONVERT}
@group(0) @binding(0) var<storage, read> w: array<${EIGHT}, ${2 * c}>;
@group(0) @binding(1) var<storage, read> b: array<${FOUR}, 1>;
@group(0) @binding(2) var<storage, read> a: array<${FOUR}, ${padded(w * h) * c}>;
@group(0) @binding(3) var<storage, read_write> y: array<vec2f, ${w * h}>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${w}u || id.y >= ${h}u) { return; }
  let at = id.y * ${w}u + id.x; var s = vec4f(half(b[0]));
  for (var i = 0u; i < ${c}u; i++) {
    let m = block(w[2u * i], w[2u * i + 1u]); let v = vec4f(half(a[at * ${c}u + i]));
    s += vec4f(m[0]) * v.x + vec4f(m[1]) * v.y + vec4f(m[2]) * v.z + vec4f(m[3]) * v.w;
  }
  y[at] = vec2f(exp(s.x), exp(s.y) + 1);
}`;

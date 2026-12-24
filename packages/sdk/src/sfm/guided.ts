// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (shaders/guided_loma.wgsl, src/guided.rs: matches_impl, src/loma.rs:
// dense_tiled_pairs for where a feature is expected).
/// <reference types="@webgpu/types" />

const DESCRIPTOR = 256;
/** Pairs in one submission at most; slow GPUs get fewer, so that no submission blocks the screen. */
const BATCH = 8;
/** Matches of a pair that predict where its features went, at most. */
const ANCHORS = 4096;
const FAST_MS = 100;
/** Photos kept on the GPU. Most pairs are neighbours in time. */
const RESIDENT = 96;

/** A photo's features as the GPU compares them. */
export interface GuidedPhoto {
  /** x, y, z, 0 per feature: the unit-length viewing direction. */
  rays: Float32Array<ArrayBuffer>;
  /** From `packDescriptors`. */
  descriptors: Int8Array<ArrayBuffer>;
}

/**
 * Descriptors scaled to unit length, one byte a value in steps of 1/254. No value of a unit
 * vector with 256 entries comes near the limit of 0.5 in practice.
 */
export function packDescriptors(descriptors: Float32Array): Int8Array<ArrayBuffer> {
  const packed = new Int8Array(descriptors.length);
  for (let at = 0; at < descriptors.length; at += DESCRIPTOR) {
    let sum = 0;
    for (let i = at; i < at + DESCRIPTOR; i++) sum += descriptors[i] * descriptors[i];
    const scale = sum > 0 ? 254 / Math.sqrt(sum) : 0;
    for (let i = at; i < at + DESCRIPTOR; i++) {
      // Rounded as a positive number, which is several times as fast as Math.round on some processors.
      const value = ((descriptors[i] * scale + 256.5) | 0) - 256;
      packed[i] = value > 127 ? 127 : value < -127 ? -127 : value;
    }
  }
  return packed;
}

/** Features of a photo that lie next to each other and are left out together. */
const RUN = 16;

/**
 * The viewing directions of a photo in runs of neighbours: x, y, z and the number that the feature
 * had before. `balls` holds a cap for every run that all of its directions lie in: the direction of
 * its middle and the sine of its radius, or 2 where a run is not small.
 */
export function arrange(rays: Float32Array): { rays: Float32Array<ArrayBuffer>; balls: Float32Array<ArrayBuffer> } {
  const count = rays.length / 4;
  const order = Uint32Array.from({ length: count }, (_, i) => i);
  const along = new Float32Array(count);
  // Halves the features where they spread most, until a run is left.
  const halve = (from: number, to: number) => {
    if (to - from <= RUN) return;
    let widest = 0;
    let width = -1;
    for (let axis = 0; axis < 3; axis++) {
      let [low, high] = [Infinity, -Infinity];
      for (let k = from; k < to; k++) {
        const at = rays[4 * order[k] + axis];
        if (at < low) low = at;
        if (at > high) high = at;
      }
      if (high - low > width) [widest, width] = [axis, high - low];
    }
    for (let k = from; k < to; k++) along[order[k]] = rays[4 * order[k] + widest];
    const middle = from + RUN * Math.ceil((to - from) / RUN / 2);
    // Everything before the middle becomes smaller than what follows it.
    for (let [low, high] = [from, to - 1]; low < high; ) {
      const pivot = along[order[(low + high) >> 1]];
      let [i, j] = [low, high];
      while (i <= j) {
        while (along[order[i]] < pivot) i++;
        while (along[order[j]] > pivot) j--;
        if (i <= j) {
          const swap = order[i];
          order[i++] = order[j];
          order[j--] = swap;
        }
      }
      if (middle <= j) high = j;
      else if (middle >= i) low = i;
      else break;
    }
    halve(from, middle);
    halve(middle, to);
  };
  halve(0, count);
  const sorted = new Float32Array(rays.length);
  order.forEach((i, at) => {
    for (let axis = 0; axis < 3; axis++) sorted[4 * at + axis] = rays[4 * i + axis];
    sorted[4 * at + 3] = i;
  });
  const balls = new Float32Array(4 * Math.ceil(count / RUN));
  for (let k = 0; k < balls.length; k += 4) {
    const [from, to] = [4 * RUN * (k / 4), Math.min(rays.length, 4 * RUN * (k / 4 + 1))];
    let [x, y, z] = [0, 0, 0];
    for (let i = from; i < to; i += 4) [x, y, z] = [x + sorted[i], y + sorted[i + 1], z + sorted[i + 2]];
    const size = Math.hypot(x, y, z);
    let nearest = size > 1e-6 ? 1 : -1;
    for (let i = from; i < to; i += 4) nearest = Math.min(nearest, (x * sorted[i] + y * sorted[i + 1] + z * sorted[i + 2]) / size);
    // A little more than the radius, for what rounding does to it here and in the shader.
    const radius = Math.acos(Math.max(-1, Math.min(1, nearest))) + 1e-3;
    balls.set([x / size, y / size, z / size, radius < 1 ? Math.sin(radius) : 2], k);
  }
  return { rays: sorted, balls };
}

// One workgroup per feature of photo a. Its 64 lanes share the runs of features of photo b, list
// those that come near the epipolar line, share what is in them, and merge their best two.
// `reverse` collects the best partner of every feature of b meanwhile.
//
// With NEAR only the features around the expected place count, and then less is asked of the match:
// there is little left to mix it up with.
//
// The limits are tuned for the descriptors of LoMa-B, on a hotel lobby (199 photos) and a yard (30).
// With them the share of wrong matches, counted by turning one photo off its epipolar lines, is about
// what the desktop's limits let through with LoMa B128, and so is the number of points.
const SHADER = /* wgsl */ `
override NEAR = false;
override WIDE = false; // a fisheye lens: places are angles from its axis, as they lie in the photo
override FARTHEST = 0.25; // squared distance of two descriptors; cosine 0.875
override RATIO = 0.9; // of the squared distances of the best and the second
override RUNS = 1024; // of a photo, at most

struct Pair { e: array<vec4f, 3>, r: array<vec4f, 3>, t: vec4f, center: vec4f, count: vec4u }
@group(0) @binding(0) var<uniform> pair: Pair;
@group(0) @binding(1) var<storage, read> rays_a: array<vec4f>;
@group(0) @binding(2) var<storage, read> rays_b: array<vec4f>;
@group(0) @binding(3) var<storage, read> words_a: array<vec4u>;
@group(0) @binding(4) var<storage, read> words_b: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> forward: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> reverse: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> expected: array<vec2f>;
@group(0) @binding(8) var<storage, read> anchors: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> places: array<vec2f>;
@group(0) @binding(10) var<storage, read> balls_b: array<vec4f>;

const RUN = ${RUN}u;
const EPIPOLAR = 6.853876e-6; // sin^2 0.15 deg: distance from the epipolar line
const PARALLAX = 3.046171e-6; // sin^2 0.1 deg: least angle between the two rays
const MISS = 2.741532e-5; // sin^2 0.3 deg: ray to the point between both rays
const SLACK = vec2f(0.99999657, 0.00261799); // cosine and sine of the 0.15 deg
const FAR = 1e30;

var<workgroup> found: array<vec4f, 64>; // best, second, index of the best + 1
var<workgroup> runs: array<u32, RUNS>;
var<workgroup> listed: atomic<u32>;
var<workgroup> picked: array<u32, 256>;
var<workgroup> chosen: atomic<u32>;

/** Where a viewing direction meets the photo, and back for a fisheye lens. */
fn place(ray: vec3f) -> vec2f {
  if (!WIDE) { return ray.xy / ray.z; }
  let side = length(ray.xy);
  return ray.xy * select(1.0, atan2(side, ray.z) / side, side > 1e-6);
}
fn direction(at: vec2f) -> vec3f {
  let angle = length(at);
  return vec3f(at * select(1.0, sin(angle) / angle, angle > 1e-6), cos(angle));
}

fn near(p: vec3f, ray: vec3f) -> bool {
  let off = cross(p, ray);
  return dot(p, ray) > 0.0 && dot(off, off) <= MISS * dot(p, p);
}

/** Both rays pass close to one point in front of both cameras. */
fn meets(a: vec3f, b: vec3f) -> bool {
  let turned = pair.r[0].xyz * b.x + pair.r[1].xyz * b.y + pair.r[2].xyz * b.z;
  let side = cross(a, turned);
  let sine = dot(side, side);
  if (sine < PARALLAX) { return false; }
  let cosine = dot(a, turned);
  let c = pair.center.xyz;
  let depth_a = (dot(a, c) - cosine * dot(turned, c)) / sine;
  let depth_b = (cosine * dot(a, c) - dot(turned, c)) / sine;
  if (depth_a <= 0.0 || depth_b <= 0.0) { return false; }
  let p = 0.5 * (depth_a * a + c + depth_b * turned);
  let q = vec3f(dot(pair.r[0].xyz, p), dot(pair.r[1].xyz, p), dot(pair.r[2].xyz, p)) + pair.t.xyz;
  return near(p, a) && near(q, b);
}

fn distance_of(i: u32, j: u32) -> f32 {
  var sum = 0.0;
  for (var k = 0u; k < 16u; k++) {
    let a = words_a[i * 16u + k];
    let b = words_b[j * 16u + k];
    for (var w = 0u; w < 4u; w++) {
      let d = unpack4x8snorm(a[w]) - unpack4x8snorm(b[w]);
      sum += dot(d, d);
    }
  }
  return 0.25 * sum; // a byte of 127 stands for 0.5
}

var<private> best = FAR;
var<private> second = FAR;
var<private> index = 0u;

fn compare(i: u32, j: u32) {
  let d = distance_of(i, j);
  if (d < best) { second = best; best = d; index = j + 1u; } else if (d < second) { second = d; }
  // Larger is nearer: 17 bits of distance above 15 bits of index.
  if (d <= FARTHEST) { atomicMax(&reverse[j], ((131071u - u32(d / FARTHEST * 131070.0)) << 15u) | (32767u - i)); }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let i = group.x;
  let ray = rays_a[i].xyz;
  let own = u32(rays_a[i].w);
  let line = vec3f(dot(pair.e[0].xyz, ray), dot(pair.e[1].xyz, ray), dot(pair.e[2].xyz, ray));
  let gate = EPIPOLAR * dot(line, line);
  let goal = expected[i];
  let radius = pair.e[0].w;
  let goal_ray = select(normalize(vec3f(goal, 1.0)), direction(goal), WIDE);
  let steep = length(line);
  // Angles only shrink from the plane of a photo to its viewing directions, so radius is enough.
  let reach = vec2f(cos(radius), sin(radius));
  for (var k = lane; k < arrayLength(&balls_b); k += 64u) {
    let ball = balls_b[k];
    let cosine = sqrt(max(0.0, 1.0 - ball.w * ball.w));
    if (ball.w <= 1.0) {
      if (abs(dot(line, ball.xyz)) > steep * dot(vec2f(ball.w, cosine), SLACK)) { continue; }
      if (NEAR && dot(goal_ray, ball.xyz) < dot(vec2f(cosine, -ball.w), reach)) { continue; }
    }
    runs[atomicAdd(&listed, 1u)] = k;
  }
  workgroupBarrier();
  let features = atomicLoad(&listed) * RUN;
  for (var k = lane; k < features; k += 64u) {
    let at = runs[k / RUN] * RUN + k % RUN;
    if (at >= pair.count.y) { continue; }
    let other = rays_b[at].xyz;
    if (NEAR && WIDE) {
      let off = other - goal_ray;
      if (dot(off, off) > radius * radius) { continue; }
    } else if (NEAR) {
      let off = other.xy - goal * other.z;
      if (dot(off, off) > radius * radius * other.z * other.z) { continue; }
    }
    let miss = dot(line, other);
    if (miss * miss > gate) { continue; }
    let back = pair.e[0].xyz * other.x + pair.e[1].xyz * other.y + pair.e[2].xyz * other.z;
    if (miss * miss > EPIPOLAR * dot(back, back) || (!NEAR && !meets(ray, other))) { continue; }
    let place = atomicAdd(&chosen, 1u);
    if (place < 256u) { picked[place] = u32(rays_b[at].w); } else { compare(own, u32(rays_b[at].w)); }
  }
  workgroupBarrier();
  let last = min(atomicLoad(&chosen), 256u);
  for (var k = lane; k < last; k += 64u) { compare(own, picked[k]); }
  found[lane] = vec4f(best, second, f32(index), 0.0);
  workgroupBarrier();
  if (lane != 0u) { return; }
  for (var k = 1u; k < 64u; k++) {
    let other = found[k];
    if (other.x < best) { second = min(best, other.y); best = other.x; index = u32(other.z); } else { second = min(second, other.x); }
  }
  let good = index > 0u && (NEAR || second < FAR) && best <= FARTHEST && best < RATIO * second;
  forward[own] = select(vec2u(0u), vec2u(index, bitcast<u32>(best)), good);
}

fn middle(values: array<f32, 6>) -> f32 {
  var sorted = values;
  for (var i = 1u; i < 6u; i++) {
    for (var k = i; k > 0u && sorted[k - 1u] > sorted[k]; k--) {
      let swap = sorted[k];
      sorted[k] = sorted[k - 1u];
      sorted[k - 1u] = swap;
    }
  }
  return 0.5 * (sorted[2] + sorted[3]);
}

/** Where a feature of a is expected in b: moved like the six verified matches next to it. */
@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= pair.count.x) { return; }
  let here = place(rays_a[id.x].xyz);
  var away = array<f32, 6>(FAR, FAR, FAR, FAR, FAR, FAR);
  var x: array<f32, 6>;
  var y: array<f32, 6>;
  for (var j = 0u; j < pair.count.z; j++) {
    let anchor = anchors[j];
    let off = anchor.xy - here;
    let d = dot(off, off);
    if (d >= away[5]) { continue; }
    var k = 5u;
    for (; k > 0u && away[k - 1u] > d; k--) {
      away[k] = away[k - 1u];
      x[k] = x[k - 1u];
      y[k] = y[k - 1u];
    }
    away[k] = d;
    x[k] = anchor.z - anchor.x;
    y[k] = anchor.w - anchor.y;
  }
  places[id.x] = here + vec2f(middle(x), middle(y));
}`;

interface Resident {
  count: number;
  rays: GPUBuffer;
  balls: GPUBuffer;
  words: GPUBuffer;
}

/** Buffers of one submission; two take turns, so that the GPU does not wait for this thread. */
class Lane {
  busy: Promise<void> = Promise.resolve();
  readonly slots: Record<"pair" | "forward" | "reverse" | "anchors" | "places", GPUBuffer>[];
  readonly results: GPUBuffer;

  constructor(device: GPUDevice, features: number) {
    const { COPY_DST, COPY_SRC, MAP_READ, STORAGE, UNIFORM } = GPUBufferUsage;
    this.slots = Array.from({ length: BATCH }, () => ({
      pair: device.createBuffer({ size: 36 * 4, usage: UNIFORM | COPY_DST }),
      forward: device.createBuffer({ size: features * 8, usage: STORAGE | COPY_SRC }),
      reverse: device.createBuffer({ size: features * 4, usage: STORAGE | COPY_SRC | COPY_DST }),
      anchors: device.createBuffer({ size: ANCHORS * 16, usage: STORAGE | COPY_DST }),
      places: device.createBuffer({ size: features * 8, usage: STORAGE }),
    }));
    this.results = device.createBuffer({ size: BATCH * features * 12, usage: MAP_READ | COPY_DST });
  }
}

/**
 * Matches pairs of photos whose cameras are known. Features belong together when they are each
 * other's nearest descriptors among those on their epipolar line, and clearly nearer than the
 * next. Pairs with anchors are matched twice: first only `near` the places that these predict.
 * `pairs` holds a0, b0, a1, b1, …; results come in any order.
 */
export async function matchWithCameras(
  pairs: Uint32Array,
  /** Asked for again whenever the GPU has let go of a photo. */
  photo: (index: number) => GuidedPhoto,
  /** Features of a photo. */
  count: (index: number) => number,
  /** 32 numbers from `PomapSession.completionGeometry`. */
  geometry: (a: number, b: number) => Float32Array,
  /** Verified matches from `PomapSession.completionAnchors`, or none. */
  anchors: (a: number, b: number) => Float32Array,
  onMatches: (a: number, b: number, matches: Uint32Array, distances: Float32Array, near: boolean) => void,
  /** What the photos are, unless they are from an ordinary camera. */
  lens?: "fisheye" | "panorama"
): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU found no usable GPU.");
  const device = await adapter.requestDevice();
  let failure: string | null = null;
  device.addEventListener("uncapturederror", (event) => {
    failure ??= event.error.message;
  });
  void device.lost.then(({ reason, message }) => {
    if (reason !== "destroyed") failure ??= message || "the GPU was lost";
  });

  try {
    let features = 0;
    for (const index of new Set(pairs)) features = Math.max(features, count(index));
    const module = device.createShaderModule({ code: SHADER });
    const pipeline = (entryPoint: string, constants: Record<string, number> = {}) =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint, constants } });
    const WIDE = Number(lens === "fisheye");
    const RUNS = Math.max(1, Math.ceil(features / RUN));
    const [line, near, predict] = await Promise.all([
      // Panoramas have no near matches to bring the rest, so more is let through: up to cosine 0.8.
      pipeline("main", { RUNS, ...(lens === "panorama" && { FARTHEST: 0.4 }) }),
      pipeline("main", { RUNS, NEAR: 1, WIDE, FARTHEST: 0.7, RATIO: 0.86 }), // cosine 0.65
      pipeline("predict", { WIDE }),
    ]);

    const residents = new Map<number, Resident>();
    const upload = (data: Float32Array<ArrayBuffer> | Int8Array<ArrayBuffer>) => {
      const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const resident = (index: number): Resident => {
      let found = residents.get(index);
      // Set again on every use, so that the map is in order of last use.
      if (found) residents.delete(index);
      else {
        const { rays, descriptors } = photo(index);
        const arranged = arrange(rays);
        found = { count: rays.length / 4, rays: upload(arranged.rays), balls: upload(arranged.balls), words: upload(descriptors) };
      }
      residents.set(index, found);
      return found;
    };
    const evict = () => {
      for (const [index, { rays, balls, words }] of residents) {
        if (residents.size <= RESIDENT) break;
        for (const buffer of [rays, balls, words]) buffer.destroy();
        residents.delete(index);
      }
    };

    const jobs: { a: number; b: number; anchors: Float32Array<ArrayBuffer> | null }[] = [];
    for (let k = 0; k < pairs.length; k += 2) {
      const [a, b] = [pairs[k], pairs[k + 1]];
      const known = new Float32Array(anchors(a, b)).subarray(0, 4 * ANCHORS);
      if (known.length > 0) jobs.push({ a, b, anchors: known });
      jobs.push({ a, b, anchors: null });
    }

    const lanes = [new Lane(device, features), new Lane(device, features)];

    /** Submits jobs `from` to `to` before it first waits. */
    const run = async (lane: Lane, from: number, to: number) => {
      const encoder = device.createCommandEncoder();
      const sent = jobs.slice(from, to).map(({ a, b, anchors }, k) => {
        const slot = lane.slots[k];
        const [pa, pb] = [resident(a), resident(b)];
        const [na, nb] = [pa.count, pb.count];
        device.queue.writeBuffer(slot.pair, 0, new Float32Array(geometry(a, b)));
        device.queue.writeBuffer(slot.pair, 128, new Uint32Array([na, nb, (anchors?.length ?? 0) / 4, 0]));
        const dispatch = (pipeline: GPUComputePipeline, groups: number, buffers: Record<number, GPUBuffer>) => {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          const entries = Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }));
          pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
          pass.dispatchWorkgroups(groups);
          pass.end();
        };
        if (anchors) {
          device.queue.writeBuffer(slot.anchors, 0, anchors);
          dispatch(predict, Math.ceil(na / 64), { 0: slot.pair, 1: pa.rays, 8: slot.anchors, 9: slot.places });
        }
        encoder.clearBuffer(slot.reverse);
        dispatch(anchors ? near : line, na, { ...[slot.pair, pa.rays, pb.rays, pa.words, pb.words, slot.forward, slot.reverse, slot.places], 10: pb.balls });
        const at = k * features * 12;
        encoder.copyBufferToBuffer(slot.forward, 0, lane.results, at, na * 8);
        encoder.copyBufferToBuffer(slot.reverse, 0, lane.results, at + features * 8, nb * 4);
        return { a, b, na, nb, at, near: anchors !== null };
      });
      device.queue.submit([encoder.finish()]);
      evict();
      await lane.results.mapAsync(GPUMapMode.READ, 0, sent.length * features * 12);
      if (failure) throw new Error(failure);
      const bytes = lane.results.getMappedRange(0, sent.length * features * 12);
      for (const { a, b, na, nb, at, near } of sent) {
        const forward = new Uint32Array(bytes, at, na * 2);
        const reverse = new Uint32Array(bytes, at + features * 8, nb);
        onMatches(a, b, ...mutual(forward, reverse), near);
      }
      lane.results.unmap();
    };

    let size = 1;
    for (let next = 0, turn = 0; next < jobs.length; turn++) {
      const lane = lanes[turn % lanes.length];
      await lane.busy;
      const [from, to] = [next, Math.min(next + size, jobs.length)];
      const started = performance.now();
      lane.busy = run(lane, from, to).then(() => {
        const ms = performance.now() - started;
        size = ms < FAST_MS ? Math.min(BATCH, size * 2) : ms > 4 * FAST_MS ? Math.max(1, size >> 1) : size;
      });
      lane.busy.catch(() => undefined);
      next = to;
    }
    await Promise.all(lanes.map((lane) => lane.busy));
  } catch (cause) {
    throw failure ? new Error(failure, { cause }) : cause;
  } finally {
    device.destroy();
  }
}

/** Pairs that chose each other, from the two buffers the shader fills. */
export function mutual(forward: Uint32Array, reverse: Uint32Array): [matches: Uint32Array, distances: Float32Array] {
  const distances = new Float32Array(forward.buffer, forward.byteOffset, forward.length);
  const matches: number[] = [];
  const kept: number[] = [];
  for (let i = 0; i < forward.length / 2; i++) {
    const j = forward[2 * i] - 1;
    if (j < 0 || 32767 - (reverse[j] & 32767) !== i) continue;
    matches.push(i, j);
    kept.push(distances[2 * i + 1]);
  }
  return [Uint32Array.from(matches), Float32Array.from(kept)];
}

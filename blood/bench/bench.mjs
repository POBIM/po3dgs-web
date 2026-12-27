// SPDX-License-Identifier: MIT
// Compares three SIFT modules in Node, one thread each: the one in the mapper, the one written in
// Blood, and the algorithm of the latter in Rust.
//
//   npm run build:wasm && node scripts/build-blood.mjs --twin
//   node blood/bench/bench.mjs [first.ppm second.ppm]
//
// Without two photos of the same thing (binary PPM) it draws a surface and looks at it twice. It
// fails when Blood's features or matches are not those of the mapper.
import { existsSync, readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { bloodSift } from "../../packages/sdk/src/sfm/sift-blood.ts";

const file = (path) => fileURLToPath(new URL(`../../${path}`, import.meta.url));
const MAPPER = "packages/sdk/pkg-pomap/pomap_wasm";
const LIMIT = 3000;
const RATIO = 0.8;
const ROUNDS = 12;

function readPpm(path) {
  const bytes = readFileSync(path);
  const [, width, height] = /^P6\s+(\d+)\s+(\d+)\s+255\s/.exec(bytes.toString("latin1", 0, 64)) ?? [];
  if (!width) throw new Error(`${path} is not a PPM file of the kind P6 without comments`);
  const rgb = bytes.subarray(bytes.length - width * height * 3);
  const rgba = new Uint8Array(width * height * 4).fill(255);
  for (let i = 0; i < width * height; i++) rgba.set(rgb.subarray(3 * i, 3 * i + 3), 4 * i);
  return { width: Number(width), height: Number(height), rgba };
}

/** Blotches of all sizes, seen from in front or a little turned, nearer and in other light. */
function draw(width, height, turned) {
  const hash = (x, y, z) => {
    let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 1274126177);
    h = Math.imul(h ^ (h >>> 13), 1103515245);
    return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32;
  };
  const noise = (x, y, z) => {
    const [i, j] = [Math.floor(x), Math.floor(y)];
    const [u, v] = [x - i, y - j].map((t) => t * t * (3 - 2 * t));
    return (hash(i, j, z) * (1 - u) + hash(i + 1, j, z) * u) * (1 - v) + (hash(i, j + 1, z) * (1 - u) + hash(i + 1, j + 1, z) * u) * v;
  };
  const rgba = new Uint8Array(width * height * 4).fill(255);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let [u, v] = [x, y];
      if (turned) {
        const [a, b] = [x - width / 2, y - height / 2];
        const w = 1 + 1e-4 * a;
        [u, v] = [width / 2 + (0.93 * a - 0.13 * b) / w + 20, height / 2 + (0.13 * a + 0.93 * b) / w - 9];
      }
      let light = 0;
      for (let size = 96, weight = 0.35, z = 0; size >= 3; size /= 2, weight *= 0.82, z++) light += weight * (noise(u / size, v / size, z) - 0.5);
      const value = 128 + 190 * light * (turned ? 0.9 : 1) + (turned ? 8 : 0);
      for (let c = 0; c < 3; c++) rgba[4 * (y * width + x) + c] = Math.max(0, Math.min(255, value + 12 * c - 12));
    }
  }
  return { width, height, rgba };
}

const median = (list) => list.toSorted((a, b) => a - b)[list.length >> 1];
const mib = (bytes) => (bytes / 2 ** 20).toFixed(0);
const kb = (bytes) => (bytes / 1000).toFixed(0);

const mapper = await import(file(`${MAPPER}.js`));
await mapper.default({ module_or_path: readFileSync(file(`${MAPPER}_bg.wasm`)) });
const engines = [
  {
    name: "Rust, in the mapper",
    path: file(`${MAPPER}_bg.wasm`),
    extract(rgba, width, height, limit) {
      const found = mapper.extractSift(rgba, width, height, limit);
      const result = { keypoints: found.keypoints(), scores: found.scores(), descriptors: found.descriptors(), rgb: found.rgb() };
      found.free();
      return result;
    },
    match: mapper.matchSift,
    memory: () => mapper.memoryBytes(),
  },
];
for (const [name, path] of [
  ["Blood", "apps/web-demo/public/blood/sift.wasm"],
  ["Rust, Blood's algorithm", "target/sift-twin/wasm32-unknown-unknown/release/sift_twin.wasm"],
]) {
  if (!existsSync(file(path))) {
    console.log(`${name}: not built`);
    continue;
  }
  const module = new WebAssembly.Module(readFileSync(file(path)));
  let memory;
  // The wrapper of the app keeps the memory to itself, so this looks at the instance it makes.
  const { Instance } = WebAssembly;
  WebAssembly.Instance = function (...args) {
    const instance = new Instance(...args);
    memory = instance.exports.memory;
    return instance;
  };
  const engine = bloodSift(module);
  WebAssembly.Instance = Instance;
  engines.push({ name, path: file(path), ...engine, memory: () => memory.buffer.byteLength });
}

const photos = process.argv.length > 3 ? process.argv.slice(2, 4).map(readPpm) : [draw(1280, 960, false), draw(1280, 960, true)];

for (const engine of engines) Object.assign(engine, { extracting: [], matching: [] });
for (let round = 0; round < ROUNDS; round++) {
  // In turns, so that whatever else the computer does slows all of them down.
  for (const engine of engines) {
    const start = performance.now();
    engine.features = photos.map(({ rgba, width, height }) => engine.extract(rgba, width, height, LIMIT));
    engine.extracting.push((performance.now() - start) / photos.length);
  }
  const [a, b] = engines[0].features;
  for (const engine of engines) {
    const start = performance.now();
    engine.matches = engine.match(a.descriptors, b.descriptors, RATIO);
    engine.matching.push(performance.now() - start);
  }
}

console.log(`Node ${process.version}, ${photos.map((p) => `${p.width} x ${p.height}`).join(" and ")}, ${engines[0].features.map((f) => f.scores.length).join(" and ")} features, ${engines[0].matches.length / 2} matches`);
console.table(
  Object.fromEntries(
    engines.map((engine) => [
      engine.name,
      {
        "features, ms a photo": Number(median(engine.extracting).toFixed(1)),
        "matching, ms a pair": Number(median(engine.matching).toFixed(1)),
        "memory, MiB": Number(mib(engine.memory())),
        "file, kB": Number(kb(statSync(engine.path).size)),
        "with gzip, kB": Number(kb(gzipSync(readFileSync(engine.path)).length)),
      },
    ])
  )
);

/** The share of `mine` that `other` also has: within a hundredth of a pixel, with the same descriptor. */
function shared(mine, other) {
  const places = new Map();
  const cell = (x, y) => `${Math.round(x)},${Math.round(y)}`;
  other.scores.forEach((_, i) => {
    const key = cell(other.keypoints[2 * i], other.keypoints[2 * i + 1]);
    places.set(key, [...(places.get(key) ?? []), i]);
  });
  let count = 0;
  mine.scores.forEach((_, i) => {
    const [x, y] = [mine.keypoints[2 * i], mine.keypoints[2 * i + 1]];
    const near = [-1, 0, 1].flatMap((dx) => [-1, 0, 1].flatMap((dy) => places.get(cell(x + dx, y + dy)) ?? []));
    const alike = near.some((j) => {
      if (Math.hypot(other.keypoints[2 * j] - x, other.keypoints[2 * j + 1] - y) > 0.01) return false;
      let cosine = 0;
      for (let k = 0; k < 128; k++) cosine += mine.descriptors[128 * i + k] * other.descriptors[128 * j + k];
      return cosine > 0.999;
    });
    if (alike) count++;
  });
  return count / mine.scores.length;
}

let wrong = false;
for (const engine of engines.slice(1)) {
  const found = engine.features.map((f, i) => shared(f, engines[0].features[i]));
  const same = engine.matches.length === engines[0].matches.length && engine.matches.every((v, i) => v === engines[0].matches[i]);
  console.log(`${engine.name}: ${found.map((s) => `${(100 * s).toFixed(2)} %`).join(" and ")} of the features are the mapper's; matches of the same features are ${same ? "identical" : "DIFFERENT"}`);
  if (!same || found.some((s) => s < 0.995)) wrong = true;
}
if (wrong) process.exitCode = 1;

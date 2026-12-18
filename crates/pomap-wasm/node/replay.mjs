// SPDX-License-Identifier: Apache-2.0
// Runs a recorded job through the built WebAssembly package in Node, as a browser worker would.
//
//   node --max-old-space-size=8192 crates/pomap-wasm/node/replay.mjs PKG_DIR RECORDING [--quiet] [--out DIR]
//
// PKG_DIR is the output of `wasm-pack build crates/pomap-wasm --target web`; RECORDING comes from
// `cargo run --release -p pomap-core --example parity -- JOB_DIR --record RECORDING`.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const [pkg, recording] = args;
if (!pkg || !recording) throw new Error("usage: replay.mjs PKG_DIR RECORDING [--quiet] [--out DIR]");
const quiet = args.includes("--quiet");
const out = args.includes("--out") ? args[args.indexOf("--out") + 1] : null;

const pomap = await import(pathToFileURL(resolve(pkg, "pomap_wasm.js")).href);
await pomap.default({ module_or_path: readFileSync(resolve(pkg, "pomap_wasm_bg.wasm")) });

/** f16 to f32 for every bit pattern. */
const HALF = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  const [sign, exponent, fraction] = [i >> 15 ? -1 : 1, (i >> 10) & 31, i & 1023];
  HALF[i] = sign * (exponent === 0 ? fraction * 2 ** -24 : exponent === 31 ? (fraction ? NaN : Infinity) : (1 + fraction / 1024) * 2 ** (exponent - 15));
}

const file = readFileSync(recording);
let at = 8;
if (file.toString("latin1", 0, 8) !== "POMREPL1") throw new Error("not a recording");
const word = () => file.readUInt32LE((at += 4) - 4);
/** A copy, because the recorded arrays are not aligned. */
const take = (Type, length) => {
  const bytes = length * Type.BYTES_PER_ELEMENT;
  const array = new Type(file.buffer.slice(file.byteOffset + at, file.byteOffset + at + bytes));
  at += bytes;
  return array;
};

const timings = {};
const timed = (name, work) => {
  const start = performance.now();
  const result = work();
  timings[name] = (timings[name] ?? 0) + performance.now() - start;
  return result;
};
const megabytes = () => Math.round(pomap.memoryBytes() / 2 ** 20);
const memory = {};

const session = new pomap.PomapSession();
const [photos, pairs] = [word(), word()];
for (let i = 0; i < photos; i++) {
  const name = file.toString("utf8", at + 4, at + 4 + file.readUInt32LE(at));
  at += 4 + Buffer.byteLength(name);
  const [width, height, features] = [word(), word(), word()];
  const keypoints = take(Float32Array, 2 * features);
  const scores = take(Float32Array, features);
  const descriptors = Float32Array.from(take(Uint16Array, 128 * features), (bits) => HALF[bits]);
  const rgb = take(Uint8Array, 3 * features);
  timed("addImage", () => session.addImage(name, width, height, keypoints, scores, descriptors, rgb));
}
const recorded = new Map();
for (let i = 0; i < pairs; i++) {
  const [a, b, n] = [word(), word(), word()];
  recorded.set(`${a}-${b}`, [take(Uint32Array, 2 * n), take(Float32Array, n)]);
}
memory.addImage = megabytes();

/** The recording stands in for the matcher. */
const feed = (stage, plan) => {
  let [valid, missing] = [0, 0];
  for (let i = 0; i < plan.length; i += 2) {
    const match = recorded.get(`${plan[i]}-${plan[i + 1]}`);
    if (!match) missing++;
    else if (timed(stage, () => session.addMatches(plan[i], plan[i + 1], ...match)) > 0) valid++;
  }
  memory[stage] = megabytes();
  console.log(`${stage}: ${plan.length / 2} pairs, ${valid} valid, ${missing} not in the recording`);
};
let updates = 0;
let last = performance.now();
let longestSilence = 0;
const progress = (stage, fraction, { registered, total, points }) => {
  updates++;
  longestSilence = Math.max(longestSilence, performance.now() - last);
  last = performance.now();
  if (!quiet) console.log(`  ${(100 * fraction).toFixed(0).padStart(3)}% ${stage} ${registered}/${total}, ${points} points`);
};

const plan = timed("planPairs", () => session.planPairs());
memory.planPairs = megabytes();
feed("addMatches", plan);
last = performance.now();
timed("reconstruct", () => session.reconstruct(progress));
memory.reconstruct = megabytes();
const fine = timed("planFinePairs", () => session.planFinePairs());
feed("addMatches (fine)", fine);
last = performance.now();
timed("refine", () => session.refine(progress));
memory.refine = megabytes();
const output = timed("output", () => session.output());
memory.output = megabytes();

const { orientation, ...stats } = output.stats();
console.log(JSON.stringify(stats, null, 1));
console.log(`up ${JSON.stringify(orientation?.up)} (${orientation?.confidence})`);
console.log(`cameras ${output.cameras().length}, ${updates} progress calls, longest silence ${(longestSilence / 1000).toFixed(1)} s`);
console.table(Object.fromEntries(Object.entries(timings).map(([k, v]) => [k, { seconds: +(v / 1000).toFixed(2), "wasm MiB after": memory[k] }])));
if (out) {
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, "cameras.bin"), output.camerasBin());
  writeFileSync(join(out, "images.bin"), output.imagesBin());
  writeFileSync(join(out, "points3D.bin"), output.points3dBin());
}
output.free();
session.free();

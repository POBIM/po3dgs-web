// SPDX-License-Identifier: Apache-2.0
// Reads POMap's feature and match records (POMap/src/features.rs: encode, POMap/src/matching.rs:
// records) and compares a browser run with them.
import { readFileSync } from "node:fs";
import { join } from "node:path";

const HEADER = 64;
const half = (bits) => {
  const exponent = (bits >> 10) & 31;
  const mantissa = bits & 1023;
  return (bits & 0x8000 ? -1 : 1) * (exponent ? (1 + mantissa / 1024) * 2 ** (exponent - 15) : mantissa * 2 ** -24);
};

function records(file, magic, stride) {
  const data = readFileSync(file);
  const count = Number(data.readBigUInt64LE(8));
  if (data.toString("latin1", 0, 8) !== magic || data.length !== HEADER + count * stride) throw new Error(`${file}: not ${magic}`);
  return { data, count };
}

export function readFeatures(file) {
  const { data, count } = records(file, "POMFEA02", 296);
  const out = { count, keypoints: new Float32Array(count * 2), scores: new Float32Array(count), descriptors: new Float32Array(count * 128), rgb: new Uint8Array(count * 3) };
  for (let i = 0; i < count; i++) {
    const at = HEADER + i * 296;
    out.keypoints[2 * i] = data.readDoubleLE(at + 8);
    out.keypoints[2 * i + 1] = data.readDoubleLE(at + 16);
    out.scores[i] = data.readFloatLE(at + 32);
    out.rgb.set(data.subarray(at + 36, at + 39), i * 3);
    for (let d = 0; d < 128; d++) out.descriptors[i * 128 + d] = half(data.readUInt16LE(at + 40 + 2 * d));
  }
  return out;
}

/** [i, j, isInlier] per match; feature ids equal indices because ids count up from 0. */
function readMatches(file) {
  const { data, count } = records(file, "POMMAT01", 24);
  return Array.from({ length: count }, (_, k) => {
    const at = HEADER + k * 24;
    return [data.readUInt32LE(at + 4), data.readUInt32LE(at + 12), data[at + 20] === 1];
  });
}

const typed = (buffer, Type) => new Type(new Uint8Array(buffer).buffer);
const quantile = (values, q) => Float64Array.from(values).sort()[Math.min(Math.floor(values.length * q), values.length - 1)];
const percent = (part, whole) => Math.round((1000 * part) / whole) / 10;
const round = (v, digits = 4) => Number(v.toFixed(digits));

/** For every point of `a`: the index of the nearest point of `b` and its distance. */
function nearest(a, b) {
  return Array.from({ length: a.length / 2 }, (_, i) => {
    let [best, distance] = [-1, Infinity];
    for (let j = 0; j < b.length / 2; j++) {
      const d = Math.hypot(a[2 * i] - b[2 * j], a[2 * i + 1] - b[2 * j + 1]);
      if (d < distance) [best, distance] = [j, d];
    }
    return [best, distance];
  });
}

export function compare(set, desktop, saved, folder) {
  const web = new Map(set.frames.map((id) => {
    const get = (key, Type) => typed(saved.get(`web-${id}.${key}`), Type);
    return [id, { keypoints: get("keypoints", Float32Array), descriptors: get("descriptors", Float32Array), scores: get("scores", Float32Array), rgb: get("rgb", Uint8Array) }];
  }));
  const partner = new Map();
  const frames = set.frames.map((id) => {
    const [d, w] = [desktop.get(id), web.get(id)];
    const pairs = nearest(d.keypoints, w.keypoints);
    partner.set(id, pairs);
    const cosines = [];
    pairs.forEach(([j, distance], i) => {
      if (distance > 1) return;
      let [dot, a, b] = [0, 0, 0];
      for (let k = 0; k < 128; k++) {
        const [x, y] = [d.descriptors[i * 128 + k], w.descriptors[j * 128 + k]];
        dot += x * y; a += x * x; b += y * y;
      }
      cosines.push(dot / Math.sqrt(a * b));
    });
    const distances = pairs.map(([, distance]) => distance);
    return {
      frame: id, desktop: d.count, web: w.scores.length,
      within1px: percent(distances.filter((v) => v <= 1).length, d.count),
      within01px: percent(distances.filter((v) => v <= 0.1).length, d.count),
      medianPx: round(quantile(distances, 0.5)),
      cosineMedian: round(quantile(cosines, 0.5), 5), cosineP05: round(quantile(cosines, 0.05), 5),
    };
  });

  const pairs = set.pairs.map(([a, b]) => {
    const want = readMatches(join(folder, `pair-${a}-${b}.bin`));
    const list = (name) => {
      const m = typed(saved.get(`${name}-${a}-${b}.matches`), Uint32Array);
      return new Set(Array.from({ length: m.length / 2 }, (_, k) => `${m[2 * k]},${m[2 * k + 1]}`));
    };
    const [own, same] = [list("web"), saved.has(`own-${a}-${b}.matches`) ? list("own") : new Set()];
    // Whole pipeline: both ends of the desktop match lie within 1 px of one web match.
    const isShared = ([i, j]) => {
      const [[p, dp], [q, dq]] = [partner.get(a)[i], partner.get(b)[j]];
      return dp <= 1 && dq <= 1 && own.has(`${p},${q}`);
    };
    const inliers = want.filter(([, , inlier]) => inlier);
    return {
      pair: `${a}-${b}`, desktop: want.length, web: own.size,
      shared: percent(want.filter(isShared).length, want.length || 1),
      sharedInliers: percent(inliers.filter(isShared).length, inliers.length || 1),
      matcherOnlyWeb: same.size,
      matcherOnlyShared: percent(want.filter(([i, j]) => same.has(`${i},${j}`)).length, want.length || 1),
    };
  });
  const mean = (rows, key) => round(rows.reduce((sum, row) => sum + row[key], 0) / rows.length, 3);
  return {
    summary: {
      ...Object.fromEntries(["within1px", "within01px", "medianPx", "cosineMedian", "cosineP05"].map((k) => [k, mean(frames, k)])),
      ...Object.fromEntries(["desktop", "web", "shared", "sharedInliers", "matcherOnlyShared"].map((k) => [k === "desktop" || k === "web" ? `${k}Matches` : k, mean(pairs, k)])),
    },
    frames, pairs,
  };
}

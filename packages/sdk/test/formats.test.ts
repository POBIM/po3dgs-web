// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { deflateRawSync, gzipSync, gunzipSync, zstdCompressSync } from "node:zlib";
import "./resolve-ts.ts";

const { convert, read } = await import("../src/formats/convert.ts");
const { createPly, openTable, readHeader, DUST_MIN_OPACITY } = await import("../src/formats/ply.ts");
const { packCloud } = await import("../src/formats/cloud.ts");
const { buildPalette } = await import("../src/formats/cluster.ts");
const { decodeWebp } = await import("../src/formats/webp-decode.ts");
const { encodeWebp } = await import("../src/formats/webp-encode.ts");
const { openZip, writeZip } = await import("../src/formats/zip.ts");
const { decompressZstd } = await import("../src/formats/zstd.ts");

type Table = ReturnType<typeof openTable>;
type Degree = 0 | 1 | 2 | 3;

function randomizer(seed: number) {
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const normal = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
  return { random, normal };
}

/** A made-up scene: a few blobs of splats, a far sky, and colour bands that get weaker. */
function scene(count: number, degree: Degree) {
  const { normal } = randomizer(7);
  const { bytes, table } = createPly(count, degree, "test");
  for (let i = 0; i < count; i++) {
    const row = i * table.stride;
    const set = (columns: number[], value: (k: number) => number) => columns.forEach((c, k) => (table.data[row + c] = value(k)));
    const blob = i % 5;
    const reach = i % 50 === 0 ? 60 : 0.4;
    set(table.position, (k) => Math.sin(blob * (k + 2)) * 4 + normal() * reach);
    set(table.color, (k) => Math.cos(blob + k) + normal() * 0.3);
    set(table.rest, (k) => normal() * (k % (table.rest.length / 3) < 3 ? 0.12 : 0.04));
    set(table.scale, () => -4.5 + normal());
    set(table.rotation, () => normal() * 2);
    table.data[row + table.opacity] = normal() * 3;
  }
  return { bytes, table };
}

/** Rotations as three axes, which do not depend on the sign of the quaternion. */
function axes(table: Table, i: number): number[] {
  const q = table.rotation.map((c) => table.data[i * table.stride + c]);
  const norm = Math.hypot(...q);
  const [w, x, y, z] = q.map((v) => v / norm);
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
    2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** Largest difference of each property, with `match[i]` the splat of `b` that splat `i` of `a` became. */
function compare(a: Table, b: Table, match: ArrayLike<number>) {
  const worst = { position: 0, color: 0, scale: 0, opacity: 0, axes: 0, rest: 0 };
  let squares = 0;
  for (let i = 0; i < a.count; i++) {
    const p = i * a.stride;
    const q = match[i] * b.stride;
    const far = (columns: number[], others: number[]) => Math.max(...columns.map((c, k) => Math.abs(a.data[p + c] - b.data[q + others[k]])));
    worst.position = Math.max(worst.position, far(a.position, b.position));
    worst.color = Math.max(worst.color, far(a.color, b.color));
    worst.scale = Math.max(worst.scale, far(a.scale, b.scale));
    if (a.rest.length) worst.rest = Math.max(worst.rest, far(a.rest, b.rest));
    for (let k = 0; k < a.rest.length; k++) squares += (a.data[p + a.rest[k]] - b.data[q + b.rest[k]]) ** 2;
    worst.opacity = Math.max(worst.opacity, Math.abs(sigmoid(a.data[p + a.opacity]) - sigmoid(b.data[q + b.opacity])));
    const turned = axes(b, match[i]);
    worst.axes = Math.max(worst.axes, ...axes(a, i).map((v, k) => Math.abs(v - turned[k])));
  }
  return { ...worst, restRms: Math.sqrt(squares / Math.max(1, a.count * a.rest.length)) };
}

/** SOG puts the splats into another order: finds each again by its position. */
function matchByPosition(a: Table, b: Table): Uint32Array {
  const at = (t: Table, i: number) => t.position.map((c) => t.data[i * t.stride + c]);
  const cell = 0.02;
  const grid = new Map<string, number[]>();
  const key = (p: number[]) => p.map((v) => Math.floor(Math.sign(v) * Math.log1p(Math.abs(v)) / cell)).join();
  for (let i = 0; i < b.count; i++) {
    const k = key(at(b, i));
    grid.set(k, [...(grid.get(k) ?? []), i]);
  }
  const taken = new Set<number>();
  return Uint32Array.from({ length: a.count }, (_, i) => {
    const p = at(a, i);
    let best = -1;
    let least = Infinity;
    for (let n = 0; n < 27; n++) {
      const near = p.map((v, k) => {
        const u = Math.sign(v) * Math.log1p(Math.abs(v)) + (Math.floor(n / 3 ** k) % 3 - 1) * cell;
        return Math.sign(u) * Math.expm1(Math.abs(u));
      });
      for (const j of grid.get(key(near)) ?? []) {
        const far = Math.hypot(...at(b, j).map((v, k) => v - p[k]));
        if (far < least) [best, least] = [j, far];
      }
    }
    assert.ok(best >= 0 && !taken.has(best), `splat ${i} is in the result once`);
    taken.add(best);
    return best;
  });
}

for (const degree of [0, 1, 2, 3] as Degree[]) {
  test(`PLY to SPZ and back keeps every splat (colour bands ${degree})`, async () => {
    const { bytes, table } = scene(3000, degree);
    const packed = await convert(bytes.slice(), "spz");
    assert.equal(packed.splats, 3000);
    const back = openTable(await read(new Blob([packed.bytes])));
    assert.deepEqual([back.count, back.degree], [3000, degree]);
    const worst = compare(table, back, Uint32Array.from({ length: 3000 }, (_, i) => i));
    assert.ok(worst.position <= 0.5 / 4096 + 1e-5, `position ${worst.position}`);
    assert.ok(worst.scale <= 0.5 / 16 + 1e-5, `size ${worst.scale}`);
    assert.ok(worst.color <= 0.5 / 255 / 0.15 + 1e-5, `colour ${worst.color}`);
    assert.ok(worst.opacity <= 0.5 / 255 + 1e-5, `opacity ${worst.opacity}`);
    assert.ok(worst.axes < 0.006, `rotation ${worst.axes}`);
    assert.ok(worst.rest <= (degree > 1 ? 0.5 / 8 : 0.5 / 16) + 1 / 128, `colour bands ${worst.rest}`);
  });

  test(`PLY to SOG and back keeps every splat (colour bands ${degree})`, async () => {
    const { bytes, table } = scene(5000, degree);
    const packed = await convert(bytes.slice(), "sog");
    assert.equal(packed.splats, 5000);
    const back = openTable(await read(new Blob([packed.bytes])));
    assert.deepEqual([back.count, back.degree], [5000, degree]);
    const worst = compare(table, back, matchByPosition(table, back));
    // Half a step of 1/65535 of the logarithmic range, which grows with the distance.
    assert.ok(worst.position < 0.02, `position ${worst.position}`);
    assert.ok(worst.scale < 0.1, `size ${worst.scale}`);
    assert.ok(worst.color < 0.05, `colour ${worst.color}`);
    assert.ok(worst.opacity <= 0.5 / 255 + 1e-5, `opacity ${worst.opacity}`);
    assert.ok(worst.axes < 0.02, `rotation ${worst.axes}`);
    // Noise is the worst case for a palette; still most of it must survive.
    assert.ok(worst.restRms < 0.05, `colour bands ${worst.restRms}`);
  });
}

test("positions far from the centre get coarser steps in SPZ instead of failing", async () => {
  const { bytes, table } = scene(10, 0);
  table.data[table.position[2]] = -9000;
  const back = openTable(await read(new Blob([(await convert(bytes.slice(), "spz")).bytes])));
  assert.equal(back.data[back.position[2]], -9000);
  table.data[table.position[2]] = 1e7;
  await assert.rejects(convert(bytes.slice(), "spz"), { name: "SplatFormatError", code: "too-large" });
});

test("SPZ holds its axes as the format asks: y up, looking along -z", async () => {
  const { bytes, table } = scene(1, 0);
  table.position.forEach((c, k) => (table.data[c] = k + 1));
  const raw = gunzipSync((await convert(bytes.slice(), "spz")).bytes);
  const at = (k: number) => raw.readIntLE(16 + k * 3, 3) / 4096;
  assert.deepEqual([0, 1, 2].map(at), [1, -2, -3]);
  assert.deepEqual([raw.readUInt32LE(0), raw.readUInt32LE(4), raw.readUInt32LE(8)], [0x5053474e, 3, 1]);
});

test("older and newer versions of SPZ are read", async () => {
  const { bytes, table } = scene(500, 1);
  const v3 = gunzipSync((await convert(bytes.slice(), "spz")).bytes);
  const n = 500;
  const sizes = [9 * n, n, 3 * n, 3 * n, 4 * n, 9 * n];
  const parts: Buffer[] = [];
  for (let k = 0, at = 16; k < 6; at += sizes[k++]) parts.push(v3.subarray(at, at + sizes[k]));

  // Version 4: every property packed with Zstandard, after a header and a table of sizes.
  const header = Buffer.alloc(32);
  v3.copy(header, 0, 0, 15);
  header.writeUInt32LE(4, 4);
  header.writeUInt8(6, 15);
  header.writeUInt32LE(32, 16);
  const packed = parts.map((part) => zstdCompressSync(part));
  const sizesTable = Buffer.alloc(6 * 16);
  packed.forEach((part, k) => {
    sizesTable.writeBigUInt64LE(BigInt(part.length), k * 16);
    sizesTable.writeBigUInt64LE(BigInt(parts[k].length), k * 16 + 8);
  });
  const v4 = await read(new Blob([header, sizesTable, ...packed]));
  assert.deepEqual(v4, await read(new Blob([gzipSync(v3)])));

  // Version 2: rotations as x, y, z in a byte each.
  const rotations = Buffer.alloc(3 * n);
  for (let i = 0; i < n; i++) {
    const q = table.rotation.map((c) => table.data[i * table.stride + c]);
    const norm = Math.hypot(...q) * (q[0] < 0 ? -1 : 1);
    [q[1], -q[2], -q[3]].forEach((v, k) => (rotations[i * 3 + k] = Math.round((v / norm) * 127.5 + 127.5)));
  }
  const old = Buffer.from(v3.subarray(0, 16));
  old.writeUInt32LE(2, 4);
  const v2 = openTable(await read(new Blob([gzipSync(Buffer.concat([old, ...parts.slice(0, 4), rotations, parts[5]]))])));
  assert.ok(compare(table, v2, Uint32Array.from({ length: n }, (_, i) => i)).axes < 0.2);
});

test("SOG version 3 is read: rotations, opacity and labels are stored differently", async () => {
  const picture = (fill: number[][]) =>
    encodeWebp({ width: 2, height: 1, rgba: Uint8Array.from(fill.flat()) });
  const codebook = Array.from({ length: 256 }, (_, k) => (k - 128) / 64);
  const files = ["l", "u", "s", "q", "c", "e", "n"];
  const meta = {
    version: 3, count: 2, means: { mins: [0, 0, 0], maxs: [1, 1, 1], files: ["l", "u"] },
    scales: { codebook, files: ["s"] }, quats: { files: ["q"] }, sh0: { codebook, files: ["c"] },
    shN: { count: 1, bands: 1, codebook, files: ["e", "n"] },
  };
  const centroids = new Uint8Array(192 * 4).fill(255);
  centroids.set([192, 128, 64, 255, 128, 192, 128, 255], 0);
  const pictures = [
    picture([[255, 0, 0, 255], [0, 0, 0, 255]]), picture([[255, 0, 0, 255], [0, 0, 0, 255]]), picture([[0, 128, 255, 255], [1, 2, 3, 255]]),
    picture([[128, 128, 128, 255], [255, 128, 128, 255]]), picture([[192, 128, 0, 102], [0, 0, 0, 255]]),
    encodeWebp({ width: 192, height: 1, rgba: centroids }), picture([[0, 0, 0, 255], [0, 0, 0, 255]]),
  ];
  const zip = writeZip([{ name: "meta.json", bytes: new TextEncoder().encode(JSON.stringify(meta)) },
    ...files.map((name, k) => ({ name, bytes: pictures[k] }))]);
  const t = openTable(await read(new Blob([zip])));
  const get = (i: number, c: number) => t.data[i * t.stride + c];
  assert.ok(Math.abs(get(0, t.position[0]) - (Math.E - 1)) < 1e-5);
  assert.deepEqual(t.rotation.map((c) => get(0, c)), [1, 0, 0, 0]);
  assert.ok(Math.abs(get(1, t.rotation[0])) < 1e-6 && Math.abs(get(1, t.rotation[1]) - 1) < 1e-6, "half a turn about x");
  assert.ok(Math.abs(sigmoid(get(0, t.opacity)) - 0.25) < 1e-6);
  assert.ok(sigmoid(get(1, t.opacity)) > 0.99, "more than opaque is opaque");
  assert.deepEqual([0, 1, 3, 6].map((k) => get(0, t.rest[k])), [1, 0, 0, -1]);
  assert.equal(get(0, t.rest[4]), 1);
});

test("reducing dust follows the desktop app", async () => {
  // The case of `opacity_filter_keeps_records_and_pads_header` in PO3DGS/src/engine/sfm/ply.rs.
  const opacities = [-5, -2.9, -2.95, NaN, 0, 3, Infinity, -2.944438, ...Array<number>(10).fill(-10)];
  const { bytes, table } = createPly(18, 3, "test");
  table.data.forEach((_, k) => (table.data[k] = Math.floor(k / table.stride) + (k % table.stride) / 100));
  opacities.forEach((o, i) => (table.data[i * table.stride + table.opacity] = o));
  const source = bytes.slice();
  const tail = new TextEncoder().encode("tail");
  const withTail = new Uint8Array([...bytes, ...tail]);
  const { bytes: out, splats } = await convert(withTail, "ply", DUST_MIN_OPACITY);
  assert.equal(splats, 4);
  const { body } = readHeader(source);
  const text = new TextDecoder("latin1").decode(out);
  assert.ok(text.includes("element vertex 4 \n"), "the header keeps its length");
  assert.ok(text.endsWith("tail"), "what follows the splats stays");
  const size = table.stride * 4;
  assert.equal(out.length, body + 4 * size + 4);
  [1, 4, 5, 7].forEach((from, to) => {
    assert.deepEqual(out.subarray(body + to * size, body + (to + 1) * size), source.subarray(body + from * size, body + (from + 1) * size));
  });
  for (const format of ["spz", "sog"] as const) {
    const packed = await convert(source.slice(), format, DUST_MIN_OPACITY);
    assert.equal(packed.splats, 4);
    assert.equal(openTable(await read(new Blob([packed.bytes]))).count, 4);
    // Without the filter only values that are no numbers are left out.
    assert.equal((await convert(source.slice(), format)).splats, 16);
  }
  assert.deepEqual((await convert(source.slice(), "ply")).bytes, source, "without a filter the file stays as it is");
  await assert.rejects(convert(source.slice(), "ply", 0.9999), { code: "empty" });
});

test("a model is packed for the 3D view like the trainer packs it", () => {
  const { table } = scene(500, 1);
  const { count, data } = packCloud(table);
  assert.deepEqual([count, data.length], [500, 16000]);
  const view = new DataView(data.buffer);
  for (const i of [0, 137, 499]) {
    const row = i * table.stride;
    const of = (columns: number[]) => columns.map((c) => table.data[row + c]);
    const floats = Array.from({ length: 6 }, (_, k) => view.getFloat32(i * 32 + 4 * k, true));
    assert.deepEqual(floats, [...of(table.position), ...of(table.scale).map((s) => Math.fround(Math.exp(s)))]);
    const color = of(table.color).map((c) => Math.min(1, Math.max(0, 0.5 + 0.28209479 * c)));
    const q = of(table.rotation).map((v, _, all) => (v / Math.hypot(...all)) * 0.5 + 0.5);
    [...color, sigmoid(table.data[row + table.opacity]), ...q].forEach((want, k) => {
      assert.ok(Math.abs(data[i * 32 + 24 + k] - want * 255) <= 0.51, `byte ${k} of splat ${i}`);
    });
  }
  assert.equal(packCloud(table, DUST_MIN_OPACITY).count, Array.from({ length: 500 }, (_, i) =>
    sigmoid(table.data[i * table.stride + table.opacity])).filter((a) => a >= DUST_MIN_OPACITY).length);
});

test("other .ply layouts: any order, other types, rows that do not line up", async () => {
  const names = ["opacity", "rot_3", "rot_2", "rot_1", "rot_0", "scale_2", "scale_1", "scale_0", "z", "y", "x", "f_dc_2", "f_dc_1", "f_dc_0"];
  const values = [0.5, 0, 0, 0, 1, -3, -4, -5, 3, 2, 1, 0.3, 0.2, 0.1];
  for (const type of ["float", "double"]) {
    for (const comment of ["", "a", "ab", "abc"]) {
      const header = `ply\r\nformat binary_little_endian 1.0\r\ncomment ${comment}\r\nelement other 2\r\nproperty uchar k\r\nelement vertex 1\r\n${names.map((n) => `property ${type} ${n}\r\n`).join("")}end_header\r\n`;
      const body = new DataView(new ArrayBuffer(names.length * (type === "float" ? 4 : 8)));
      values.forEach((v, k) => (type === "float" ? body.setFloat32(k * 4, v, true) : body.setFloat64(k * 8, v, true)));
      const bytes = new Uint8Array([...new TextEncoder().encode(header), 7, 8, ...new Uint8Array(body.buffer)]);
      const t = openTable(bytes);
      const get = (columns: number[]) => columns.map((c) => Math.round(t.data[c] * 1e5) / 1e5);
      assert.deepEqual([get(t.position), get(t.color), get(t.scale), get(t.rotation), t.data[t.opacity]],
        [[1, 2, 3], [0.1, 0.2, 0.3], [-5, -4, -3], [1, 0, 0, 0], 0.5]);
    }
  }
});

test("files that cannot be read say why", async () => {
  const blob = (text: string) => new Blob([text]);
  await assert.rejects(read(blob("hello")), { code: "unknown" });
  await assert.rejects(read(blob("")), { code: "unknown" });
  await assert.rejects(read(blob("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n")), { code: "unsupported" });
  await assert.rejects(read(blob("ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n0000")), { code: "unsupported" });
  await assert.rejects(read(blob("ply\nformat binary_little_endian 1.0\nelement vertex 9\nproperty float x\nend_header\n0000")), { code: "damaged" });
  const { bytes } = scene(2000, 1);
  await assert.rejects(read(new Blob([bytes.subarray(0, bytes.length - 1)])), { code: "damaged" });
  for (const format of ["spz", "sog"] as const) {
    const whole = (await convert(bytes.slice(), format)).bytes;
    await assert.rejects(read(new Blob([whole.subarray(0, whole.length >> 1)])), { code: "damaged" }, format);
    // Damage anywhere gives an error or a model, never a hang or a crash of another kind.
    const { random } = randomizer(3);
    for (let k = 0; k < 60; k++) {
      const broken = whole.slice();
      broken[Math.floor(random() * broken.length)] ^= 1 << Math.floor(random() * 8);
      await read(new Blob([broken])).catch((error: Error) => assert.equal(error.name, "SplatFormatError", error.stack));
    }
  }
});

test("pictures come back exactly, also under alpha 0", () => {
  const { random } = randomizer(1);
  const cases: [number, number, (i: number, c: number) => number][] = [
    [97, 53, () => random() * 256],
    [300, 200, () => 7],
    [1, 1, () => 200],
    [1, 500, () => random() * 4],
    [130, 120, (i, c) => ((i % 130) / 3 + Math.floor(i / 130) / 5 + c * 9) & 255],
    [400, 300, (i, c) => (c === 3 ? (random() < 0.5 ? 0 : 255) : -Math.log(random()) * (5 + ((i >> 9) % 40)))],
  ];
  for (const [width, height, value] of cases) {
    const rgba = Uint8Array.from({ length: width * height * 4 }, (_, k) => value(k >> 2, k & 3));
    const back = decodeWebp(encodeWebp({ width, height, rgba }));
    assert.deepEqual([back.width, back.height], [width, height]);
    assert.ok(Buffer.compare(back.rgba, rgba) === 0, `${width} x ${height}`);
  }
});

test("copies never reach farther back than WebP allows", () => {
  // The same rows at both ends of a picture of more than 2^20 pixels, and noise between them.
  const { random } = randomizer(5);
  const [width, height] = [1200, 1000];
  const rgba = Uint8Array.from({ length: width * height * 4 }, () => random() * 256);
  rgba.copyWithin(rgba.length - width * 40, 0, width * 40);
  assert.ok(Buffer.compare(decodeWebp(encodeWebp({ width, height, rgba })).rgba, rgba) === 0);
});

test("Zstandard data of every kind is unpacked", () => {
  const { random } = randomizer(9);
  const samples = {
    noise: Buffer.from(Array.from({ length: 150000 }, () => random() * 256)),
    skewed: Buffer.from(Array.from({ length: 300000 }, () => -Math.log(random()) * 9)),
    text: Buffer.from(Array.from({ length: 9000 }, (_, i) => `splat ${i % 700} of ${(i * i) % 1234}\n`).join("")),
    zeros: Buffer.alloc(500000),
    short: Buffer.from("abc"),
    empty: Buffer.alloc(0),
  };
  for (const [name, data] of Object.entries(samples)) {
    for (const level of [1, 5, 19]) {
      const packed = zstdCompressSync(data, { params: { 100: level, 201: level % 2 } });
      assert.ok(Buffer.compare(decompressZstd(packed, data.length), data) === 0, `${name}, level ${level}`);
    }
  }
  assert.throws(() => decompressZstd(zstdCompressSync(samples.text).subarray(0, 500), samples.text.length), { code: "damaged" });
});

test("archives with compressed entries are read", async () => {
  const text = Buffer.from("numbers ".repeat(100));
  const packed = deflateRawSync(text);
  const zip = writeZip([{ name: "a.txt", bytes: packed }, { name: "b", bytes: text }]);
  const view = new DataView(zip.buffer);
  const directory = view.getUint32(zip.length - 6, true);
  view.setUint16(directory + 10, 8, true);
  const open = await openZip(new Blob([zip]));
  assert.ok(Buffer.compare(await open("a.txt"), text) === 0);
  assert.ok(Buffer.compare(await open("b"), text) === 0);
  await assert.rejects(open("c"), { code: "damaged" });
});

test("the palette finds groups that are there", () => {
  const { random } = randomizer(11);
  const { table } = createPly(4000, 3, "test");
  const kinds = Array.from({ length: 64 }, () => Array.from({ length: 45 }, () => random() - 0.5));
  for (let i = 0; i < 4000; i++) kinds[i % 64].forEach((v, d) => (table.data[i * table.stride + table.rest[d]] = v));
  const rows = Uint32Array.from({ length: 4000 }, (_, i) => i);
  const { entries, labels, size } = buildPalette(table, rows, 256);
  assert.ok(size <= 256);
  let worst = 0;
  for (let i = 0; i < 4000; i++) kinds[i % 64].forEach((v, d) => (worst = Math.max(worst, Math.abs(v - entries[labels[i] * 45 + d]))));
  assert.ok(worst < 1e-5, `${worst}`);
});

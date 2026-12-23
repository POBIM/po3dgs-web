// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import "./resolve-ts.ts";

const { Shelf } = await import("../src/sfm/shelf.ts");

/** A file with room for `most` bytes. */
function file(most: number) {
  let bytes = new Uint8Array(0);
  const view = (data: ArrayBufferView) => new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const calls = { reads: 0, closed: false };
  return {
    calls,
    size: () => bytes.length,
    read(into: ArrayBufferView, { at } = { at: 0 }) {
      calls.reads++;
      const part = bytes.subarray(at, at + into.byteLength);
      view(into).set(part);
      return part.length;
    },
    write(data: ArrayBufferView, { at } = { at: 0 }) {
      if (at + data.byteLength > most) throw new DOMException("full", "QuotaExceededError");
      const next = new Uint8Array(Math.max(bytes.length, at + data.byteLength));
      next.set(bytes);
      next.set(view(data), at);
      bytes = next;
      return data.byteLength;
    },
    truncate: (size: number) => void (bytes = bytes.slice(0, size)),
    close: () => void (calls.closed = true),
  };
}

const arrays = [[1, 2, 3], [], [4.5], [5, 6]].map((values) => Float32Array.from(values));

test("arrays come back as they were, with and without a file, and when it is full", () => {
  for (const room of [file(1000), file(16), file(0), null]) {
    const shelf = new Shelf(room, Float32Array, 2);
    arrays.forEach((array) => shelf.add(array));
    for (const i of [3, 0, 1, 2, 0, 0, 3]) assert.deepEqual(shelf.get(i), arrays[i]);
  }
});

test("only the arrays read last stay in memory", () => {
  const disk = file(1000);
  const shelf = new Shelf(disk, Float32Array, 2);
  arrays.forEach((array) => shelf.add(array));
  shelf.get(0);
  shelf.get(2);
  shelf.get(0);
  assert.equal(disk.calls.reads, 2);
  shelf.get(3);
  shelf.get(0);
  assert.equal(disk.calls.reads, 3, "0 was used later than 2");
  shelf.get(2);
  assert.equal(disk.calls.reads, 4);
});

test("an empty shelf leaves nothing in the storage", () => {
  const disk = file(1000);
  const shelf = new Shelf(disk, Float32Array, 2);
  arrays.forEach((array) => shelf.add(array));
  shelf.clear();
  shelf.clear();
  assert.deepEqual([disk.size(), disk.calls.closed, shelf.size], [0, true, 0]);
});

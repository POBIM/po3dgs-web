// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import "./resolve-ts.ts";

const { mapOfSaved } = await import("../src/sfm/saved.ts");

test("a saved model gives the cameras and points back", () => {
  // Turned by 90 degrees around y: the camera looks along -x of the world.
  const half = Math.SQRT1_2;
  const camera = {
    name: "a.jpg", width: 1000, height: 500, fx: 500, fy: 500, cx: 500, cy: 250,
    center: [1, 2, 3] as [number, number, number],
    qwxyz: [half, 0, half, 0] as [number, number, number, number],
    txyz: [0, 0, 0] as [number, number, number],
  };
  // Two points with tracks of different lengths.
  const tracks = [2, 3];
  const bytes = new Uint8Array(8 + tracks.reduce((n, t) => n + 51 + 8 * t, 0));
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, 2n, true);
  let at = 8;
  tracks.forEach((length, i) => {
    [0, 1, 2].forEach((k) => view.setFloat64(at + 8 + 8 * k, 10 * i + k, true));
    bytes.set([1 + i, 2 + i, 3 + i], at + 32);
    view.setBigUint64(at + 43, BigInt(length), true);
    at += 51 + 8 * length;
  });

  /** A `cameras.bin` up to the kind of its first camera. */
  const camerasBin = (kind: number) => {
    const head = new DataView(new ArrayBuffer(16));
    head.setBigUint64(0, 1n, true);
    head.setInt32(12, kind, true);
    return new Uint8Array(head.buffer);
  };
  const PINHOLE = 1;
  const OPENCV_FISHEYE = 5;

  const map = mapOfSaved({ cameras: [camera], camerasBin: camerasBin(PINHOLE), points3dBin: bytes }, [0, -1, 0]);
  assert.equal(map.lens, undefined);
  assert.equal(mapOfSaved({ cameras: [camera], camerasBin: camerasBin(OPENCV_FISHEYE), points3dBin: bytes }).lens, "fisheye");
  assert.deepEqual([...map.photos], [0]);
  assert.deepEqual([...map.fov], [1, 0.5]);
  assert.deepEqual([...map.poses].map((v) => Math.round(v * 1e4) / 1e4), [1, 2, 3, -0, -0.7071, -0, 0.7071]);
  assert.deepEqual([...map.points], [0, 1, 2, 10, 11, 12]);
  assert.deepEqual([...map.colors], [1, 2, 3, 2, 3, 4]);
  assert.deepEqual(map.up, [0, -1, 0]);
});

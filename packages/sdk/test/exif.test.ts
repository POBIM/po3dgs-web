// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { focal35mm, focalPixels } from "../src/sfm/exif.ts";

/** A JPEG head with one EXIF field: the 35 mm equivalent focal length. */
function jpeg(mm: number, little: boolean): ArrayBuffer {
  const v = new DataView(new ArrayBuffer(80));
  v.setUint16(0, 0xffd8);
  v.setUint16(2, 0xffe1);
  v.setUint16(4, 70);
  v.setUint32(6, 0x45786966);
  const t = 12;
  v.setUint16(t, little ? 0x4949 : 0x4d4d);
  v.setUint16(t + 2, 42, little);
  v.setUint32(t + 4, 8, little);
  const field = (ifd: number, tag: number, type: number, value: number) => {
    v.setUint16(t + ifd, 1, little);
    v.setUint16(t + ifd + 2, tag, little);
    v.setUint16(t + ifd + 4, type, little);
    v.setUint32(t + ifd + 6, 1, little);
    if (type === 3) v.setUint16(t + ifd + 10, value, little);
    else v.setUint32(t + ifd + 10, value, little);
  };
  field(8, 0x8769, 4, 26);
  field(26, 0xa405, 3, mm);
  return v.buffer;
}

test("the 35 mm focal length is read in both byte orders", () => {
  assert.equal(focal35mm(jpeg(26, true)), 26);
  assert.equal(focal35mm(jpeg(13, false)), 13);
});

test("photos without EXIF, or with broken EXIF, have no focal length", () => {
  assert.equal(focal35mm(new ArrayBuffer(0)), null);
  assert.equal(focal35mm(jpeg(0, true)), null);
  assert.equal(focal35mm(jpeg(26, true).slice(0, 45)), null);
});

test("a 35 mm lens covers a 3:2 photo by its width", () => {
  assert.ok(Math.abs(focalPixels(36, 3600, 2400) - 3600) < 1e-6);
});

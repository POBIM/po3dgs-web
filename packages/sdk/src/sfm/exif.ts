// SPDX-License-Identifier: Apache-2.0
// Adapted from PO3DGS src/engine/scene.rs (calibration).

const EXIF_IFD = 0x8769;
const FOCAL_LENGTH_IN_35MM_FILM = 0xa405;

/** The EXIF block of a JPEG file's first bytes, as a TIFF view; null when there is none. */
function tiffOf(v: DataView): DataView | null {
  if (v.byteLength < 4 || v.getUint16(0) !== 0xffd8) return null;
  for (let at = 2; at + 10 <= v.byteLength && v.getUint8(at) === 0xff; ) {
    const marker = v.getUint8(at + 1);
    const size = v.getUint16(at + 2);
    if (marker === 0xe1 && v.getUint32(at + 4) === 0x45786966) {
      const start = at + 10;
      return new DataView(v.buffer, v.byteOffset + start, Math.min(size - 8, v.byteLength - start));
    }
    if (marker === 0xda) return null;
    at += 2 + size;
  }
  return null;
}

/** 35 mm equivalent focal length from a photo's EXIF, in millimetres. */
export function focal35mm(head: ArrayBuffer): number | null {
  try {
    const tiff = tiffOf(new DataView(head));
    if (!tiff) return null;
    const little = tiff.getUint16(0) === 0x4949;
    const entry = (ifd: number, tag: number): number | null => {
      for (let i = 0, n = tiff.getUint16(ifd, little); i < n; i++) {
        const at = ifd + 2 + i * 12;
        if (tiff.getUint16(at, little) === tag) return at;
      }
      return null;
    };
    const exif = entry(tiff.getUint32(4, little), EXIF_IFD);
    if (exif === null) return null;
    const focal = entry(tiff.getUint32(exif + 8, little), FOCAL_LENGTH_IN_35MM_FILM);
    if (focal === null) return null;
    const LONG = 4;
    const mm = tiff.getUint16(focal + 2, little) === LONG ? tiff.getUint32(focal + 8, little) : tiff.getUint16(focal + 8, little);
    return mm > 0 ? mm : null;
  } catch {
    return null; // damaged EXIF: as good as none
  }
}

/** Focal length in pixels of a photo, over its diagonal as the standard defines it. */
export function focalPixels(mm: number, width: number, height: number): number {
  return (Math.hypot(width, height) * mm) / Math.hypot(36, 24);
}

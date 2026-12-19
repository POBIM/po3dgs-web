// SPDX-License-Identifier: MIT
/** The cameras and points of a saved model, in the form the 3D view takes while they are placed. */
import type { MapSnapshot } from "../pipeline";
import type { CameraPoseExport, SfmReconstruction } from "../types";

/** Most points to show, as in a live snapshot (crates/pomap-core/src/snapshot.rs). */
const MAX_POINTS = 100_000;

/** COLMAP's number for OPENCV_FISHEYE, the one camera kind with round photos that a project can hold. */
const FISHEYE = 5;

/** Whether the first camera of a `cameras.bin` has a fisheye lens; a capture has one kind of camera. */
function isFisheye(camerasBin: Uint8Array): boolean {
  const view = new DataView(camerasBin.buffer, camerasBin.byteOffset, camerasBin.byteLength);
  // Number of cameras (u64), then of each: id (u32), kind (i32), …
  return camerasBin.byteLength >= 16 && view.getInt32(12, true) === FISHEYE;
}

type SavedCameras = { cameras: CameraPoseExport[] } & Pick<SfmReconstruction, "camerasBin" | "points3dBin">;

export function mapOfSaved({ cameras, camerasBin, points3dBin }: SavedCameras, up: MapSnapshot["up"] = null): MapSnapshot {
  const poses = new Float32Array(cameras.length * 7);
  const fov = new Float32Array(cameras.length * 2);
  cameras.forEach(({ center, qwxyz: [w, x, y, z], width, height, fx, fy }, i) => {
    // COLMAP turns the world into the camera; the view wants the camera in the world.
    poses.set([...center, -x, -y, -z, w], i * 7);
    fov.set([width / (2 * fx), height / (2 * fy)], i * 2);
  });

  const view = new DataView(points3dBin.buffer, points3dBin.byteOffset, points3dBin.byteLength);
  const total = Number(view.getBigUint64(0, true));
  const step = Math.max(1, Math.ceil(total / MAX_POINTS));
  const count = Math.ceil(total / step);
  const points = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 3);
  // A point: id (u64), position (3 x f64), colour (3 x u8), error (f64), track length (u64), track (2 x u32 each).
  for (let i = 0, at = 8; i < total; i++) {
    if (i % step === 0) {
      const to = (i / step) * 3;
      for (let k = 0; k < 3; k++) {
        points[to + k] = view.getFloat64(at + 8 + 8 * k, true);
        colors[to + k] = view.getUint8(at + 32 + k);
      }
    }
    at += 51 + 8 * Number(view.getBigUint64(at + 43, true));
  }
  const lens = isFisheye(camerasBin) ? "fisheye" : undefined;
  return { photos: Uint32Array.from(cameras, (_, i) => i), poses, fov, lens, points, colors, up };
}

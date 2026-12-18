// SPDX-License-Identifier: MIT
import type { SplatCloud } from "../viewer/types";
import { selectRows, type SplatTable } from "./ply";

const SH_C0 = 0.28209479177387814;
const byte = (x: number) => Math.min(255, Math.max(0, Math.floor(x * 255 + 0.5)));

/** Packs a model for the 3D view the way the trainer does (crates/splat-core/src/storage/cloud.rs). */
export function packCloud(table: SplatTable, minOpacity?: number): SplatCloud & { data: Uint8Array<ArrayBuffer> } {
  const rows = selectRows(table, minOpacity);
  const { data, stride, position, color, opacity, scale, rotation } = table;
  const floats = new Float32Array(rows.length * 8);
  const bytes = new Uint8Array(floats.buffer);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i] * stride;
    const at = i * 8;
    for (let k = 0; k < 3; k++) {
      floats[at + k] = data[row + position[k]];
      floats[at + 3 + k] = Math.exp(data[row + scale[k]]);
      bytes[at * 4 + 24 + k] = byte(0.5 + SH_C0 * data[row + color[k]]);
    }
    bytes[at * 4 + 27] = byte(1 / (1 + Math.exp(-data[row + opacity])));
    const [w, x, y, z] = rotation.map((column) => data[row + column]);
    const half = 0.5 / Math.max(1e-10, Math.hypot(w, x, y, z));
    bytes[at * 4 + 28] = byte(w * half + 0.5);
    bytes[at * 4 + 29] = byte(x * half + 0.5);
    bytes[at * 4 + 30] = byte(y * half + 0.5);
    bytes[at * 4 + 31] = byte(z * half + 0.5);
  }
  return { count: rows.length, step: 0, data: bytes };
}

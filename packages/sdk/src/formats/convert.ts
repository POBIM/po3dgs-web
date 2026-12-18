// SPDX-License-Identifier: MIT
/** What the worker does, apart from the messages. */
import { SplatFormatError } from "./errors";
import { checkSplats, filterPly, isPly, openTable, readHeader, selectRows, type Bytes } from "./ply";
import { readSog, writeSog } from "./sog";
import { readSpz, writeSpz } from "./spz";
import type { Progress } from "./streams";
import type { SplatFormat } from "./types";

/** Works inside `ply`, which holds no usable model afterwards. */
export async function convert(
  ply: Bytes,
  to: SplatFormat,
  minOpacity?: number,
  progress?: Progress
): Promise<{ bytes: Bytes; splats: number }> {
  if (to === "ply") return filterPly(ply, minOpacity);
  const table = openTable(ply);
  const rows = selectRows(table, minOpacity);
  const bytes = await (to === "spz" ? writeSpz : writeSog)(table, rows, progress);
  return { bytes, splats: rows.length };
}

/** Goes by the first bytes of the file, as names are easily wrong. */
export async function read(file: Blob, progress?: Progress): Promise<Bytes> {
  const head = new Uint8Array(await file.slice(0, 4).arrayBuffer());
  const starts = (...bytes: number[]) => bytes.every((b, i) => head[i] === b);
  if (isPly(head)) {
    const bytes = new Uint8Array(await file.arrayBuffer());
    checkSplats(readHeader(bytes));
    return bytes;
  }
  if (starts(0x1f, 0x8b) || starts(0x4e, 0x47, 0x53, 0x50)) return readSpz(file, progress);
  if (starts(0x50, 0x4b)) return readSog(file, progress);
  throw new SplatFormatError("unknown", "This is not a .ply, .spz or .sog model");
}

// SPDX-License-Identifier: MIT
/** Saves a session the way the app did before there were projects, to test that the store takes it over. */
import { SESSION_DIR as CACHE_DIR } from "../src/projects/session";
import type { CameraPoseExport, SfmReconstruction, SfmStats } from "../src/types";

export interface CachedSessionMeta {
  savedAtIso: string;
  label: string;
  stats: SfmStats;
  cameras: CameraPoseExport[];
  imageNames: string[];
  maskNames: string[];
}

export function isOpfsSupported(): boolean {
  return (
    typeof navigator !== "undefined" &&
    "storage" in navigator &&
    typeof navigator.storage.getDirectory === "function"
  );
}

async function getSessionDir(create: boolean): Promise<FileSystemDirectoryHandle | null> {
  if (!isOpfsSupported()) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_DIR, { create });
  } catch {
    return null;
  }
}

async function writeFileBytes(
  dir: FileSystemDirectoryHandle,
  name: string,
  data: Uint8Array | string
): Promise<void> {
  const handle = await dir.getFileHandle(name, { create: true });
  const writable = await handle.createWritable();
  if (typeof data === "string") {
    await writable.write(data);
  } else {
    const copy = new Uint8Array(data.byteLength);
    copy.set(data);
    await writable.write(copy.buffer);
  }
  await writable.close();
}

async function readFileBytes(
  dir: FileSystemDirectoryHandle,
  name: string
): Promise<Uint8Array> {
  const handle = await dir.getFileHandle(name);
  const file = await handle.getFile();
  return new Uint8Array(await file.arrayBuffer());
}

/**
 * Persist an SfM reconstruction + its compressed input images into the browser's OPFS
 * so the user can reload the page and resume WebGPU training immediately without re-running SfM.
 */
export async function saveSfmSessionToOpfs(
  sfm: SfmReconstruction,
  label: string
): Promise<boolean> {
  if (!isOpfsSupported()) return false;
  await clearOpfsSession();
  const dir = await getSessionDir(true);
  if (!dir) return false;

  const meta: CachedSessionMeta = {
    savedAtIso: new Date().toISOString(),
    label,
    stats: sfm.stats,
    cameras: sfm.cameras,
    imageNames: sfm.imageNames,
    maskNames: sfm.maskNames ?? [],
  };

  await writeFileBytes(dir, "meta.json", JSON.stringify(meta));
  await writeFileBytes(dir, "cameras.bin", sfm.camerasBin);
  await writeFileBytes(dir, "images.bin", sfm.imagesBin);
  await writeFileBytes(dir, "points3D.bin", sfm.points3dBin);

  const imgDir = await dir.getDirectoryHandle("images", { create: true });
  for (let i = 0; i < sfm.imageNames.length; i++) {
    await writeFileBytes(imgDir, `img_${i}.bin`, sfm.imageBlobs[i]);
  }
  for (let i = 0; i < meta.maskNames.length; i++) {
    await writeFileBytes(imgDir, `mask_${i}.bin`, sfm.maskBlobs![i]);
  }
  return true;
}

export async function getOpfsSessionMeta(): Promise<CachedSessionMeta | null> {
  const dir = await getSessionDir(false);
  if (!dir) return null;
  try {
    const raw = await readFileBytes(dir, "meta.json");
    return JSON.parse(new TextDecoder().decode(raw)) as CachedSessionMeta;
  } catch {
    return null;
  }
}

export async function loadSfmSessionFromOpfs(): Promise<{
  sfm: SfmReconstruction;
  meta: CachedSessionMeta;
} | null> {
  const dir = await getSessionDir(false);
  if (!dir) return null;
  try {
    const metaBytes = await readFileBytes(dir, "meta.json");
    const meta = JSON.parse(new TextDecoder().decode(metaBytes)) as CachedSessionMeta;
    const [camerasBin, imagesBin, points3dBin] = await Promise.all([
      readFileBytes(dir, "cameras.bin"),
      readFileBytes(dir, "images.bin"),
      readFileBytes(dir, "points3D.bin"),
    ]);
    const imgDir = await dir.getDirectoryHandle("images");
    const imageBlobs: Uint8Array[] = [];
    for (let i = 0; i < meta.imageNames.length; i++) {
      imageBlobs.push(await readFileBytes(imgDir, `img_${i}.bin`));
    }
    const maskBlobs: Uint8Array[] = [];
    for (let i = 0; i < meta.maskNames.length; i++) {
      maskBlobs.push(await readFileBytes(imgDir, `mask_${i}.bin`));
    }
    return {
      meta,
      sfm: {
        camerasBin,
        imagesBin,
        points3dBin,
        stats: meta.stats,
        cameras: meta.cameras,
        imageNames: meta.imageNames,
        imageBlobs,
        maskNames: meta.maskNames,
        maskBlobs,
      },
    };
  } catch {
    return null;
  }
}

export async function clearOpfsSession(): Promise<void> {
  if (!isOpfsSupported()) return;
  try {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(CACHE_DIR, { recursive: true });
  } catch {
    // Ignore when cache directory does not exist yet.
  }
}

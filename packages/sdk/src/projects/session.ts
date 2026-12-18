// SPDX-License-Identifier: MIT
/**
 * The one saved session from before there were projects, as `opfs.ts` writes it: `meta.json`,
 * the three COLMAP files, and `images/` with a numbered file for every photo and mask.
 */
import type { CameraPoseExport, SfmStats } from "../types";

export const SESSION_DIR = "po3dgs-web-session-v2";

export interface SavedSession {
  savedAtIso: string;
  label: string;
  stats: SfmStats;
  cameras: CameraPoseExport[];
  imageNames: string[];
  maskNames: string[];
  /** cameras.bin, images.bin and points3D.bin. */
  model: File[];
  photos: File[];
  masks: File[];
}

/** Null when there is none, or when its saving was cut short. */
export async function openSession(root: FileSystemDirectoryHandle): Promise<SavedSession | null> {
  try {
    const dir = await root.getDirectoryHandle(SESSION_DIR);
    const open = async (from: FileSystemDirectoryHandle, name: string) => {
      const file = await (await from.getFileHandle(name)).getFile();
      // A file that was begun and never finished is empty.
      if (!file.size) throw new Error(`${name} is empty`);
      return file;
    };
    const meta = JSON.parse(await (await open(dir, "meta.json")).text()) as SavedSession;
    const images = await dir.getDirectoryHandle("images");
    const maskNames = meta.maskNames ?? [];
    return {
      ...meta,
      maskNames,
      model: await Promise.all(["cameras.bin", "images.bin", "points3D.bin"].map((name) => open(dir, name))),
      photos: await Promise.all(meta.imageNames.map((_, i) => open(images, `img_${i}.bin`))),
      masks: await Promise.all(maskNames.map((_, i) => open(images, `mask_${i}.bin`))),
    };
  } catch {
    return null;
  }
}

/** Where the photos came from: the app named a session after the video, or after the number of photos. */
export function sessionSource({ label, imageNames }: SavedSession): "photos" | "video" {
  return /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(label) || imageNames.every((name) => /^frame_\d{4,}\.jpg$/.test(name)) ? "video" : "photos";
}

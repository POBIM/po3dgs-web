// SPDX-License-Identifier: MIT
/**
 * Room for the decoded training photos. Those that memory has no room for wait in a file of the
 * browser's own storage, as in the desktop app, so that memory does not limit their number. The
 * search for cameras keeps what it knows of the photos in such files too.
 */

/** Memory for decoded photos when the caller does not say. WebAssembly ends at 4 GB. */
export const PHOTO_MEMORY = 2_000_000_000;

/** The rest is for the project, which is saved while the training photos are still there. */
const SHARE_OF_STORAGE = 0.8;

/** Bytes for decoded photos, in memory and in `free` bytes of storage together. */
export const pictureRoom = (memory: number, free: number) => memory + Math.floor(SHARE_OF_STORAGE * free);

const FOLDER = "po3dgs-training";

/** `FileSystemSyncAccessHandle`, which the types for pages do not have: reads and writes without waiting. */
export interface PhotoFile {
  read(into: ArrayBufferView, options?: { at: number }): number;
  write(bytes: ArrayBufferView, options?: { at: number }): number;
  truncate(size: number): void;
  close(): void;
}

/** Deletes the files that no trainer uses any more. Returns how many are still in use. */
export async function sweepPhotoFiles(): Promise<number> {
  let used = 0;
  try {
    const folder = await (await navigator.storage.getDirectory()).getDirectoryHandle(FOLDER);
    for await (const name of (folder as unknown as { keys(): AsyncIterable<string> }).keys()) await folder.removeEntry(name).catch(() => used++);
  } catch {
    // There is no such folder, or no storage.
  }
  return used;
}

/** Deletes the file of a trainer that was just ended; the browser takes a moment to let go of it. */
export async function sweepAfterTrainer(): Promise<void> {
  for (let tries = 0; tries < 8 && (await sweepPhotoFiles()) > 0; tries++) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
}

/**
 * An empty file for the calling worker alone, until that worker ends. Null where the browser has
 * none, e.g. outside of workers; the photos then have to stay in memory.
 */
export async function openPhotoFile(): Promise<PhotoFile | null> {
  await sweepPhotoFiles();
  for (let tries = 0; tries < 3; tries++) {
    try {
      const folder = await (await navigator.storage.getDirectory()).getDirectoryHandle(FOLDER, { create: true });
      const file = await folder.getFileHandle(crypto.randomUUID(), { create: true });
      return await (file as unknown as { createSyncAccessHandle(): Promise<PhotoFile> }).createSyncAccessHandle();
    } catch {
      // Another tab may have swept the file away before it was opened.
    }
  }
  return null;
}

/** Bytes the browser still lets this site store. */
export async function freeStorage(): Promise<number> {
  const { usage = 0, quota = 0 } = (await navigator.storage?.estimate?.().catch(() => null)) ?? {};
  return Math.max(0, quota - usage);
}

// SPDX-License-Identifier: MIT
/**
 * Projects in the browser's own storage (OPFS): a folder each, with
 *
 * - `project.json`: what the list shows, and the names of the files that count
 * - `cameras-*.bin`, `cameras-*.json`: the COLMAP files and photos in one file, and where each is
 * - `model-*.ply`, `report-*.json`, `thumbnail-*`
 *
 * A file never changes once written. Saving writes a new one beside it, then `project.json`,
 * which the browser swaps in as a whole, and only then deletes the old one. Whenever the tab is
 * closed, the project is therefore either as before or as after. A folder without `project.json`
 * was never finished, or is half deleted; the list leaves it out and clears it away.
 *
 * Web Locks keep tabs from writing to the same project at once, and end with their tab.
 */
import type { CameraPoseExport, SfmReconstruction, SfmStats } from "../types";
import { ProjectStorageError } from "./errors";
import { SESSION_DIR, openSession, sessionSource, type SavedSession } from "./session";
import type { ProjectCameras, ProjectMeta, ProjectReport, ProjectStore } from "./types";

const PROJECTS_DIR = "po3dgs-projects";
const MANIFEST = "project.json";
/** Bytes handed to the browser at once. */
const PIECE = 32 * 1024 * 1024;

type Part = "cameras" | "index" | "model" | "report" | "thumbnail";

interface StoredFile {
  name: string;
  size: number;
  type?: string;
}

interface Manifest {
  format: 1;
  meta: Omit<ProjectMeta, "bytes">;
  files: Partial<Record<Part, StoredFile>>;
  /** When the session that this project was made from had been saved. */
  session?: string;
}

/** Where everything is inside the `cameras` file, in order. */
interface CameraIndex {
  stats: SfmStats;
  cameras: CameraPoseExport[];
  imageNames: string[];
  maskNames: string[];
  /** Sizes of cameras.bin, images.bin, points3D.bin, the photos, and the masks. */
  sizes: number[];
}

type Piece = Uint8Array | Blob;

const sizeOf = (piece: Piece) => (piece instanceof Blob ? piece.size : piece.byteLength);
const total = (pieces: Piece[]) => pieces.reduce((n, piece) => n + sizeOf(piece), 0);
const json = (value: unknown) => new TextEncoder().encode(JSON.stringify(value));
const isNamed = (error: unknown, ...names: string[]) => names.includes((error as Error | null)?.name ?? "");
const gone = () => new ProjectStorageError("missing", "This project is not there any more");

async function room(): Promise<{ used: number; quota: number }> {
  const { usage = 0, quota = 0 } = await navigator.storage.estimate();
  return { used: usage, quota };
}

async function noRoom(needed: number): Promise<ProjectStorageError> {
  const { used, quota } = await room();
  return new ProjectStorageError("quota", "The browser has no room left for this project", { needed, free: Math.max(0, quota - used) });
}

/** Fails before anything is written when it cannot fit. */
async function checkRoom(needed: number): Promise<void> {
  const { used, quota } = await room();
  if (quota && needed > quota - used) throw await noRoom(needed);
}

async function writeFile(dir: FileSystemDirectoryHandle, name: string, pieces: Piece[]): Promise<void> {
  const handle = await dir.getFileHandle(name, { create: true });
  const out = await handle.createWritable();
  try {
    for (const piece of pieces) {
      if (piece instanceof Blob) {
        await out.write(piece);
        continue;
      }
      for (let at = 0; at < piece.byteLength; at += PIECE) {
        const part = piece.subarray(at, at + PIECE);
        // Shared memory cannot be written as it is.
        await out.write(part.buffer instanceof ArrayBuffer ? (part as Uint8Array<ArrayBuffer>) : part.slice());
      }
    }
    // Only now does the file get its contents.
    await out.close();
  } catch (error) {
    await out.abort().catch(() => undefined);
    // The project.json that was there before is untouched, and has to stay.
    if (name !== MANIFEST) await dir.removeEntry(name).catch(() => undefined);
    if (isNamed(error, "QuotaExceededError")) throw await noRoom(total(pieces));
    throw error;
  }
}

/** Null when the folder holds no finished project. */
async function readManifest(dir: FileSystemDirectoryHandle): Promise<Manifest | null> {
  try {
    const file = await (await dir.getFileHandle(MANIFEST)).getFile();
    const manifest = JSON.parse(await file.text()) as Manifest;
    return manifest.format === 1 && manifest.meta.id === dir.name && manifest.files ? manifest : null;
  } catch {
    return null;
  }
}

/** The new project.json, then away with every file it does not name. */
async function commit(dir: FileSystemDirectoryHandle, manifest: Manifest): Promise<void> {
  await writeFile(dir, MANIFEST, [json(manifest)]);
  await tidy(dir, manifest);
}

async function tidy(dir: FileSystemDirectoryHandle, manifest: Manifest): Promise<void> {
  const keep = new Set([MANIFEST, ...Object.values(manifest.files).map((file) => file.name)]);
  for (const { name } of await entries(dir)) {
    // What cannot be deleted now is deleted after the next save.
    if (!keep.has(name)) await dir.removeEntry(name, { recursive: true }).catch(() => undefined);
  }
}

async function entries(dir: FileSystemDirectoryHandle): Promise<FileSystemHandle[]> {
  const list: FileSystemHandle[] = [];
  for await (const handle of (dir as unknown as { values(): AsyncIterable<FileSystemHandle> }).values()) list.push(handle);
  return list;
}

const lockName = (id: string) => `${PROJECTS_DIR}/${id}`;

/** Runs `work` while no other tab writes to the project; with `shared`, others may read it too. */
function locked<T>(id: string, mode: LockMode, work: () => Promise<T>): Promise<T> {
  return navigator.locks.request(lockName(id), { mode }, work) as unknown as Promise<T>;
}

/** Like `locked`, but does nothing when a tab is at work on the project. */
function ifFree(id: string, work: () => Promise<void>): Promise<void> {
  return navigator.locks.request(lockName(id), { ifAvailable: true }, async (lock) => {
    if (lock) await work();
  }) as unknown as Promise<void>;
}

const toMeta = ({ meta, files }: Manifest): ProjectMeta => ({
  ...meta,
  bytes: Object.values(files).reduce((n, file) => n + file.size, 0),
});

const freshName = (part: Part, extension: string) => `${part}-${crypto.randomUUID().slice(0, 8)}.${extension}`;

class OpfsProjectStore implements ProjectStore {
  private started: Promise<void> | null = null;

  async list(): Promise<ProjectMeta[]> {
    const root = await this.root();
    // Once a visit; neither step may keep the list from showing.
    this.started ??= this.takeOverSession().catch(() => undefined).then(() => this.clean(root).catch(() => undefined));
    await this.started;
    const folders = (await entries(root)).filter((handle) => handle.kind === "directory") as FileSystemDirectoryHandle[];
    const manifests = await Promise.all(folders.map(readManifest));
    return manifests.filter((m) => m !== null).map(toMeta).sort((a, b) => b.updated - a.updated);
  }

  async create({ name, source }: Pick<ProjectMeta, "name" | "source">, sfm: SfmReconstruction): Promise<ProjectMeta> {
    return this.add(
      { name, source, created: Date.now() },
      { stats: sfm.stats, cameras: sfm.cameras, imageNames: sfm.imageNames, maskNames: sfm.maskNames ?? [] },
      [sfm.camerasBin, sfm.imagesBin, sfm.points3dBin, ...sfm.imageBlobs, ...(sfm.maskBlobs ?? [])]
    );
  }

  async saveModel(id: string, ply: Uint8Array, numbers: Pick<ProjectMeta, "splats" | "steps" | "psnr">): Promise<void> {
    const { splats, steps, psnr } = numbers;
    await this.save(id, "model", "ply", [ply], (meta) => {
      Object.assign(meta, { splats, steps, psnr, state: "trained", updated: Date.now() });
    });
  }

  async saveReport(id: string, report: ProjectReport): Promise<void> {
    await this.save(id, "report", "json", [json(report)], (meta) => {
      meta.updated = Date.now();
    });
  }

  async saveThumbnail(id: string, image: Blob): Promise<void> {
    await this.save(id, "thumbnail", image.type.split("/")[1]?.replace(/\W.*/, "") || "bin", [image], () => undefined, image.type);
  }

  async thumbnail(id: string): Promise<Blob | null> {
    // A copy, so that it stays good when the file is replaced.
    return this.read(id, "thumbnail", async (file, { type }) => new Blob([await file.arrayBuffer()], { type }));
  }

  async openSfm(id: string): Promise<SfmReconstruction | null> {
    return this.read(id, "cameras", async (file, _, open) => {
      const { stats, cameras, imageNames, maskNames, sizes } = JSON.parse(await (await open("index")).text()) as CameraIndex;
      let at = 0;
      const parts = sizes.map((size) => file.slice(at, (at += size)));
      const [camerasBin, imagesBin, points3dBin] = await Promise.all(
        parts.slice(0, 3).map(async (part) => new Uint8Array(await part.arrayBuffer()))
      );
      // The photos stay in the file until they are used. It is never written again, only deleted with the project.
      const blobs = parts.slice(3);
      return {
        camerasBin, imagesBin, points3dBin, stats, cameras, imageNames, maskNames,
        imageBlobs: blobs.slice(0, imageNames.length),
        maskBlobs: blobs.slice(imageNames.length),
      };
    });
  }

  async openCameras(id: string): Promise<ProjectCameras | null> {
    return this.read(id, "cameras", async (file, _, open) => {
      const { stats, cameras, imageNames, sizes } = JSON.parse(await (await open("index")).text()) as CameraIndex;
      let at = 0;
      const parts = sizes.map((size) => file.slice(at, (at += size)));
      const [camerasBin, imagesBin, points3dBin] = await Promise.all(
        parts.slice(0, 3).map(async (part) => new Uint8Array(await part.arrayBuffer()))
      );
      const photos = imageNames.map((name, i) => new File([parts[3 + i]], name));
      return { stats, cameras, photos, camerasBin, imagesBin, points3dBin };
    });
  }

  async openModel(id: string): Promise<File | null> {
    return this.read(id, "model", async (file) => file);
  }

  async openReport(id: string): Promise<ProjectReport | null> {
    return this.read(id, "report", async (file) => JSON.parse(await file.text()) as ProjectReport);
  }

  async rename(id: string, name: string): Promise<void> {
    await this.change(id, async (dir, manifest) => {
      manifest.meta.name = name;
      await commit(dir, manifest);
    });
  }

  async remove(id: string): Promise<void> {
    const root = await this.root();
    await locked(id, "exclusive", async () => {
      try {
        // Without project.json it is off the list, should the tab close in the middle of the rest.
        const dir = await root.getDirectoryHandle(id);
        await dir.removeEntry(MANIFEST).catch(() => undefined);
        await root.removeEntry(id, { recursive: true });
      } catch (error) {
        if (!isNamed(error, "NotFoundError")) throw error;
      }
    });
  }

  async usage(): Promise<{ used: number; quota: number }> {
    await this.root();
    return room();
  }

  // ---- Inside --------------------------------------------------------------------------

  private async root(): Promise<FileSystemDirectoryHandle> {
    try {
      if (!navigator.locks) throw new Error("no Web Locks");
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(PROJECTS_DIR, { create: true });
    } catch (error) {
      if (isNamed(error, "QuotaExceededError")) throw await noRoom(0);
      throw new ProjectStorageError("unsupported", "This browser cannot keep projects");
    }
  }

  private async add(
    base: Pick<ProjectMeta, "name" | "source" | "created">,
    content: Omit<CameraIndex, "sizes">,
    pieces: Piece[],
    session?: string
  ): Promise<ProjectMeta> {
    const root = await this.root();
    await checkRoom(total(pieces));
    keepStorage();
    const id = crypto.randomUUID();
    return locked(id, "exclusive", async () => {
      const dir = await root.getDirectoryHandle(id, { create: true });
      try {
        const index = json({ ...content, sizes: pieces.map(sizeOf) } satisfies CameraIndex);
        const files = {
          cameras: { name: freshName("cameras", "bin"), size: total(pieces) },
          index: { name: freshName("index", "json"), size: index.byteLength },
        };
        await writeFile(dir, files.cameras.name, pieces);
        await writeFile(dir, files.index.name, [index]);
        const manifest: Manifest = {
          format: 1,
          meta: {
            ...base, id, updated: base.created, state: "cameras",
            photos: Math.max(content.stats.total_images, content.imageNames.length),
            sfm: content.stats, splats: null, steps: null, psnr: null,
          },
          files,
          session,
        };
        await commit(dir, manifest);
        return toMeta(manifest);
      } catch (error) {
        await root.removeEntry(id, { recursive: true }).catch(() => undefined);
        throw error;
      }
    });
  }

  /** Reads, changes and writes a project while no other tab does. */
  private async change(id: string, work: (dir: FileSystemDirectoryHandle, manifest: Manifest) => Promise<void>): Promise<void> {
    const root = await this.root();
    await locked(id, "exclusive", async () => {
      const dir = await root.getDirectoryHandle(id).catch(() => null);
      const manifest = dir && (await readManifest(dir));
      if (!dir || !manifest) throw gone();
      await work(dir, manifest);
    });
  }

  private async save(
    id: string, part: Part, extension: string, pieces: Piece[], update: (meta: Manifest["meta"]) => void, type?: string
  ): Promise<void> {
    await checkRoom(total(pieces));
    await this.change(id, async (dir, manifest) => {
      const file: StoredFile = { name: freshName(part, extension), size: total(pieces), type };
      await writeFile(dir, file.name, pieces);
      manifest.files[part] = file;
      update(manifest.meta);
      try {
        await commit(dir, manifest);
      } catch (error) {
        await dir.removeEntry(file.name).catch(() => undefined);
        throw error;
      }
    });
  }

  /** Null when the project, or this part of it, is not there. */
  private async read<T>(
    id: string, part: Part, use: (file: File, stored: StoredFile, open: (part: Part) => Promise<File>) => Promise<T>
  ): Promise<T | null> {
    const root = await this.root();
    return locked(id, "shared", async () => {
      const dir = await root.getDirectoryHandle(id).catch(() => null);
      const manifest = dir && (await readManifest(dir));
      const stored = manifest?.files[part];
      if (!dir || !stored) return null;
      const open = async (part: Part) => {
        const wanted = manifest.files[part];
        const file = wanted && (await dir.getFileHandle(wanted.name).then((handle) => handle.getFile()).catch(() => null));
        if (file?.size !== wanted?.size || !file) throw new ProjectStorageError("damaged", "A file of this project is incomplete");
        return file;
      };
      return use(await open(part), stored, open);
    });
  }

  /** Clears away what closed tabs left behind. */
  private async clean(root: FileSystemDirectoryHandle): Promise<void> {
    for (const handle of await entries(root)) {
      if (handle.kind !== "directory") continue;
      const dir = handle as FileSystemDirectoryHandle;
      await ifFree(dir.name, async () => {
        const manifest = await readManifest(dir);
        if (manifest) return tidy(dir, manifest);
        // One that has contents but cannot be read stays: it may be from a newer version of the app.
        const size = await dir.getFileHandle(MANIFEST).then((file) => file.getFile()).then(
          (file) => file.size,
          (error) => (isNamed(error, "NotFoundError") ? 0 : 1)
        );
        if (!size) await root.removeEntry(dir.name, { recursive: true });
      }).catch(() => undefined);
    }
  }

  /** Makes a project of the session that earlier versions of the app saved, then deletes the session. */
  private async takeOverSession(): Promise<void> {
    await locked("session", "exclusive", async () => {
      const storage = await navigator.storage.getDirectory();
      const session = await openSession(storage);
      if (!session) return;
      const root = await this.root();
      const folders = (await entries(root)).filter((handle) => handle.kind === "directory") as FileSystemDirectoryHandle[];
      const manifests = await Promise.all(folders.map(readManifest));
      // Already there when the tab was closed right before the session was deleted.
      if (!manifests.some((manifest) => manifest?.session === session.savedAtIso)) await this.addSession(session);
      await storage.removeEntry(SESSION_DIR, { recursive: true });
    });
  }

  private async addSession(session: SavedSession): Promise<void> {
    const { label, stats, cameras, imageNames, maskNames, model, photos, masks, savedAtIso } = session;
    await this.add(
      { name: label, source: sessionSource(session), created: Date.parse(savedAtIso) || Date.now() },
      { stats, cameras, imageNames, maskNames },
      [...model, ...photos, ...masks],
      savedAtIso
    );
  }
}

/** Asks the browser not to clear the projects when the disk fills up. Works without, so nothing waits for it. */
function keepStorage(): void {
  navigator.storage.persist?.().catch(() => undefined);
}

export function createProjectStore(): ProjectStore {
  return new OpfsProjectStore();
}

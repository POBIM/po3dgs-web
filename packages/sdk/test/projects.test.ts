// SPDX-License-Identifier: MIT
/** The project store on a stand-in for the browser's storage; browser/run.ts tests it on the real one. */
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import "./resolve-ts.ts";
import type { SfmReconstruction } from "../src/types.ts";

const { createProjectStore, ProjectStorageError } = await import("../src/projects/index.ts");
const { saveSfmSessionToOpfs, getOpfsSessionMeta, loadSfmSessionFromOpfs } = await import("./legacy-session.ts");

// ---- Storage ------------------------------------------------------------------------------

/** The tab is gone: nothing after this step happens, not even tidying up. */
class TabClosed extends Error {}

const disk = { quota: 1e9, steps: 0, closeAt: Infinity, persisted: 0 };

function step() {
  if (++disk.steps >= disk.closeAt) throw new TabClosed();
}
const notFound = () => new DOMException("not found", "NotFoundError");

class FakeFile {
  kind = "file" as const;
  name: string;
  data = new Uint8Array(0);
  constructor(name: string) {
    this.name = name;
  }
  async getFile() {
    return new File([this.data], this.name);
  }
  async createWritable() {
    step();
    const parts: Uint8Array[] = [];
    return {
      write: async (part: Uint8Array | ArrayBuffer | Blob | string) => {
        step();
        parts.push(new Uint8Array(await new Blob([part as BlobPart]).arrayBuffer()));
        const size = parts.reduce((n, p) => n + p.length, 0);
        if (used(root) + size > disk.quota) throw new DOMException("full", "QuotaExceededError");
      },
      // As in browsers, the file changes only here, and all at once.
      close: async () => {
        step();
        this.data = new Uint8Array(Buffer.concat(parts));
      },
      abort: async () => step(),
    };
  }
}

class FakeFolder {
  kind = "directory" as const;
  name: string;
  items = new Map<string, FakeFile | FakeFolder>();
  constructor(name: string) {
    this.name = name;
  }
  private async item<T extends FakeFile | FakeFolder>(name: string, create: boolean | undefined, make: new (name: string) => T) {
    const there = this.items.get(name);
    if (there) return there as T;
    if (!create) throw notFound();
    step();
    const made = new make(name);
    this.items.set(name, made);
    return made;
  }
  getFileHandle = (name: string, options?: { create?: boolean }) => this.item(name, options?.create, FakeFile);
  getDirectoryHandle = (name: string, options?: { create?: boolean }) => this.item(name, options?.create, FakeFolder);
  async removeEntry(name: string, options?: { recursive?: boolean }) {
    const there = this.items.get(name);
    if (!there) throw notFound();
    if (there instanceof FakeFolder && options?.recursive) {
      // Deleting a folder is not one step: a closed tab can leave half of it.
      for (const inside of [...there.items.keys()]) await there.removeEntry(inside, options);
    }
    step();
    this.items.delete(name);
  }
  async *values() {
    yield* [...this.items.values()];
  }
}

const used = (folder: FakeFolder): number =>
  [...folder.items.values()].reduce((n, item) => n + (item instanceof FakeFolder ? used(item) : item.data.length), 0);

/** Locks of one browser. A closed tab's locks end with it, so those are dropped in `reopen`. */
let queues = new Map<string, Promise<unknown>>();
const locks = {
  async request(name: string, options: { ifAvailable?: boolean }, work: (lock: object | null) => Promise<unknown>) {
    const before = queues.get(name);
    if (before && options.ifAvailable) return work(null);
    const run = (async () => {
      await before?.catch(() => undefined);
      return work({ name });
    })();
    queues.set(name, run);
    try {
      return await run;
    } finally {
      if (queues.get(name) === run) queues.delete(name);
    }
  },
};

let root = new FakeFolder("");
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: {
    locks,
    storage: {
      getDirectory: async () => root,
      estimate: async () => ({ usage: used(root), quota: disk.quota }),
      persist: async () => ++disk.persisted > 0,
    },
  },
});

/** A new tab on the same storage. */
function reopen() {
  disk.closeAt = Infinity;
  disk.steps = 0;
  queues = new Map();
  return createProjectStore();
}
const folders = () => [...((root.items.get("po3dgs-projects") as FakeFolder | undefined)?.items.values() ?? [])] as FakeFolder[];

beforeEach(() => {
  root = new FakeFolder("");
  Object.assign(disk, { quota: 1e9, persisted: 0 });
  reopen();
});

// ---- Projects -----------------------------------------------------------------------------

function cameras(photos = 3, masks = 1): SfmReconstruction {
  const bytes = (n: number, seed: number) => Uint8Array.from({ length: n }, (_, i) => i * seed);
  return {
    camerasBin: bytes(100, 3), imagesBin: bytes(200, 5), points3dBin: bytes(300, 7),
    stats: { total_images: photos + 1, registered_images: photos, num_points: 9, verified_pairs: 4, mean_reproj_error_px: 0.5, elapsed_ms: 1, missing: ["lost.jpg"], warnings: [] },
    cameras: [],
    imageNames: Array.from({ length: photos }, (_, i) => `p${i}.jpg`),
    imageBlobs: Array.from({ length: photos }, (_, i) => bytes(50 + i, i + 11)),
    maskNames: Array.from({ length: masks }, (_, i) => `p${i}.jpg`),
    maskBlobs: Array.from({ length: masks }, (_, i) => bytes(20 + i, i + 13)),
  };
}
const model = (n: number, seed = 1) => Uint8Array.from({ length: n }, (_, i) => i * seed);
const bytesOf = async (file: Blob | null) => file && new Uint8Array(await file.arrayBuffer());
/** A saved reconstruction with its photos read, as they come as references to the file. */
async function readSfm(saved: Promise<SfmReconstruction | null>) {
  const sfm = await saved;
  const read = (files: SfmReconstruction["imageBlobs"]) => Promise.all(files.map((file) => bytesOf(file as Blob)));
  return sfm && { ...sfm, imageBlobs: await read(sfm.imageBlobs), maskBlobs: await read(sfm.maskBlobs!) };
}
const numbers = { splats: 10, steps: 20, psnr: 30.5 };
const report = { steps: { matching: 12 }, trainMs: 5, training: [], refines: [], cameras: [1, 2, 3], up: null };

test("a project comes back as it was saved", async () => {
  const store = createProjectStore();
  assert.deepEqual(await store.list(), []);
  const sfm = cameras();
  const made = await store.create({ name: "Lobby", source: "video" }, sfm);
  assert.deepEqual([made.name, made.source, made.state, made.photos, made.splats], ["Lobby", "video", "cameras", 4, null]);
  assert.equal(disk.persisted, 1, "asks to keep the storage");
  assert.deepEqual(await readSfm(store.openSfm(made.id)), sfm);
  assert.deepEqual([await store.openModel(made.id), await store.openReport(made.id), await store.thumbnail(made.id)], [null, null, null]);

  const ply = model(5000);
  await store.saveModel(made.id, ply, numbers);
  assert.equal(ply.length, 5000, "the caller keeps the model");
  await store.saveReport(made.id, report);
  await store.saveThumbnail(made.id, new Blob(["picture"], { type: "image/jpeg" }));
  await store.rename(made.id, "ห้องโถง");

  const later = reopen();
  const [meta, ...others] = await later.list();
  assert.equal(others.length, 0);
  assert.deepEqual([meta.name, meta.state, meta.splats, meta.steps, meta.psnr], ["ห้องโถง", "trained", 10, 20, 30.5]);
  assert.ok(meta.updated >= made.created && meta.bytes > 5000 + 600 && meta.bytes <= used(root));
  assert.deepEqual(await bytesOf(await later.openModel(made.id)), ply);
  assert.deepEqual(await later.openReport(made.id), report);
  const image = await later.thumbnail(made.id);
  assert.deepEqual([image?.type, await image?.text()], ["image/jpeg", "picture"]);
  assert.deepEqual(await readSfm(later.openSfm(made.id)), sfm);
  const light = (await later.openCameras(made.id))!;
  assert.deepEqual([light.stats, light.cameras, light.points3dBin], [sfm.stats, sfm.cameras, sfm.points3dBin]);
  assert.deepEqual(light.photos.map((photo) => photo.name), sfm.imageNames);
  assert.deepEqual(await Promise.all(light.photos.map(bytesOf)), sfm.imageBlobs);

  await later.saveModel(made.id, model(100, 3), numbers);
  assert.deepEqual(await bytesOf(await later.openModel(made.id)), model(100, 3));
  assert.equal(folders()[0].items.size, 6, "the old model is gone");
  assert.deepEqual(await later.usage(), { used: used(root), quota: 1e9 });

  await later.remove(made.id);
  await later.remove(made.id);
  assert.deepEqual([await later.list(), folders().length, await later.openSfm(made.id)], [[], 0, null]);
  await assert.rejects(later.saveModel(made.id, ply, numbers), { name: "ProjectStorageError", code: "missing" });
  await assert.rejects(later.rename(made.id, "x"), { code: "missing" });
});

test("the newest project comes first, and saves at the same time all count", async () => {
  const store = createProjectStore();
  const ids: string[] = [];
  for (const name of ["a", "b", "c"]) {
    ids.push((await store.create({ name, source: "photos" }, cameras(1, 0))).id);
    await new Promise((done) => setTimeout(done, 2));
  }
  assert.deepEqual((await store.list()).map((p) => p.name), ["c", "b", "a"]);
  await Promise.all([
    store.saveModel(ids[0], model(10), numbers), store.saveReport(ids[0], report),
    store.saveThumbnail(ids[0], new Blob(["x"], { type: "image/webp" })), store.rename(ids[0], "first"),
  ]);
  const [first] = await store.list();
  assert.deepEqual([first.name, first.state], ["first", "trained"]);
  assert.ok((await store.openReport(ids[0])) && (await store.openModel(ids[0])) && (await store.thumbnail(ids[0])));
});

/** Runs `work` again and again, with the tab closed one storage step later each time. */
async function closeAnywhere(prepare: () => Promise<void>, work: () => Promise<unknown>, check: (finished: boolean) => Promise<void>) {
  for (let at = 1; ; at++) {
    root = new FakeFolder("");
    reopen();
    await prepare();
    disk.steps = 0;
    disk.closeAt = at;
    const finished = await work().then(() => disk.steps < at, () => false);
    await check(finished);
    if (finished) return at;
  }
}

test("a tab closed at any moment of a first save leaves a whole project or none", async () => {
  const sfm = cameras();
  const moments = await closeAnywhere(
    async () => undefined,
    () => createProjectStore().create({ name: "new", source: "photos" }, sfm),
    async (finished) => {
      const store = reopen();
      const list = await store.list();
      if (finished) assert.equal(list.length, 1);
      for (const { id } of list) assert.deepEqual(await readSfm(store.openSfm(id)), sfm);
      assert.equal(folders().length, list.length, "nothing half-written is left");
    }
  );
  assert.ok(moments > 10);
});

test("a tab closed at any moment of replacing a model leaves the old one or the new one", async () => {
  let id = "";
  const seen = new Set<string>();
  await closeAnywhere(
    async () => {
      const store = createProjectStore();
      ({ id } = await store.create({ name: "p", source: "photos" }, cameras()));
      await store.saveModel(id, model(1000), { splats: 1, steps: 1, psnr: 1 });
    },
    () => createProjectStore().saveModel(id, model(2000, 3), { splats: 2, steps: 2, psnr: 2 }),
    async (finished) => {
      const store = reopen();
      const [meta] = await store.list();
      const ply = await bytesOf(await store.openModel(id));
      assert.deepEqual(ply, meta.splats === 1 ? model(1000) : model(2000, 3));
      if (finished) assert.equal(meta.splats, 2);
      assert.equal(folders()[0].items.size, 4, "no other file is left");
      seen.add(String(meta.splats));
    }
  );
  assert.deepEqual([...seen].sort(), ["1", "2"]);
});

test("a tab closed at any moment of deleting leaves the project or nothing", async () => {
  let id = "";
  await closeAnywhere(
    async () => void ({ id } = await createProjectStore().create({ name: "p", source: "photos" }, cameras())),
    () => createProjectStore().remove(id),
    async (finished) => {
      const store = reopen();
      const list = await store.list();
      if (finished) assert.equal(list.length, 0);
      for (const project of list) assert.ok(await store.openSfm(project.id));
      assert.equal(folders().length, list.length);
    }
  );
});

test("without room nothing is lost, and the error says how much is missing", async () => {
  const store = createProjectStore();
  const { id } = await store.create({ name: "p", source: "photos" }, cameras());
  await store.saveModel(id, model(1000), numbers);
  disk.quota = used(root) + 500;
  const full = async (work: Promise<unknown>, needed: number) => {
    const error = await work.then(() => assert.fail("this cannot fit"), (e: unknown) => e);
    assert.ok(error instanceof ProjectStorageError);
    assert.deepEqual([error.code, error.needed], ["quota", needed]);
    assert.ok(error.free !== undefined && error.free <= 500);
  };
  await full(store.saveModel(id, model(5000), numbers), 5000);
  await full(store.create({ name: "q", source: "photos" }, { ...cameras(), points3dBin: model(3000) }), 100 + 200 + 3000 + 153 + 20);

  // The browser's estimate can be wrong, so that the write itself fails: also that of project.json.
  const { estimate } = navigator.storage;
  navigator.storage.estimate = async () => ({ usage: 0, quota: 1e9 });
  for (const room of [10, 200, 900, 1300]) {
    disk.quota = used(root) + room;
    await assert.rejects(store.saveModel(id, model(1000, 3), numbers), { code: "quota" });
    assert.deepEqual(await bytesOf(await store.openModel(id)), model(1000), `${room} bytes left`);
    await assert.rejects(store.create({ name: "q", source: "photos" }, { ...cameras(), points3dBin: model(2000) }), { code: "quota" });
    const names = (await reopen().list()).map((p) => p.name);
    assert.deepEqual([names, folders().length, folders()[0].items.size], [["p"], 1, 4]);
  }
  navigator.storage.estimate = estimate;
});

test("broken folders never hide the others, and what a newer app wrote is kept", async () => {
  const store = createProjectStore();
  await store.create({ name: "good", source: "photos" }, cameras());
  const projects = root.items.get("po3dgs-projects") as FakeFolder;
  const put = async (folder: string, name: string, text: string) => {
    (await (await projects.getDirectoryHandle(folder, { create: true })).getFileHandle(name, { create: true })).data = new Uint8Array(Buffer.from(text));
  };
  await put("half", "cameras-1.bin", "abc");
  await put("begun", "project.json", "");
  await put("newer", "project.json", JSON.stringify({ format: 2, meta: { id: "newer" } }));
  await put("garbled", "project.json", "{");
  await projects.getFileHandle("stray", { create: true });
  assert.deepEqual((await store.list()).map((p) => p.name), ["good"]);
  assert.deepEqual((await reopen().list()).map((p) => p.name), ["good"]);
  assert.deepEqual([...projects.items.keys()].filter((n) => n.length < 10).sort(), ["garbled", "newer", "stray"]);
});

test("a project that another tab is saving is not cleared away", async () => {
  let go = () => {};
  const waiting = new Promise<void>((done) => (go = done));
  const writing = createProjectStore();
  const { createWritable } = FakeFile.prototype;
  FakeFile.prototype.createWritable = async function () {
    await waiting;
    return createWritable.call(this);
  };
  const saving = writing.create({ name: "slow", source: "photos" }, cameras());
  while (!folders().length) await new Promise((done) => setImmediate(done));
  assert.deepEqual(await createProjectStore().list(), []);
  go();
  const { id } = await saving;
  FakeFile.prototype.createWritable = createWritable;
  assert.ok(await createProjectStore().openSfm(id));
});

test("a truncated file is reported", async () => {
  const store = createProjectStore();
  const { id } = await store.create({ name: "p", source: "photos" }, cameras());
  await store.saveModel(id, model(1000), numbers);
  const file = [...folders()[0].items.values()].find((item) => item.name.startsWith("model-")) as FakeFile;
  file.data = file.data.slice(0, 10);
  await assert.rejects(store.openModel(id), { code: "damaged" });
  assert.ok(await store.openSfm(id));
});

test("without storage the error says so", async () => {
  const { getDirectory } = navigator.storage;
  navigator.storage.getDirectory = async () => {
    throw new DOMException("private mode", "SecurityError");
  };
  await assert.rejects(createProjectStore().list(), { code: "unsupported" });
  navigator.storage.getDirectory = getDirectory;
});

// ---- The session from before ----------------------------------------------------------------

test("the session saved by earlier versions becomes a project, once", async () => {
  const sfm = cameras(4, 2);
  assert.ok(await saveSfmSessionToOpfs(sfm, "lobby.mp4"));
  const saved = await getOpfsSessionMeta();
  const store = createProjectStore();
  const [project, ...others] = await store.list();
  assert.equal(others.length, 0);
  assert.deepEqual([project.name, project.source, project.state], ["lobby.mp4", "video", "cameras"]);
  assert.equal(new Date(project.created).toISOString(), saved?.savedAtIso);
  assert.deepEqual(await readSfm(store.openSfm(project.id)), sfm);
  assert.equal(await getOpfsSessionMeta(), null, "the session is not kept twice");

  // Deleted means deleted, and the old functions go on working until the app no longer uses them.
  await store.remove(project.id);
  assert.deepEqual(await reopen().list(), []);
  assert.ok(await saveSfmSessionToOpfs(sfm, "24 photos"));
  assert.deepEqual((await loadSfmSessionFromOpfs())?.sfm, sfm);
  assert.deepEqual((await reopen().list()).map((p) => p.source), ["photos"]);
});

test("a tab closed at any moment of taking over the session loses nothing", async () => {
  const sfm = cameras(2, 1);
  await closeAnywhere(
    async () => void (await saveSfmSessionToOpfs(sfm, "2 photos")),
    () => createProjectStore().list(),
    async () => {
      const store = reopen();
      const list = await store.list();
      assert.equal(list.length, 1);
      assert.deepEqual(await readSfm(store.openSfm(list[0].id)), sfm);
    }
  );
});

test("the session stays where it is when it cannot be taken over", async () => {
  const sfm = cameras();
  await saveSfmSessionToOpfs(sfm, "3 photos");
  disk.quota = used(root) + 100;
  assert.deepEqual(await createProjectStore().list(), []);
  assert.deepEqual((await loadSfmSessionFromOpfs())?.sfm, sfm);
  disk.quota = 1e9;
  assert.equal((await reopen().list()).length, 1);

  // Half a session, as when the tab was closed while the old version saved it.
  await saveSfmSessionToOpfs(sfm, "3 photos");
  const session = root.items.get("po3dgs-web-session-v2") as FakeFolder;
  ((session.items.get("images") as FakeFolder).items.get("img_2.bin") as FakeFile).data = new Uint8Array(0);
  assert.equal((await reopen().list()).length, 1);
  assert.ok(root.items.has("po3dgs-web-session-v2"));
});

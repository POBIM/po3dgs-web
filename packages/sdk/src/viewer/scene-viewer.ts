// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app, src/viewer/mod.rs (f4d9086); see NOTICE.
import type { MapSnapshot } from "../pipeline";
import {
  FIELD_OF_VIEW,
  OrbitCamera,
  add,
  axesOf,
  distance,
  dot,
  horizonLine,
  photoPose,
  pictureIn,
  project,
  rayThrough,
  rollOf,
  rolled,
  type Pose,
  type Vec3,
} from "./camera";
import { pickPoint, positionsOf, robustBounds, wordsOf, type Bounds } from "./cloud";
import { attachControls, type Controls } from "./controls";
import { FLOATS_PER_CAMERA, FLOATS_PER_LINE, Renderer, Target, type Frame, type GpuCloud, type Scene } from "./renderer";
import type { SortRequest, SortResponse } from "./sort.worker";
import {
  VIEWER_DEFAULTS,
  type CameraPhoto,
  type CameraView,
  type CaptureOptions,
  type SceneViewer,
  type SplatCloud,
  type ViewerOptions,
  type ViewerPreset,
} from "./types";
import { workerName } from "../resources/names";

const BACKDROPS: Record<ViewerOptions["backdrop"], readonly [top: Vec3, bottom: Vec3]> = {
  studio: [[0.24, 0.22, 0.2], [0.08, 0.07, 0.06]],
  daylight: [[0.62, 0.74, 0.86], [0.93, 0.92, 0.88]],
  paper: [[1, 1, 1], [0.96, 0.94, 0.91]],
};
const TEAL = [0.31, 0.82, 0.773] as const;

/** New cameras light up for a while. */
const GLOW_MS = 2500;
const GLOW_FRAME_MS = 50;
const PULSE_MS = 650;
/** The view counts as at rest this long after it last moved. */
const REST_MS = 140;
/** Splats go to the graphics card in pieces, so that no frame has to wait for all of them. */
const UPLOAD_WORDS = 1 << 20;
/** More pixels than this cost time and show nothing more. */
const MAX_PIXELS = 4.5e6;
/** A moving view is drawn with fewer pixels when a frame takes longer than this. */
const SLOW_FRAME_MS = 20;
const MIN_SCALE = 0.5;
const MAX_FRAMES_WAITING = 2;
/** How long to wait before each try to get the graphics card back. */
const RESTART_MS = [300, 1000, 3000];
/** A card lost more often than this in a minute is not tried again without being asked. */
const MAX_LOSSES = 3;

interface LoadedCloud {
  id: number;
  gpu: GpuCloud;
  words: Uint32Array;
  bounds: Bounds;
  sortedFor: Vec3;
}

interface Motion {
  from: OrbitCamera;
  to: OrbitCamera;
  keep: "target" | "eye";
  started: number;
  duration: number;
  /** Tilt of the view at the start and at the end. */
  roll: [from: number, to: number];
}

/** Lets input and painting run; timers would be slowed down in a hidden tab. */
function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      resolve();
    };
    port2.postMessage(null);
  });
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
/** The short way round. */
const turn = (angle: number) => angle - 2 * Math.PI * Math.round(angle / (2 * Math.PI));
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const sameDirection = (a: Vec3, b: Vec3) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

class Viewer implements SceneViewer {
  onPick: SceneViewer["onPick"] = null;
  onOptions: SceneViewer["onOptions"] = null;
  onCameraView: SceneViewer["onCameraView"] = null;
  onDevice: SceneViewer["onDevice"] = null;

  private options: ViewerOptions = { ...VIEWER_DEFAULTS };
  private camera = new OrbitCamera();
  private motion: Motion | null = null;
  /** Tilt that `camera` does not have: the view is on its way to or from the camera of a photo. */
  private roll = 0;
  /** The view turned at once, so the splats must be sorted for it before it is drawn. */
  private jumped = false;
  /** The view goes with the growing scene until the user moves it. */
  private follow = true;
  /** Something has been drawn, so that a change of view is a movement and not a first look. */
  private opened = false;

  private map: MapSnapshot | null = null;
  private mapChanged = false;
  private mapBounds: Bounds | null = null;
  /** By photo: when its camera first appeared. */
  private arrived = new Map<number, number>();
  private glowUntil = 0;
  private selected = -1;
  /** The camera looked through, and its photo: the map may get cameras before it. */
  private through: { camera: number; photo: number } | null = null;
  private split = 0.5;
  private photo: CameraPhoto | null = null;
  private photoChanged = false;
  private told: CameraView | null = null;
  private pivot: { at: Vec3; since: number } | null = null;

  private source: SplatCloud | null = null;
  private sourceChanged = false;
  private cloud: LoadedCloud | null = null;
  /** The cloud on its way to the screen; the newest one follows when it is there. */
  private loading: { id: number; done: Promise<void> } | null = null;
  private ids = 0;

  private readonly worker: Worker;
  private readonly tickets = new Map<number, (order: SortResponse["order"]) => void>();
  private ticket = 0;
  private sorting = false;
  private spareOrder: Uint32Array<ArrayBuffer> | null = null;

  private readonly context: GPUCanvasContext;
  private readonly controls: Controls;
  private readonly observers: Array<{ disconnect(): void }> = [];
  private readonly clock = performance.now();
  private size = { css: [0, 0], pixels: [0, 0] };
  private onScreen = true;
  private disposed = false;
  /** Set while there is no graphics card to draw with. */
  private lost = false;
  private restarting: Promise<void> | null = null;
  private attempt = 0;
  private losses: number[] = [];

  private frame = 0;
  private timer = 0;
  private sceneDirty = true;
  private overDirty = true;
  private lastFrame = 0;
  private lastMove = -Infinity;
  private framesWaiting = 0;
  /** Share of the full width and height at which a moving view is drawn. */
  private scale = 1;
  private targets: { full: Target | null; fast: Target | null; drawn: Target | null } = { full: null, fast: null, drawn: null };

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private renderer: Renderer
  ) {
    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("This browser cannot draw in 3D: WebGPU is missing or turned off.");
    this.context = context;
    this.useRenderer(renderer);
    this.worker = new Worker(new URL("./sort.worker.ts", import.meta.url), { type: "module", name: workerName("sort") });
    this.worker.onmessage = ({ data }: MessageEvent<SortResponse>) => {
      this.tickets.get(data.ticket)?.(data.order);
      this.tickets.delete(data.ticket);
    };

    this.controls = attachControls(canvas, {
      drag: this.drag,
      pinch: (dx, dy, factor) => {
        this.leave(0);
        if (this.options.tool === "fly") this.setCamera(this.camera.pan(dx, dy, this.height, this.flyStep).fly(Math.log(factor) * this.flyStep, 0, 0));
        else this.setCamera(this.camera.pan(dx, dy, this.height).zoom(Math.log(factor)));
      },
      scroll: (amount, fast) => {
        this.leave(0);
        if (this.options.tool === "fly") this.setCamera(this.camera.fly(-amount * 0.0025 * (fast ? 2.5 : 1) * this.flyStep, 0, 0));
        else this.setCamera(this.camera.zoom(-amount * 0.0015));
      },
      click: this.click,
      doubleClick: (x, y) => {
        if (this.through) return this.leaveCamera();
        const point = this.options.tool === "pick" ? this.pointAt(x, y) : null;
        if (point) this.turnAround(point, 0.55);
        else this.showAll();
      },
      hover: (x, y) => this.setCursor(this.cameraAt(x, y, 14) !== null),
      key: this.key,
    });

    const resize = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      const exact = entry.devicePixelContentBoxSize?.[0];
      const pixels = exact ? [exact.inlineSize, exact.blockSize] : [width * devicePixelRatio, height * devicePixelRatio].map(Math.round);
      const shrink = Math.min(1, Math.sqrt(MAX_PIXELS / Math.max(1, pixels[0] * pixels[1])));
      this.size = { css: [width, height], pixels: pixels.map((v) => Math.max(1, Math.round(v * shrink))) };
      this.redraw();
    });
    try {
      resize.observe(canvas, { box: "device-pixel-content-box" });
    } catch {
      resize.observe(canvas);
    }
    const intersection = new IntersectionObserver((entries) => {
      this.onScreen = entries[entries.length - 1].isIntersecting;
      this.schedule();
    });
    intersection.observe(canvas);
    const shown = () => {
      // A computer that was asleep may have its graphics card back by now.
      if (this.lost && !this.restarting && !document.hidden) this.restart();
      this.schedule();
    };
    document.addEventListener("visibilitychange", shown);
    this.observers.push(resize, intersection, { disconnect: () => document.removeEventListener("visibilitychange", shown) });
    this.setCursor(false);
  }

  // ---- The graphics card ---------------------------------------------------------------

  private useRenderer(renderer: Renderer): void {
    this.renderer = renderer;
    this.context.configure({ device: renderer.device, format: renderer.format, alphaMode: "opaque" });
    void renderer.device.lost.then(() => {
      if (this.disposed || this.renderer !== renderer) return;
      const now = performance.now();
      this.losses = [...this.losses.filter((at) => now - at < 60_000), now];
      this.begin(this.losses.length <= MAX_LOSSES ? RESTART_MS : []);
    });
  }

  restart(): void {
    if (!this.lost || this.restarting || this.disposed) return;
    this.losses = [];
    this.begin([0, ...RESTART_MS]);
  }

  private begin(waits: number[]): void {
    const attempt = ++this.attempt;
    const done = this.recover(waits, () => !this.disposed && attempt === this.attempt)
      .catch((err) => {
        console.error("The 3D view could not start again", err);
        return false;
      })
      .then((back) => {
        // The card may have been lost once more by now, and then that attempt reports.
        if (this.disposed || attempt !== this.attempt) return;
        this.restarting = null;
        this.onDevice?.(back ? "ready" : "stopped");
      });
    this.restarting = done;
  }

  /** The graphics card dropped everything, e.g. after sleep or a driver update: start over. */
  private async recover(waits: number[], current: () => boolean): Promise<boolean> {
    this.lost = true;
    this.targets = { full: null, fast: null, drawn: null };
    if (this.cloud) this.post({ type: "drop", cloud: this.cloud.id });
    this.cloud = null;
    this.loading = null;
    this.framesWaiting = 0;
    this.onDevice?.("lost");
    for (const wait of waits) {
      await sleep(wait);
      const renderer = current() ? await Renderer.create().catch(() => null) : null;
      if (renderer && current()) {
        this.useRenderer(renderer);
        this.lost = false;
        await this.reload();
        return true;
      }
      renderer?.device.destroy();
      if (!current()) break;
    }
    return false;
  }

  /** Bring everything to a new graphics card; done when it is there, also while no page shows it. */
  private async reload(): Promise<void> {
    this.mapChanged = this.map !== null;
    this.sourceChanged = this.source !== null;
    this.photoChanged = this.photo !== null;
    this.applyMap(performance.now());
    this.applySplats();
    await this.loading?.done;
    this.redraw();
  }

  // ---- What is shown -------------------------------------------------------------------

  setOptions(options: Partial<ViewerOptions>): void {
    const old = this.options;
    const next = { ...old, ...options };
    if ((Object.keys(next) as Array<keyof ViewerOptions>).every((key) => next[key] === old[key])) return;
    next.splatScale = clamp(next.splatScale, 0.1, 1.5);
    next.cameraScale = clamp(next.cameraScale, 0.02, 5);
    next.flySpeed = clamp(next.flySpeed, 0.1, 10);
    this.options = next;
    if (next.tool !== old.tool) {
      this.pivot = null;
      this.setCursor(false);
    }
    this.redraw();
  }

  setMap(map: MapSnapshot | null): void {
    if (map === this.map) return;
    this.map = map;
    this.mapChanged = true;
    this.forgetWhenEmpty();
    this.redraw();
  }

  setSplats(splats: SplatCloud | null): void {
    const source = splats && splats.count > 0 ? splats : null;
    if (source === this.source) return;
    this.source = source;
    this.sourceChanged = true;
    this.forgetWhenEmpty();
    this.redraw();
  }

  /** The next scene is another one, so it gets a first view of its own. */
  private forgetWhenEmpty(): void {
    if (this.map || this.source) return;
    this.camera = new OrbitCamera();
    this.motion = null;
    this.roll = 0;
    this.through = null;
    this.setCursor(false);
    this.report();
    this.follow = true;
    this.opened = false;
    this.selected = -1;
    this.pivot = null;
    this.arrived.clear();
    this.glowUntil = 0;
  }

  /** Bring the newest map to the graphics card. Left for later while nothing is on screen. */
  private applyMap(now: number): void {
    if (!this.mapChanged) return;
    this.mapChanged = false;
    const { map, renderer } = this;
    const cameras = map?.photos.length ?? 0;
    renderer.setPoints(map?.points ?? new Float32Array(0), map?.colors ?? new Uint8Array(0));
    if (this.selected >= cameras) this.selected = -1;
    if (this.through) {
      const camera = map?.photos.indexOf(this.through.photo) ?? -1;
      if (camera >= 0) this.through.camera = this.selected = camera;
      else {
        this.release(false);
        this.go(this.camera.with({ fov: FIELD_OF_VIEW }), "eye", 250);
      }
    }

    const data = new Float32Array(cameras * FLOATS_PER_CAMERA);
    const first = this.arrived.size === 0;
    let [lo, hi]: [Vec3, Vec3] = [[Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]];
    for (let i = 0; map && i < cameras; i++) {
      const photo = map.photos[i];
      let since = this.arrived.get(photo);
      if (since === undefined) {
        since = first ? -Infinity : now;
        this.arrived.set(photo, since);
        if (!first) this.glowUntil = now + GLOW_MS;
      }
      const pose = map.poses.subarray(i * 7, i * 7 + 7);
      data.set(pose, i * FLOATS_PER_CAMERA);
      data.set(map.fov.subarray(i * 2, i * 2 + 2), i * FLOATS_PER_CAMERA + 7);
      data[i * FLOATS_PER_CAMERA + 9] = since === -Infinity ? -1e6 : this.seconds(since);
      lo = [Math.min(lo[0], pose[0]), Math.min(lo[1], pose[1]), Math.min(lo[2], pose[2])];
      hi = [Math.max(hi[0], pose[0]), Math.max(hi[1], pose[1]), Math.max(hi[2], pose[2])];
    }
    renderer.setCameras(data);

    if (cameras >= 2) {
      // The path of the cameras is what matters; points have outliers.
      const pad = Math.max(distance(lo, hi), 1e-3) * 0.35;
      const inside = this.mapBounds && lo.every((v, k) => v >= this.mapBounds!.lo[k]) && hi.every((v, k) => v <= this.mapBounds!.hi[k]);
      if (!inside || first) this.mapBounds = { lo: add(lo, [pad, pad, pad], -1), hi: add(hi, [pad, pad, pad]) };
      if (!this.cloud && this.follow && (!inside || first)) this.go(this.framed(this.mapBounds!), "target", 400);
    } else {
      this.mapBounds = map ? robustBounds(map.points, 3) : null;
      if (this.mapBounds && !this.cloud && this.follow) this.go(this.framed(this.mapBounds), "target", 400);
    }
    const up = map?.up ?? null;
    const [from, to] = [this.camera.up, up ?? new OrbitCamera().up];
    if (map && distance(from, to) > 1e-4) {
      if (this.follow && !this.cloud) this.go((this.motion?.to ?? this.camera).with({ up: to }), "target", 0);
      else this.camera = this.camera.level(up);
    }
  }

  /** Send the newest splats to the graphics card and show them once they are there and in order. */
  private applySplats(): void {
    const { source } = this;
    // One after the other: on a slow machine each would otherwise be dropped for the next.
    if (!this.sourceChanged || (source && this.loading)) return;
    this.sourceChanged = false;
    if (source) {
      const id = ++this.ids;
      const done = this.load(id, source)
        .catch((err) => console.error("The splats could not be shown", err))
        .then(() => {
          if (this.loading?.id === id) this.loading = null;
          this.redraw();
        });
      this.loading = { id, done };
      return;
    }
    this.loading = null;
    if (this.cloud) {
      this.dropCloud(this.cloud);
      this.cloud = null;
    }
  }

  private dropCloud({ id, gpu }: Pick<LoadedCloud, "id" | "gpu">): void {
    gpu.splats.destroy();
    gpu.order.destroy();
    this.post({ type: "drop", cloud: id });
  }

  private async load(id: number, source: SplatCloud): Promise<void> {
    const { renderer } = this;
    const { device } = renderer;
    const count = Math.min(source.count, Math.floor(source.data.length / 32), renderer.maxSplats);
    const words = wordsOf({ ...source, count });
    device.pushErrorScope("out-of-memory");
    const gpu = renderer.createCloud(count);
    const noRoom = device.popErrorScope().catch(() => null);
    const current = () => this.loading?.id === id && this.renderer === renderer;
    for (let at = 0; at < words.length; at += UPLOAD_WORDS) {
      device.queue.writeBuffer(gpu.splats, at * 4, words, at, Math.min(UPLOAD_WORDS, words.length - at));
      await nextTask();
      if (!current()) return this.dropCloud({ id, gpu });
    }
    // Training may have taken all the memory. The splats on screen stay until there is room.
    if (await noRoom) return this.dropCloud({ id, gpu });
    const positions = positionsOf(words);
    const bounds = robustBounds(positions, 3)!;
    await nextTask();
    this.post({ type: "cloud", cloud: id, positions }, [positions.buffer]);
    const sortedFor = this.pose.forward;
    const order = await this.sorted(id, sortedFor);
    if (!current() || !order) return this.dropCloud({ id, gpu });
    device.queue.writeBuffer(gpu.order, 0, order);
    this.spareOrder = order;

    const old = this.cloud;
    this.cloud = { id, gpu, words, bounds, sortedFor };
    if (old) this.dropCloud(old);
    // The first splats open the view; after that it is the user's.
    else if (this.follow) this.go(this.openingView(), "eye", 700);
  }

  // ---- Sorting -------------------------------------------------------------------------

  private post(message: SortRequest, transfer: Transferable[] = []): void {
    this.worker.postMessage(message, transfer);
  }

  private sorted(cloud: number, forward: Vec3): Promise<SortResponse["order"]> {
    const ticket = ++this.ticket;
    const order = this.spareOrder;
    this.spareOrder = null;
    return new Promise((resolve) => {
      this.tickets.set(ticket, resolve);
      this.post({ type: "sort", ticket, cloud, forward, order }, order ? [order.buffer] : []);
    });
  }

  /** Keep the order up with the view. Only the direction of the view matters, not the place. */
  private async sortForView(): Promise<void> {
    const { cloud } = this;
    if (this.sorting || !cloud || this.options.layer !== "splats") return;
    const { forward } = this.pose;
    if (sameDirection(forward, cloud.sortedFor)) return;
    this.sorting = true;
    const order = await this.sorted(cloud.id, forward);
    this.sorting = false;
    if (this.disposed) return;
    if (order && this.cloud === cloud) {
      this.renderer.device.queue.writeBuffer(cloud.gpu.order, 0, order);
      cloud.sortedFor = forward;
      this.redraw();
    } else if (this.jumped) this.redraw();
    this.spareOrder = order;
  }

  // ---- The view ------------------------------------------------------------------------

  private get height(): number {
    return Math.max(1, this.size.css[1]);
  }

  private get aspect(): number {
    return Math.max(1, this.size.css[0]) / this.height;
  }

  private get bounds(): Bounds | null {
    return this.cloud?.bounds ?? this.mapBounds;
  }

  private get radius(): number {
    return this.bounds ? Math.max(distance(this.bounds.lo, this.bounds.hi) / 2, 1e-3) : this.camera.distance;
  }

  /** How far one second of flying goes. */
  private get flyStep(): number {
    return this.radius * 0.35 * this.options.flySpeed;
  }

  private framed({ lo, hi }: Bounds, aspect = this.aspect): OrbitCamera {
    return (this.motion?.to ?? this.camera).frame(lo, hi, aspect);
  }

  private lookThrough(index: number, reach: number): OrbitCamera {
    const { poses } = this.map!;
    const at = index * 7;
    const { forward } = axesOf(poses[at + 3], poses[at + 4], poses[at + 5], poses[at + 6]);
    return this.camera.lookAlong([poses[at], poses[at + 1], poses[at + 2]], forward, this.radius * reach);
  }

  /**
   * The view a scene opens with. A trained model opens from where its first level photo was taken:
   * a room seen from outside shows only its walls.
   */
  private openingView(): OrbitCamera {
    const { cloud, map, bounds } = this;
    if (cloud && map && map.photos.length > 0) {
      const { up } = this.camera;
      const level = [...map.photos.keys()].find((i) => {
        const at = i * 7 + 3;
        const { forward } = axesOf(map.poses[at], map.poses[at + 1], map.poses[at + 2], map.poses[at + 3]);
        return Math.abs(dot(forward, up)) < 0.35;
      });
      return this.lookThrough(level ?? 0, 0.35).with({ fov: FIELD_OF_VIEW });
    }
    return bounds ? this.framed(bounds).preset("iso") : new OrbitCamera({ up: this.camera.up });
  }

  private setCamera(camera: OrbitCamera): void {
    this.camera = camera;
    this.motion = null;
    this.roll = 0;
    this.jumped = false;
    this.follow = false;
    this.redraw();
  }

  private get pose(): Pose {
    const { through, map } = this;
    return through && map && !this.motion ? this.photoPose(through.camera) : rolled(this.camera.pose(), this.roll);
  }

  private slope(camera: number): Float32Array {
    return this.map!.fov.subarray(camera * 2, camera * 2 + 2);
  }

  private photoPose(camera: number, aspect = this.aspect): Pose {
    return photoPose(this.map!.poses.subarray(camera * 7, camera * 7 + 7), this.slope(camera), aspect);
  }

  private go(to: OrbitCamera, keep: Motion["keep"], duration: number, roll = 0): void {
    const still = !this.opened || duration === 0 || matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (still) {
      this.camera = to;
      this.motion = null;
      this.roll = roll;
    } else {
      const tilt: Motion["roll"] = [this.roll, this.roll + turn(roll - this.roll)];
      this.motion = { from: this.camera, to, keep, started: performance.now(), duration, roll: tilt };
    }
    this.jumped = still;
    this.redraw();
  }

  look(at: ViewerPreset | { camera: number }): void {
    this.applyMap(performance.now());
    if (typeof at === "string") {
      this.follow = false;
      this.release();
      const { bounds } = this;
      this.go((bounds ? this.framed(bounds) : this.camera).preset(at), "target", 450);
      return;
    }
    if (this.map && at.camera >= 0 && at.camera < this.map.photos.length) this.enter(at.camera, 500);
  }

  // ---- Looking through a camera --------------------------------------------------------

  private enter(camera: number, duration: number): void {
    this.follow = false;
    this.pivot = null;
    this.selected = camera;
    this.through = { camera, photo: this.map!.photos[camera] };
    const pose = this.photoPose(camera);
    const to = this.lookThrough(camera, 0.15).with({ fov: 2 * Math.atan(0.5 / pose.focal) });
    this.go(to, "eye", duration, rollOf(pose, to.pose()));
    this.setCursor(false);
    this.report();
  }

  step(by: 1 | -1): void {
    this.applyMap(performance.now());
    const { through, map } = this;
    if (!through || !map) return;
    const inOrder = [...map.photos.keys()].sort((a, b) => map.photos[a] - map.photos[b]);
    const count = inOrder.length;
    this.enter(inOrder[(inOrder.indexOf(through.camera) + by + count) % count], 0);
  }

  leaveCamera(): void {
    this.leave(250);
  }

  /** To the upright normal view from the same place; at once when the user already moves it. */
  private leave(duration: number): void {
    if (!this.through) return;
    this.release();
    this.go(this.camera.with({ fov: FIELD_OF_VIEW }), "eye", duration);
  }

  /** No longer look through a camera; `camera` then stands where it does, as the map has it now. */
  private release(placed = true): void {
    const { through } = this;
    if (!through) return;
    if (placed && !this.motion) this.camera = this.lookThrough(through.camera, 0.15).with({ fov: this.camera.fov });
    this.motion = null;
    this.through = null;
    this.selected = -1;
    this.setCursor(false);
    this.report();
  }

  setSplit(split: number): void {
    const next = clamp(split, 0, 1);
    if (next === this.split) return;
    this.split = next;
    this.report();
    this.overDirty = true;
    this.schedule();
  }

  private splitAt(x: number): void {
    const { left, width } = pictureIn(this.slope(this.through!.camera), this.size.css[0], this.height);
    this.setSplit((x - left) / width);
  }

  setPhoto(photo: CameraPhoto | null): void {
    if (photo === this.photo) return;
    this.photo = photo;
    this.photoChanged = true;
    this.overDirty = true;
    this.schedule();
  }

  /** The photo for the current camera over the left part of its picture, in a canvas of this size. */
  private frameFor(width: number, height: number, now: number): Frame | null {
    const { through, map, motion, photo } = this;
    if (!through || !map) return null;
    const slope = this.slope(through.camera);
    const ready = photo?.photo === through.photo && !motion;
    return {
      picture: pictureIn(slope, width, height),
      slope,
      split: ready ? this.split : 0,
      k: photo?.k ?? 0,
      shade: motion ? clamp((now - motion.started) / motion.duration, 0, 1) : 1,
    };
  }

  private report(): void {
    const { through, map, told, split } = this;
    const arrived = !this.motion;
    let view: CameraView | null = null;
    if (through && map) {
      const picture = pictureIn(this.slope(through.camera), this.size.css[0], this.height);
      view = { camera: through.camera, picture, split, arrived };
    }
    const same =
      view === told ||
      (view && told && view.camera === told.camera && split === told.split && arrived === told.arrived &&
        (["left", "top", "width", "height"] as const).every((key) => view.picture[key] === told.picture[key]));
    if (same) return;
    this.told = view;
    this.onCameraView?.(view);
  }

  reset(): void {
    this.applyMap(performance.now());
    this.pivot = null;
    this.release();
    this.selected = -1;
    this.go(this.openingView(), this.cloud ? "eye" : "target", 450);
    this.follow = true;
  }

  /** All of the scene, from the side it is seen from now. */
  private showAll(): void {
    this.release();
    this.pivot = null;
    this.follow = false;
    if (this.bounds) this.go(this.framed(this.bounds), "target", 450);
  }

  private turnAround(point: Vec3, closer: number): void {
    const { eye } = this.camera;
    const ahead = add(point, eye, -1);
    const reach = Math.max(distance(point, eye), 1e-3);
    this.follow = false;
    this.pivot = { at: point, since: performance.now() };
    const to = this.camera.lookAlong(add(point, ahead, -closer), ahead, reach * closer);
    this.go(to, "eye", 220);
  }

  // ---- Input ---------------------------------------------------------------------------

  private drag = (dx: number, dy: number, how: "main" | "other" | "touch", x: number): void => {
    if (this.through) {
      if (how !== "other") return this.splitAt(x);
      this.leave(0);
    }
    const { camera, height } = this;
    this.canvas.style.cursor = "grabbing";
    if (this.options.tool === "fly") this.setCamera(how === "main" ? camera.pan(dx, dy, height, this.flyStep) : camera.look(dx, dy));
    else this.setCamera(how === "other" ? camera.pan(dx, dy, height) : camera.orbit(dx, dy));
  };

  private click = (x: number, y: number, { alt, touch }: { alt: boolean; touch: boolean }): void => {
    if (this.through) return this.splitAt(x);
    const camera = alt ? null : this.cameraAt(x, y, touch ? 24 : 14);
    if (camera === null) {
      const point = this.options.tool === "pick" || alt ? this.pointAt(x, y) : null;
      if (point) this.turnAround(point, 1);
      if (this.selected >= 0) {
        this.selected = -1;
        this.redraw();
      }
    }
    this.onPick?.(camera);
  };

  private key = (code: string): boolean => {
    if (this.through && (code === "ArrowLeft" || code === "ArrowRight")) this.step(code === "ArrowLeft" ? -1 : 1);
    else if (this.through && code === "Escape") this.leaveCamera();
    else if (code === "KeyF") this.showAll();
    else if (code === "Home") this.reset();
    else if (code === "BracketLeft" || code === "BracketRight") {
      this.setOptions({ flySpeed: this.options.flySpeed * (code === "BracketLeft" ? 0.8 : 1.25) });
      this.onOptions?.(this.options);
    } else {
      this.schedule();
      return false;
    }
    return true;
  };

  /** Move with the keys that are held; false when there are none. */
  private moveByKeys(seconds: number): boolean {
    const { held, shift } = this.controls;
    if (held.size === 0) return false;
    if (this.through) {
      // There the arrows go from camera to camera. The other keys move on from its place.
      if ([...held].every((code) => code.startsWith("Arrow"))) return false;
      this.leave(0);
    }
    const along = (more: string, less: string) => Number(held.has(more)) - Number(held.has(less));
    const step = seconds * (shift ? 2.5 : 1) * this.flyStep;
    const [forward, right, up] = [along("KeyW", "KeyS"), along("KeyD", "KeyA"), along("KeyE", "KeyQ")];
    const [x, y] = [along("ArrowRight", "ArrowLeft"), along("ArrowDown", "ArrowUp")];
    const zoom = along("Equal", "Minus") + along("NumpadAdd", "NumpadSubtract");
    let { camera } = this;
    if (forward || right || up) camera = camera.fly(forward * step, right * step, up * step);
    if (x || y) {
      const pixels = 260 * seconds;
      if (this.options.tool === "fly") camera = camera.look(-x * pixels, -y * pixels);
      else if (shift) camera = camera.pan(-x * pixels, -y * pixels, this.height);
      else camera = camera.orbit(-x * pixels, -y * pixels);
    }
    if (zoom) camera = this.options.tool === "fly" ? camera.fly(zoom * step, 0, 0) : camera.zoom(zoom * 1.5 * seconds);
    if (camera === this.camera) return false;
    this.setCamera(camera);
    return true;
  }

  private setCursor(overCamera: boolean): void {
    const { tool } = this.options;
    this.canvas.style.cursor = this.through ? "ew-resize" : overCamera ? "pointer" : tool === "pick" ? "crosshair" : tool === "fly" ? "move" : "grab";
  }

  private cameraAt(x: number, y: number, within: number): number | null {
    const { map } = this;
    if (!map || !this.options.showCameras || this.through) return null;
    const { pose } = this;
    let found: number | null = null;
    let nearest = within;
    for (let i = 0; i < map.photos.length; i++) {
      const at = project([map.poses[i * 7], map.poses[i * 7 + 1], map.poses[i * 7 + 2]], pose, this.size.css[0], this.height);
      const away = at ? Math.hypot(at[0] - x, at[1] - y) : Infinity;
      if (away < nearest) {
        nearest = away;
        found = i;
      }
    }
    return found;
  }

  /** The surface under a pixel, or the depth of the last turning point where there is none. */
  private pointAt(x: number, y: number): Vec3 | null {
    const { pose } = this;
    const [width] = this.size.css;
    const { height } = this;
    const cloud = this.shownCloud;
    let hit: Vec3 | null = null;
    if (cloud) {
      const { words } = cloud;
      const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
      // Splats less than 15% opaque are haze, not a surface.
      hit = pickPoint(floats, 8, pose, width, height, x, y, (i) => words[i * 8 + 6] >>> 24 > 38);
    } else if (this.map) hit = pickPoint(this.map.points, 3, pose, width, height, x, y);
    if (hit) return hit;
    const ray = rayThrough(x, y, pose, width, height);
    return add(pose.eye, ray, this.camera.distance / Math.max(dot(ray, pose.forward), 1e-3));
  }

  // ---- Drawing -------------------------------------------------------------------------

  private get shownCloud(): LoadedCloud | null {
    return this.options.layer === "splats" ? this.cloud : null;
  }

  private seconds(at: number): number {
    return (at - this.clock) / 1000;
  }

  /** The scene or the view of it has changed. */
  private redraw(): void {
    this.sceneDirty = true;
    this.schedule();
  }

  private schedule = (): void => {
    if (this.frame || this.disposed || this.lost || document.hidden || !this.onScreen || this.size.css[0] < 1 || this.size.css[1] < 1) return;
    // The graphics card is behind, perhaps busy with training: `finished` goes on.
    if (this.framesWaiting >= MAX_FRAMES_WAITING) return;
    this.frame = requestAnimationFrame(this.draw);
  };

  private scheduleIn(ms: number): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      this.overDirty = true;
      this.schedule();
    }, ms);
  }

  /** The textures to blend in at a share of the full size. */
  private target(scale: number): Target {
    const kind = scale === 1 ? "full" : "fast";
    const [outWidth, outHeight] = this.size.pixels;
    const [width, height] = [outWidth, outHeight].map((v) => Math.max(1, Math.round(v * scale)));
    const old = this.targets[kind];
    if (old?.width === width && old.height === height) return old;
    old?.destroy();
    return (this.targets[kind] = new Target(this.renderer, width, height, outWidth, outHeight));
  }

  private sceneFor(pose: Pose, now: number): Scene {
    const overSplats = this.shownCloud !== null;
    const { options, map, mapBounds } = this;
    const cameras = map?.photos.length ?? 0;
    // Bounds are the path of the cameras and 35% of it on each side.
    const extent = mapBounds ? distance(mapBounds.lo, mapBounds.hi) / 2.2 : this.radius;
    // Many cameras are drawn smaller, so that neighbours do not merge.
    const density = Math.min(1, Math.sqrt(64 / Math.max(1, cameras)));
    return {
      pose,
      backdrop: BACKDROPS[options.backdrop],
      splatScale: options.splatScale,
      pointSize: options.pointSize,
      focus: this.camera.distance,
      cameraDepth: Math.max(extent, 1e-3) * 0.035 * density * options.cameraScale * (overSplats ? 0.6 : 1),
      cameraAlpha: overSplats ? 0.45 : 0.85,
      now: this.seconds(now),
      selected: this.selected,
      trained: this.through !== null,
    };
  }

  /** The horizon, and the mark of the point the view turns around. */
  private helperLines(pose: Pose, now: number): Float32Array<ArrayBuffer> {
    const lines: number[] = [];
    if (this.through) return new Float32Array(0);
    const line = (x0: number, y0: number, x1: number, y1: number, width: number, alpha = 1, dash = 0, gap = 0) =>
      lines.push(x0, y0, x1, y1, width, dash, gap, ...TEAL, alpha);
    const [width] = this.size.css;
    const { height } = this;
    const up = this.options.showHorizon ? this.map?.up : null;
    const horizon = up && horizonLine(up, pose, width, height);
    if (horizon) line(...horizon, 1.6, 1, 10, 6);
    const mark = this.pivot && project(this.pivot.at, pose, width, height);
    if (mark) {
      const pulse = clamp(1 - (now - this.pivot!.since) / PULSE_MS, 0, 1);
      const [x, y] = mark;
      const radius = 7 + 10 * pulse;
      const alpha = 0.65 + 0.35 * pulse;
      line(x, y, x, y, 5);
      for (let i = 0; i < 28; i++) {
        const [a, b] = [(i / 28) * 2 * Math.PI, ((i + 1) / 28) * 2 * Math.PI];
        line(x + radius * Math.cos(a), y + radius * Math.sin(a), x + radius * Math.cos(b), y + radius * Math.sin(b), 1.6, alpha);
      }
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        line(x + dx * (radius + 2), y + dy * (radius + 2), x + dx * (radius + 6), y + dy * (radius + 6), 1.6, alpha);
      }
    }
    return new Float32Array(lines);
  }

  /** Move the camera on; true while it will move in the next frame too. */
  private advance(now: number, seconds: number): boolean {
    const { motion } = this;
    if (motion) {
      const t = clamp((now - motion.started) / motion.duration, 0, 1);
      const eased = t * t * (3 - 2 * t);
      this.camera = motion.from.toward(motion.to, eased, motion.keep);
      this.roll = motion.roll[0] + (motion.roll[1] - motion.roll[0]) * eased;
      if (t >= 1) this.motion = null;
      this.sceneDirty = true;
    }
    const byKeys = this.moveByKeys(seconds);
    const turning = this.options.autoRotate && !this.controls.dragging && !this.motion && !this.through && (this.cloud !== null || this.map !== null);
    if (turning) {
      this.camera = this.camera.with({ yaw: this.camera.yaw + seconds * 0.25 });
      this.sceneDirty = true;
    }
    return this.motion !== null || byKeys || turning;
  }

  private draw = (): void => {
    this.frame = 0;
    if (this.disposed || this.lost || document.hidden || !this.onScreen) return;
    const now = performance.now();
    const before = this.camera;
    this.applyMap(now);
    this.applySplats();
    const moving = this.advance(now, Math.min((now - this.lastFrame) / 1000, 0.05));
    this.lastFrame = now;
    // A drag through a camera moves the divider, not the view.
    if (this.camera !== before || (this.controls.dragging && !this.through)) this.lastMove = now;
    const pose = this.pose;
    if (this.jumped && this.shownCloud && !sameDirection(pose.forward, this.shownCloud.sortedFor)) {
      // The splats in the order of the old view would flash up in the new one.
      void this.sortForView();
      return;
    }
    this.jumped = false;
    this.report();

    const resting = !moving && now - this.lastMove > REST_MS;
    const scale = resting ? 1 : this.scale;
    const scene = this.sceneFor(pose, now);
    const [width, height] = this.size.pixels;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      // Together with the drawing: a canvas is empty from its change of size on.
      [this.canvas.width, this.canvas.height] = [width, height];
      this.sceneDirty = true;
    }
    const { renderer } = this;
    const cssHeight = this.height;
    const { drawn } = this.targets;
    // At rest the picture gets all its pixels, even when nothing else has changed.
    const again = this.sceneDirty || !drawn || (resting && drawn !== this.targets.full);
    const target = again ? this.target(scale) : drawn;
    const encoder = renderer.device.createCommandEncoder();
    if (again) renderer.drawScene(encoder, target, scene, this.shownCloud?.gpu ?? null, cssHeight);
    renderer.setLines(this.helperLines(pose, now));
    if (this.photoChanged) {
      this.photoChanged = false;
      renderer.setPhoto(this.photo?.image ?? null);
    }
    const show = { cameras: this.options.showCameras && !this.through, lines: true, frame: this.frameFor(width, height, now) };
    renderer.drawOver(encoder, this.context.getCurrentTexture().createView(), target, scene, { width, height, cssHeight }, show);
    renderer.device.queue.submit([encoder.finish()]);
    this.targets.drawn = target;
    this.sceneDirty = false;
    this.overDirty = false;
    this.opened ||= this.map !== null || this.cloud !== null;

    const alone = this.framesWaiting++ === 0;
    void renderer.device.queue.onSubmittedWorkDone().then(() => {
      if (this.renderer !== renderer || this.disposed) return;
      this.framesWaiting--;
      if (alone && again && this.shownCloud) this.adapt(performance.now() - now, scale);
      if (this.sceneDirty || this.overDirty || moving) this.schedule();
    });

    void this.sortForView();
    if (moving) {
      this.overDirty = true;
      this.schedule();
    } else if (target !== this.targets.full) this.settle();
    if (!moving && (now < this.glowUntil || (this.pivot && now - this.pivot.since < PULSE_MS))) {
      this.scheduleIn(this.pivot ? 16 : GLOW_FRAME_MS);
    }
  };

  /** Draw once more when the view has come to rest. */
  private settle(): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => this.redraw(), REST_MS + 10);
  }

  /** Choose how many pixels a moving view gets from how long the last frame took. */
  private adapt(ms: number, scale: number): void {
    // The time grows with the number of pixels.
    const ideal = scale * Math.sqrt(SLOW_FRAME_MS / Math.max(ms, 1));
    const step = Math.floor(clamp(ideal, MIN_SCALE, 1) * 8) / 8;
    // Down at once, up slowly: a size that changes all the time looks worse than a small one.
    if (step < this.scale) this.scale = step;
    else if (step > this.scale + 0.2) this.scale += 0.125;
  }

  // ---- Pictures ------------------------------------------------------------------------

  async capture({ from, width, height }: CaptureOptions = {}): Promise<Blob> {
    await this.restarting;
    if (this.lost) throw new Error("The graphics card is not available.");
    this.applyMap(performance.now());
    this.applySplats();
    await this.loading?.done;
    const { renderer } = this;
    const { device, format } = renderer;
    const limit = device.limits.maxTextureDimension2D;
    const w = clamp(Math.round(width ?? (this.size.css[0] ? this.size.pixels[0] : 1600)), 1, limit);
    const h = clamp(Math.round(height ?? (this.size.css[1] ? this.size.pixels[1] : 1000)), 1, limit);
    const cssHeight = height || !this.size.css[1] ? h / Math.max(1, devicePixelRatio) : this.height;

    const through = from === undefined && this.map ? this.through : null;
    let camera = this.motion?.to ?? this.camera;
    if (from) camera = (this.bounds ? this.framed(this.bounds, w / h) : camera).preset(from);
    const pose = through ? this.photoPose(through.camera, w / h) : camera.pose();
    // Training may replace the splats while they are sorted: then take the new ones.
    let cloud = this.shownCloud;
    let order = cloud && (await this.sorted(cloud.id, pose.forward));
    while (cloud && cloud !== this.shownCloud) {
      cloud = this.shownCloud;
      order = cloud && (await this.sorted(cloud.id, pose.forward));
    }
    let gpu: GpuCloud | null = null;
    if (cloud && order) {
      gpu = renderer.createCloud(cloud.gpu.count, cloud.gpu.splats);
      device.queue.writeBuffer(gpu.order, 0, order);
    }

    const target = new Target(renderer, w, h, w, h);
    const picture = device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    const scene = { ...this.sceneFor(pose, this.glowUntil + GLOW_MS), trained: through !== null };
    renderer.drawScene(encoder, target, scene, gpu, cssHeight);
    renderer.drawOver(encoder, picture.createView(), target, { ...scene, selected: -1 }, { width: w, height: h, cssHeight }, {
      cameras: this.options.showCameras && !through,
      lines: false,
      frame: null,
    });
    encoder.copyTextureToBuffer({ texture: picture }, { buffer, bytesPerRow }, [w, h]);
    device.queue.submit([encoder.finish()]);
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      const pixels = new Uint8Array(buffer.getMappedRange());
      const image = new ImageData(w, h);
      for (let y = 0; y < h; y++) image.data.set(pixels.subarray(y * bytesPerRow, y * bytesPerRow + w * 4), y * w * 4);
      if (format.startsWith("bgra")) {
        for (let i = 0; i < image.data.length; i += 4) {
          const blue = image.data[i];
          image.data[i] = image.data[i + 2];
          image.data[i + 2] = blue;
        }
      }
      const canvas = new OffscreenCanvas(w, h);
      canvas.getContext("2d")!.putImageData(image, 0, 0);
      return await canvas.convertToBlob({ type: "image/png" });
    } finally {
      buffer.destroy();
      picture.destroy();
      target.destroy();
      gpu?.order.destroy();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    window.clearTimeout(this.timer);
    for (const observer of this.observers) observer.disconnect();
    this.controls.detach();
    for (const answer of this.tickets.values()) answer(null);
    this.tickets.clear();
    this.worker.terminate();
    this.context.unconfigure();
    this.renderer.device.destroy();
  }
}

/** A 3D view on `canvas`. It fails when the browser has no WebGPU. */
export async function createSceneViewer(canvas: HTMLCanvasElement): Promise<SceneViewer> {
  return new Viewer(canvas, await Renderer.create());
}

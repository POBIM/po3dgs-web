import {
  VIEWER_DEFAULTS,
  createSceneViewer,
  type CameraPhoto,
  type CameraView,
  type CaptureOptions,
  type DeviceState,
  type MapSnapshot,
  type SceneViewer,
  type ViewerOptions,
  type ViewerPreset,
} from "@po3dgs/web-sdk";
import { useSyncExternalStore } from "react";
import { jobLog } from "../../lib/job-log";
import { PhotoCache } from "./photos";

/** The camera the view looks through. */
export interface ShownCamera {
  /** Index into `jobLog.photos`. */
  photo: number;
  /** File name of its photo; null when the job does not have it. */
  name: string | null;
  /** `round`: the photo is not a flat picture, and the view cannot lay it over the model. */
  status: "loading" | "shown" | "missing" | "round";
  /** False while the view is still moving there. */
  arrived: boolean;
}

export interface SharedViewerState {
  options: Readonly<ViewerOptions>;
  /** The browser cannot draw in 3D. */
  failed: boolean;
  /** Whether the graphics card still has the view. */
  device: DeviceState;
  camera: ShownCamera | null;
}

/**
 * The one 3D view of the app. Its canvas moves to the page that shows it, so the model need not be
 * loaded again and the user's view stays when they go from the processing page to the result.
 */
class SharedViewer {
  state: SharedViewerState = { options: VIEWER_DEFAULTS, failed: false, device: "ready", camera: null };
  /** Where the picture and the divider are. It changes with every step of a drag, so it is not part of `state`. */
  view: CameraView | null = null;

  private canvas: HTMLCanvasElement | null = null;
  private starting: Promise<SceneViewer> | null = null;
  private viewer: SceneViewer | null = null;
  /** The pages that want it; the last one has it. */
  private places: HTMLElement[] = [];
  private readonly photos = new PhotoCache();
  /** The photo the viewer has. */
  private shown: CameraPhoto | null = null;
  private viewListeners = new Set<() => void>();
  private job = jobLog.job;
  private label = "";
  private hadSplats = false;
  private camerasChosen = false;
  private listeners = new Set<() => void>();

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  subscribeView = (listener: () => void): (() => void) => {
    this.viewListeners.add(listener);
    return () => this.viewListeners.delete(listener);
  };

  private set(patch: Partial<SharedViewerState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }

  private start(): Promise<SceneViewer> {
    return (this.starting ??= this.create());
  }

  private async create(): Promise<SceneViewer> {
    this.canvas?.remove();
    this.canvas = document.createElement("canvas");
    this.canvas.className = "viewer-canvas";
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "application");
    this.canvas.setAttribute("aria-label", this.label);
    this.place();
    try {
      const viewer = await createSceneViewer(this.canvas);
      viewer.onPick = (camera) => {
        if (camera !== null) viewer.look({ camera });
      };
      viewer.onCameraView = this.showPhoto;
      viewer.onDevice = (device) => this.set({ device });
      viewer.onOptions = (options) => this.set({ options: { ...options } });
      viewer.setOptions(this.state.options);
      this.viewer = viewer;
      jobLog.subscribe(this.follow);
      this.follow();
      return viewer;
    } catch (err) {
      console.warn("The 3D view could not start", err);
      this.set({ failed: true });
      throw err;
    }
  }

  /** The view looks through a camera, or no longer: show its photo, and prepare those beside it. */
  private showPhoto = (view: CameraView | null): void => {
    const { map, photos } = jobLog;
    const photo = view && map ? map.photos[view.camera] : null;
    const old = this.state.camera;
    this.view = view;
    if (!view || photo === null || !map) {
      this.give(null);
      this.photos.keep([]);
      if (old) this.set({ camera: null });
    } else if (photo !== old?.photo) {
      this.give(null);
      const named = photos[photo] as File | undefined;
      const file = map.lens ? undefined : named;
      const status = map.lens ? "round" : file ? "loading" : "missing";
      this.set({ camera: { photo, name: named?.name ?? null, status, arrived: view.arrived } });
      const order = [...map.photos].sort((a, b) => a - b);
      const at = order.indexOf(photo);
      const beside = map.lens ? [] : [at + 1, at - 1].map((i) => photos[order[(i + order.length) % order.length]]).filter(Boolean);
      this.photos.keep(file ? [file, ...beside] : beside);
      if (file) {
        void this.photos.get(file).then((image) => {
          const { camera } = this.state;
          if (camera?.photo !== photo || camera.status !== "loading") return;
          if (image) this.give({ photo, image, k: distortionOf(photo) });
          this.set({ camera: { ...camera, status: image ? "shown" : "missing" } });
          for (const next of beside) void this.photos.get(next);
        });
      }
    } else if (view.arrived !== old.arrived) this.set({ camera: { ...old, arrived: view.arrived } });
    for (const listener of this.viewListeners) listener();
  };

  private give(photo: CameraPhoto | null): void {
    this.shown = photo;
    this.viewer?.setPhoto(photo);
  }

  /** Show what the job has now. The viewer itself waits until it is on screen. */
  private follow = (): void => {
    const { map, splats } = jobLog;
    const hasSplats = splats !== null;
    if (!map && !splats) this.camerasChosen = false;
    if (jobLog.job !== this.job) {
      // Another project may take the place of this one in a single update. It is a scene of its own.
      this.job = jobLog.job;
      this.viewer?.setMap(null);
      this.viewer?.setSplats(null);
    }
    if (hasSplats !== this.hadSplats) {
      this.hadSplats = hasSplats;
      // The drawn cameras would cover the model.
      if (!this.camerasChosen) this.setOptions({ showCameras: !hasSplats });
    }
    this.viewer?.setMap(map);
    if (this.shown && map) {
      // Refining the cameras refines what is known of their lens too.
      const k = distortionOf(this.shown.photo);
      if (k !== this.shown.k) this.give({ ...this.shown, k });
    }
    this.viewer?.setSplats(splats);
  };

  private place(): void {
    const { canvas } = this;
    if (!canvas) return;
    const element = this.places.at(-1);
    if (!element) canvas.remove();
    else if (canvas.parentElement !== element) element.append(canvas);
  }

  /** Show the view in `element` until the returned function is called. */
  show(element: HTMLElement): () => void {
    this.places.push(element);
    this.place();
    // The page shows `failed`.
    this.start().catch(() => undefined);
    return () => {
      this.places = this.places.filter((p) => p !== element);
      this.place();
    };
  }

  setOptions(options: Partial<ViewerOptions>): void {
    this.set({ options: { ...this.state.options, ...options } });
    this.viewer?.setOptions(options);
  }

  showCameras(showCameras: boolean): void {
    this.camerasChosen = true;
    this.setOptions({ showCameras });
  }

  /** What a screen reader says about the canvas. */
  describe(text: string): void {
    this.label = text;
    this.canvas?.setAttribute("aria-label", text);
  }

  focus(): void {
    this.canvas?.focus({ preventScroll: true });
  }

  look(at: ViewerPreset | { camera: number }): void {
    if (this.viewer) {
      // The log tells of changes a little late, and the choice is meant for the job it has now.
      this.follow();
      return this.viewer.look(at);
    }
    // The view is still starting, so the choice waits for it. The page shows a failed start.
    this.start().then((viewer) => viewer.look(at), () => undefined);
  }

  reset(): void {
    this.viewer?.reset();
  }

  /** Look through the first camera, for those who cannot click one in the picture. */
  lookThroughFirst(): void {
    const photos = jobLog.map?.photos;
    if (photos?.length) this.look({ camera: photos.indexOf(Math.min(...photos)) });
  }

  /** To the camera after (1) or before (-1) the one looked through. */
  step(by: 1 | -1): void {
    this.viewer?.step(by);
  }

  leaveCamera(): void {
    this.viewer?.leaveCamera();
  }

  setSplit(split: number): void {
    this.viewer?.setSplit(split);
  }

  /** Try once more to draw, after the graphics card was lost or the view could not start. */
  retry(): void {
    if (this.viewer) return this.viewer.restart();
    this.starting = null;
    this.set({ failed: false });
    this.start().catch(() => undefined);
  }

  /** A PNG of the current view or of a preset one, also while no page shows the view. */
  async capture(options?: CaptureOptions): Promise<Blob> {
    const viewer = await this.start();
    this.follow();
    return viewer.capture(options);
  }
}

/**
 * The photos of a job are as taken, while its cameras are those of the straightened ones. Saved
 * projects hold straightened photos, and their map has no distortion.
 */
function distortionOf(photo: number): number {
  const { map } = jobLog;
  return map?.k?.[map.photos.indexOf(photo)] ?? 0;
}

export const sharedViewer = new SharedViewer();

export function useSharedViewer(): SharedViewerState {
  return useSyncExternalStore(
    sharedViewer.subscribe,
    () => sharedViewer.state,
    () => sharedViewer.state
  );
}

/** For tests in the browser, beside `studio` and `jobLog`. */
if (process.env.NODE_ENV !== "production" && typeof window !== "undefined") {
  const tools = (globalThis as { po3dgs?: object }).po3dgs;
  Object.assign(globalThis, { po3dgs: { ...tools, sharedViewer } });
}

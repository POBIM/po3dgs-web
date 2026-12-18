import {
  VIEWER_DEFAULTS,
  createSceneViewer,
  type CaptureOptions,
  type SceneViewer,
  type ViewerOptions,
  type ViewerPreset,
} from "@po3dgs/web-sdk";
import { useSyncExternalStore } from "react";
import { jobLog } from "../../lib/job-log";

interface Place {
  element: HTMLElement;
  onPick: (camera: number | null) => void;
}

export interface SharedViewerState {
  options: Readonly<ViewerOptions>;
  /** The browser cannot draw in 3D. */
  failed: boolean;
}

/**
 * The one 3D view of the app. Its canvas moves to the page that shows it, so the model need not be
 * loaded again and the user's view stays when they go from the processing page to the result.
 */
class SharedViewer {
  state: SharedViewerState = { options: VIEWER_DEFAULTS, failed: false };

  private canvas: HTMLCanvasElement | null = null;
  private starting: Promise<SceneViewer> | null = null;
  private viewer: SceneViewer | null = null;
  /** The pages that want it; the last one has it. */
  private places: Place[] = [];
  private hadSplats = false;
  private camerasChosen = false;
  private listeners = new Set<() => void>();

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(patch: Partial<SharedViewerState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }

  private start(): Promise<SceneViewer> {
    return (this.starting ??= this.create());
  }

  private async create(): Promise<SceneViewer> {
    this.canvas = document.createElement("canvas");
    this.canvas.className = "viewer-canvas";
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "application");
    this.place();
    try {
      const viewer = await createSceneViewer(this.canvas);
      viewer.onPick = (camera) => {
        if (camera !== null) viewer.look({ camera });
        this.places.at(-1)?.onPick(camera);
      };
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

  /** Show what the job has now. The viewer itself waits until it is on screen. */
  private follow = (): void => {
    const { map, splats } = jobLog;
    const hasSplats = splats !== null;
    if (!map && !splats) this.camerasChosen = false;
    if (hasSplats !== this.hadSplats) {
      this.hadSplats = hasSplats;
      // The drawn cameras would cover the model.
      if (!this.camerasChosen) this.setOptions({ showCameras: !hasSplats });
    }
    this.viewer?.setMap(map);
    this.viewer?.setSplats(splats);
  };

  private place(): void {
    const { canvas } = this;
    if (!canvas) return;
    const element = this.places.at(-1)?.element;
    if (!element) canvas.remove();
    else if (canvas.parentElement !== element) element.append(canvas);
  }

  /** Show the view in `element` until the returned function is called. */
  show(element: HTMLElement, onPick: Place["onPick"]): () => void {
    const place = { element, onPick };
    this.places.push(place);
    this.place();
    // The page shows `failed`.
    this.start().catch(() => undefined);
    return () => {
      this.places = this.places.filter((p) => p !== place);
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
    this.canvas?.setAttribute("aria-label", text);
  }

  focus(): void {
    this.canvas?.focus({ preventScroll: true });
  }

  look(at: ViewerPreset | { camera: number }): void {
    this.viewer?.look(at);
  }

  reset(): void {
    this.viewer?.reset();
  }

  /** A PNG of the current view or of a preset one, also while no page shows the view. */
  async capture(options?: CaptureOptions): Promise<Blob> {
    const viewer = await this.start();
    this.follow();
    return viewer.capture(options);
  }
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

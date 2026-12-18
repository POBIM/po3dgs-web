import {
  DEVICE_PROFILES,
  GaussianTrainer,
  VIDEO_FPS,
  clearOpfsSession,
  downloadBytes,
  drawRgbaToCanvas,
  getOpfsSessionMeta,
  initWebGpu,
  loadSfmSessionFromOpfs,
  recommendDeviceProfile,
  runSmokeTest,
  saveSfmSessionToOpfs,
  type AdapterSummary,
  type CachedSessionMeta,
  type DeviceProfileId,
  type PipelineEvent,
  type SfmReconstruction,
  type StepStats,
} from "@po3dgs/web-sdk";
import type { LossPoint } from "./chart";
import { jobLog } from "./job-log";
import { translate, type I18nKey, type Lang } from "./i18n";
import { applyTheme, loadPrefs, onSystemThemeChange, savePrefs, type ThemeChoice } from "./theme";

export type PageId = "welcome" | "import" | "settings" | "process" | "result" | "report" | "projects";
export type JobLifecycle =
  | "idle"
  | "sfm"
  | "ready"
  | "training"
  | "paused"
  | "complete"
  | "cancelled"
  | "failed";
export type PreviewMode = "compare" | "orbit";
export type CompareLayout = "wipe" | "split";
export type Backdrop = "studio" | "daylight" | "paper";
export type OrbitPreset = keyof typeof ORBIT_PRESETS;

export interface StagedInput {
  kind: "photos" | "video" | "colmap";
  files: File[];
  label: string;
  totalBytes: number;
  thumbUrl: string | null;
}

/** Form values, kept as typed so that a half-typed number is not rewritten. */
export interface SettingsForm {
  iterations: string;
  maxSplats: string;
  maxDim: string;
  videoFps: string;
  videoFrames: string;
}

/** Numbers of the loaded model, copied out because the trainer is locked while it steps. */
export interface ModelSummary {
  step: number;
  total: number;
  splats: number;
  views: number;
  loss: number | null;
  psnr: number | null;
  /** Wall-clock time per step over the last second. One step's own time leaves out GPU work. */
  stepMs: number | null;
}

export interface StudioState {
  page: PageId;
  lang: Lang;
  theme: ThemeChoice;
  adapter: AdapterSummary | null;
  gpuError: string | null;
  smokeRunning: boolean;
  recommended: DeviceProfileId;
  profile: DeviceProfileId;
  settings: SettingsForm;
  staged: StagedInput | null;
  importError: string | null;
  cached: CachedSessionMeta | null;
  /** Restoring a cached session, making the demo scene or exporting: its buttons are off. */
  busy: "restore" | "synthetic" | "export" | null;
  lifecycle: JobLifecycle;
  scene: string;
  sfm: SfmReconstruction | null;
  sfmStage: string;
  sfmPct: number;
  model: ModelSummary | null;
  loss: readonly LossPoint[];
  mode: PreviewMode;
  layout: CompareLayout;
  backdrop: Backdrop;
  autoRotate: boolean;
  view: number;
  log: readonly string[];
  logOpen: boolean;
  toast: string | null;
}

export const ORBIT_PRESETS = {
  iso: { yaw: 0.45, pitch: -0.25, zoom: 1 },
  front: { yaw: 0, pitch: 0, zoom: 1 },
  top: { yaw: 0, pitch: -1.25, zoom: 1 },
  side: { yaw: Math.PI / 2, pitch: -0.1, zoom: 1 },
} as const;

const ORBIT_SIZE = 400;
/** A preview stops training for a render and a readback, so it only refreshes this often. */
const TRAINING_PREVIEW_MS = 1500;
/** The 3D view gets new splats at most this often while they train, */
const CLOUD_MS = 2000;
/** and copying them out takes at most this share of the time. */
const CLOUD_SHARE = 0.03;
const PUBLISH_MS = 100;
const SPEED_WINDOW_MS = 1000;
const MAX_LOSS_POINTS = 600;
const PHOTO = /\.(jpe?g|png|webp)$/i;

interface Canvases {
  photo: HTMLCanvasElement;
  render: HTMLCanvasElement;
  orbit: HTMLCanvasElement;
}

function settingsOf(id: DeviceProfileId): SettingsForm {
  const p = DEVICE_PROFILES[id];
  return {
    iterations: String(p.trainConfig.iterations),
    maxSplats: String(p.trainConfig.max_splats),
    maxDim: String(p.trainMaxDim),
    videoFps: String(VIDEO_FPS),
    videoFrames: String(p.videoFrames),
  };
}

/** Let input and painting run. Unlike timers and animation frames, hidden tabs do not slow it. */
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

const isAbort = (err: unknown) => err instanceof DOMException && err.name === "AbortError";

/**
 * The studio's one job: its input, trainer, training loop and live preview.
 *
 * It lives outside React so that training at 30 steps a second does not render the page at that
 * rate. Components read `state` through `useStudio`.
 */
class StudioSession {
  state: StudioState = {
    page: "welcome",
    lang: "en",
    theme: "system",
    adapter: null,
    gpuError: null,
    smokeRunning: false,
    recommended: "balanced",
    profile: "balanced",
    settings: settingsOf("balanced"),
    staged: null,
    importError: null,
    cached: null,
    busy: null,
    lifecycle: "idle",
    scene: "",
    sfm: null,
    sfmStage: "",
    sfmPct: 0,
    model: null,
    loss: [],
    mode: "compare",
    layout: "wipe",
    backdrop: "studio",
    autoRotate: false,
    view: 0,
    log: [],
    logOpen: false,
    toast: null,
  };

  private listeners = new Set<() => void>();
  private booted = false;
  private toastTimer = 0;

  private trainer: GaussianTrainer | null = null;
  /** Tail of the queue of trainer calls: the trainer can only do one thing at a time. */
  private queue: Promise<unknown> = Promise.resolve();
  private viewSizes: Array<{ width: number; height: number }> = [];
  /** The training loop that may go on; a loop stops once this is no longer its own. */
  private run: object | null = null;
  /** The job being prepared; a newer one replaces it. */
  private job: AbortController | null = null;

  private canvases: Canvases | null = null;
  private orbit: { yaw: number; pitch: number; zoom: number } = { ...ORBIT_PRESETS.iso };
  private orbitDragging = false;
  private previewPending = false;
  private previewAt = 0;
  /** 3D views on screen. */
  private scenes = 0;
  private cloudPending = false;
  private cloudDue = 0;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(patch: Partial<StudioState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }

  private t(key: I18nKey, ...args: Array<string | number>): string {
    return translate(this.state.lang, key, ...args);
  }

  // ---- Start-up, appearance and messages ---------------------------------------------

  async boot(): Promise<void> {
    if (this.booted) return;
    this.booted = true;
    const prefs = loadPrefs();
    this.set(prefs);
    applyTheme(prefs.theme);
    document.documentElement.lang = prefs.lang;
    // A new object makes everything that reads theme colours draw again.
    onSystemThemeChange(() => this.set({ loss: [...this.state.loss] }));

    await this.refreshCache();
    try {
      const adapter = await initWebGpu();
      const { id, label } = recommendDeviceProfile(adapter);
      this.set({ adapter, gpuError: null, recommended: id, profile: id, settings: settingsOf(id) });
      this.log(`Initialized WebGPU (${adapter.name}, ${adapter.backend}). Auto-selected "${label}" profile.`);
    } catch (err) {
      this.set({ gpuError: err instanceof Error ? err.message : String(err) });
      this.log(`WebGPU init failed: ${String(err)}`);
    }
  }

  navigate = (page: PageId): void => {
    this.set({ page });
    if (page === "projects") void this.refreshCache();
  };

  setTheme = (theme: ThemeChoice): void => {
    applyTheme(theme);
    savePrefs({ lang: this.state.lang, theme });
    this.set({ theme, loss: [...this.state.loss] });
  };

  setLang = (lang: Lang): void => {
    document.documentElement.lang = lang;
    savePrefs({ lang, theme: this.state.theme });
    this.set({ lang });
  };

  toggleLog = (): void => this.set({ logOpen: !this.state.logOpen });
  clearLog = (): void => this.set({ log: [] });

  private log(message: string): void {
    const line = `[${new Date().toLocaleTimeString()}] ${message}`;
    this.set({ log: [line, ...this.state.log].slice(0, 500) });
  }

  private toast(message: string): void {
    window.clearTimeout(this.toastTimer);
    this.set({ toast: message });
    this.toastTimer = window.setTimeout(() => this.set({ toast: null }), 4500);
  }

  private fail(what: string, err: unknown): void {
    const message = `${what}: ${err instanceof Error ? err.message : String(err)}`;
    this.log(message);
    this.toast(message);
  }

  smokeTest = async (): Promise<void> => {
    this.set({ smokeRunning: true });
    try {
      const start = performance.now();
      await runSmokeTest();
      const ms = (performance.now() - start).toFixed(0);
      this.log(`WebGPU forward + backward smoke test PASSED in ${ms} ms.`);
      this.toast(this.t("toast.smoke_ok", ms));
    } catch (err) {
      this.log(`Smoke test FAILED: ${String(err)}`);
      this.toast(this.t("toast.smoke_fail"));
    } finally {
      this.set({ smokeRunning: false });
    }
  };

  // ---- Settings ----------------------------------------------------------------------

  setProfile = (id: DeviceProfileId): void => {
    this.set({ profile: id, settings: settingsOf(id) });
    const { label } = DEVICE_PROFILES[id];
    this.log(`Switched profile to "${label}".`);
    this.toast(this.t("toast.profile_switched", label));
  };

  resetProfile = (): void => this.set({ settings: settingsOf(this.state.profile) });

  editSetting = (key: keyof SettingsForm, value: string): void => {
    this.set({ settings: { ...this.state.settings, [key]: value } });
  };

  private get options() {
    const { settings, profile } = this.state;
    const p = DEVICE_PROFILES[profile];
    return {
      maxDim: Number(settings.maxDim) || p.trainMaxDim,
      videoFps: Number(settings.videoFps) || VIDEO_FPS,
      videoFrames: Number(settings.videoFrames) || p.videoFrames,
      trainConfig: {
        iterations: Number(settings.iterations) || p.trainConfig.iterations,
        max_splats: Number(settings.maxSplats) || p.trainConfig.max_splats,
      },
    };
  }

  // ---- Choosing the input ------------------------------------------------------------

  private stage(staged: StagedInput | null, importError: string | null = null): void {
    const old = this.state.staged?.thumbUrl;
    if (old) URL.revokeObjectURL(old);
    this.set({ staged, importError });
  }

  clearStaged = (): void => this.stage(null);

  stagePhotos = (files: File[]): void => {
    const photos = files.filter((f) => PHOTO.test(f.name));
    if (photos.length < 2) {
      this.stage(null, this.t("import.drop_error"));
      return;
    }
    this.stage({
      kind: "photos",
      files: photos,
      label: `${photos.length} photos`,
      totalBytes: photos.reduce((sum, f) => sum + f.size, 0),
      thumbUrl: URL.createObjectURL(photos[0]),
    });
  };

  stageVideo = (file: File): void => {
    this.stage({ kind: "video", files: [file], label: file.name, totalBytes: file.size, thumbUrl: null });
  };

  stageColmap = (files: File[]): void => {
    if (files.length === 0) return;
    const photo = files.find((f) => PHOTO.test(f.name));
    this.stage({
      kind: "colmap",
      files,
      label: files[0].webkitRelativePath?.split("/")[0] || "COLMAP dataset",
      totalBytes: files.reduce((sum, f) => sum + f.size, 0),
      thumbUrl: photo ? URL.createObjectURL(photo) : null,
    });
  };

  stageDropped = (files: File[]): void => {
    if (files.length === 0) return;
    const video = files.find((f) => f.type.startsWith("video/") || /\.(mp4|mov|webm|m4v|mkv)$/i.test(f.name));
    if (video) this.stageVideo(video);
    else if (files.some((f) => /^(cameras|images|points3d)\.(bin|txt)$/i.test(f.name))) this.stageColmap(files);
    else this.stagePhotos(files);
  };

  // ---- Building a model --------------------------------------------------------------

  /** Build the model from the chosen input, from photos to the trained splats. */
  build = async (): Promise<void> => {
    const { staged } = this.state;
    if (!staged) return;
    const { maxDim, videoFps, videoFrames, trainConfig } = this.options;

    if (staged.kind === "colmap") {
      await this.prepare(staged.label, "COLMAP load", async () => {
        this.log(`Parsing COLMAP folder (${staged.files.length} files)…`);
        return GaussianTrainer.createFromColmapFiles(staged.files, { maxDim, config: trainConfig });
      });
      return;
    }

    await this.prepare(staged.label, "Reconstruction", async (signal) => {
      const options = {
        maxDim,
        trainConfig,
        sfm: {
          lomaModelUrl: new URL("models/loma/", document.baseURI).href,
          denseFeatures: DEVICE_PROFILES[this.state.profile].denseFeatures,
        },
        signal,
        onEvents: (events: PipelineEvent[]) => {
          if (!signal.aborted) jobLog.add(events);
        },
        onProgress: (stage: string, progress: number) => {
          if (signal.aborted) return;
          this.set({ sfmStage: stage, sfmPct: Math.round(Math.max(0, Math.min(1, progress)) * 100) });
        },
      };
      this.log(`Placing the cameras of ${staged.label}…`);
      const { trainer, sfm } =
        staged.kind === "video"
          ? await GaussianTrainer.createFromVideo(staged.files[0], {
              ...options,
              video: { fps: videoFps, maxFrames: videoFrames },
            })
          : await GaussianTrainer.createFromPhotos(staged.files, options);
      if (!signal.aborted) {
        this.setSfm(sfm);
        if (await saveSfmSessionToOpfs(sfm, staged.label)) {
          this.log("Saved SfM session to browser OPFS cache.");
          await this.refreshCache();
        }
      }
      return trainer;
    });
  };

  buildSynthetic = async (): Promise<void> => {
    this.set({ busy: "synthetic" });
    await this.prepare("Synthetic 3D Torus", "Synthetic scene", () => {
      this.log("Generating synthetic 3D scene on WebGPU…");
      return GaussianTrainer.createSynthetic({
        numViews: 16,
        width: 256,
        height: 256,
        config: this.options.trainConfig,
      });
    });
    this.set({ busy: null });
  };

  restore = async (): Promise<void> => {
    this.set({ busy: "restore" });
    try {
      this.log("Restoring cached SfM session from OPFS…");
      const restored = await loadSfmSessionFromOpfs();
      if (!restored) {
        this.log("No cached OPFS session found.");
        await this.refreshCache();
        return;
      }
      const { maxDim, trainConfig } = this.options;
      await this.prepare(restored.meta.label, "OPFS restore", async () => {
        this.setSfm(restored.sfm);
        const trainer = await GaussianTrainer.createFromSfm(restored.sfm, { maxDim, config: trainConfig });
        this.toast(this.t("toast.opfs_restored", restored.meta.label));
        return trainer;
      });
    } catch (err) {
      this.fail("OPFS restore failed", err);
    } finally {
      this.set({ busy: null });
    }
  };

  cancel = (): void => {
    if (!this.job) return;
    this.job.abort();
    this.log("Cancelled the job.");
    this.toast(this.t("toast.sfm_cancelled"));
  };

  /** Replace the current job by a new one, and train what `make` returns. */
  private async prepare(
    scene: string,
    what: string,
    make: (signal: AbortSignal) => Promise<GaussianTrainer>
  ): Promise<void> {
    this.job?.abort();
    const job = new AbortController();
    this.job = job;
    this.run = null;
    // Free the old model first: two of them may not fit on the GPU.
    await this.dispose();
    if (job.signal.aborted) return;
    jobLog.clear();
    this.set({
      page: "process",
      lifecycle: "sfm",
      scene,
      sfm: null,
      sfmStage: this.t("process.sfm_running"),
      sfmPct: 0,
    });

    try {
      const trainer = await make(job.signal);
      if (job.signal.aborted) {
        trainer.dispose();
        throw new DOMException("Cancelled", "AbortError");
      }
      this.attach(trainer);
      void this.train();
    } catch (err) {
      // A newer job owns the page by now.
      if (this.job !== job) return;
      this.set({ lifecycle: isAbort(err) ? "cancelled" : "failed" });
      if (!isAbort(err)) this.fail(`${what} failed`, err);
    } finally {
      if (this.job === job) this.job = null;
    }
  }

  private setSfm(sfm: SfmReconstruction): void {
    const s = sfm.stats;
    this.set({ sfm });
    this.log(
      `SfM OK: ${s.registered_images}/${s.total_images} cams · ${s.num_points.toLocaleString()} pts · ` +
        `RMSE ${s.mean_reproj_error_px.toFixed(2)} px (${(s.elapsed_ms / 1000).toFixed(1)}s)`
    );
    if (s.missing.length > 0) this.log(`No place found for ${s.missing.length} photos: ${s.missing.join(", ")}`);
    for (const warning of s.warnings) this.log(`Note: ${warning}`);
  }

  private attach(trainer: GaussianTrainer): void {
    this.trainer = trainer;
    const views = trainer.numViews;
    this.viewSizes = Array.from({ length: views }, (_, i) => trainer.viewSize(i));
    this.set({
      lifecycle: "ready",
      view: 0,
      loss: [],
      model: {
        step: trainer.stepCount,
        total: trainer.totalSteps,
        splats: trainer.numSplats,
        views,
        loss: null,
        psnr: null,
        stepMs: null,
      },
    });
    this.log(`Loaded ${this.state.scene}: ${views} views, ${trainer.numSplats.toLocaleString()} initial splats.`);
    for (const note of trainer.plan().notes) this.log(`Plan: ${note}`);
    void this.requestPreview();
  }

  private async dispose(): Promise<void> {
    const old = this.trainer;
    this.trainer = null;
    this.viewSizes = [];
    this.set({ model: null, loss: [], autoRotate: false });
    await this.queue;
    old?.dispose();
  }

  // ---- Training ----------------------------------------------------------------------

  /** Run `task` once the trainer is free. It is skipped when the model is gone by then. */
  private use<T>(task: (trainer: GaussianTrainer) => Promise<T>): Promise<T | undefined> {
    const trainer = this.trainer;
    const run = this.queue.then(() => (trainer && trainer === this.trainer ? task(trainer) : undefined));
    this.queue = run.catch(() => undefined);
    return run;
  }

  toggleTraining = (): void => {
    if (this.run) {
      this.run = null;
      this.set({ lifecycle: "paused" });
      this.log(`Paused at step ${this.state.model?.step ?? 0}.`);
    } else {
      void this.train();
    }
  };

  stepOnce = async (): Promise<void> => {
    if (this.run || !this.trainer) return;
    this.set({ lifecycle: "paused" });
    await this.train(1);
  };

  private async train(steps = Infinity): Promise<void> {
    const trainer = this.trainer;
    if (!trainer || this.run) return;
    const run = {};
    this.run = run;
    this.set({ autoRotate: false, ...(steps === Infinity ? { lifecycle: "training" as const } : {}) });

    const points = [...this.state.loss];
    let last: StepStats | undefined;
    let published = 0;
    let yielded = performance.now();
    let stepMs = this.state.model?.stepMs ?? null;
    let timed = { at: yielded, step: this.state.model?.step ?? 0 };
    const publish = () => {
      if (!last || this.trainer !== trainer) return;
      published = performance.now();
      const loss = Number.isFinite(last.loss) ? last.loss : null;
      this.set({
        loss: [...points],
        model: {
          step: last.step,
          total: last.total,
          splats: last.num_splats,
          views: this.viewSizes.length,
          loss,
          psnr: last.psnr,
          stepMs,
        },
      });
    };

    try {
      for (let done = 0; this.run === run && done < steps; done++) {
        const stats = await this.use((t) => t.step());
        if (!stats) break;
        last = stats;
        jobLog.trained(stats);
        if (Number.isFinite(stats.loss) && stats.loss !== points.at(-1)?.loss) {
          points.push({ step: stats.step, loss: stats.loss });
          // Keep the whole run in view: thin the curve out instead of dropping its start.
          if (points.length > MAX_LOSS_POINTS) points.splice(0, points.length, ...points.filter((_, i) => i % 2 === 0));
        }
        if (stats.saturation) {
          this.log(`Growth has saturated at ${stats.saturation.splats.toLocaleString()} splats: ending at step ${stats.total}.`);
        }
        if (stats.step >= stats.total) break;

        const now = performance.now();
        if (now - timed.at > SPEED_WINDOW_MS) {
          stepMs = (now - timed.at) / (stats.step - timed.step);
          timed = { at: now, step: stats.step };
        }
        if (now - published > PUBLISH_MS) publish();
        if (now - this.previewAt > TRAINING_PREVIEW_MS) void this.requestPreview();
        if (now > this.cloudDue) void this.requestCloud();
        if (now - yielded > 50) {
          await nextTask();
          yielded = performance.now();
        }
      }
    } catch (err) {
      if (this.trainer === trainer) {
        this.set({ lifecycle: "failed" });
        this.fail("Training error", err);
      }
    }

    // Another model or loop may have taken over while the last step ran.
    if (this.trainer !== trainer || (this.run && this.run !== run)) return;
    this.run = null;
    publish();
    if (last && last.step >= last.total) {
      this.set({ lifecycle: "complete" });
      this.log(`Finished ${last.step} steps (${last.num_splats.toLocaleString()} splats).`);
      this.toast(this.t("toast.train_done", last.step.toLocaleString(), last.num_splats.toLocaleString()));
    }
    void this.requestPreview();
    void this.requestCloud();
  }

  // ---- Live preview ------------------------------------------------------------------

  /** A 3D view is on screen until the returned function is called. */
  watchScene = (): (() => void) => {
    this.scenes++;
    void this.requestCloud();
    return () => {
      this.scenes--;
    };
  };

  /** Give the 3D view the splats as they are now, unless nobody looks or it has them already. */
  private async requestCloud(): Promise<void> {
    if (this.cloudPending || this.scenes === 0 || document.hidden) return;
    this.cloudPending = true;
    try {
      await this.use(async (trainer) => {
        if (jobLog.splats?.step === trainer.stepCount) return;
        const started = performance.now();
        const cloud = await trainer.splatCloud();
        const ended = performance.now();
        this.cloudDue = ended + Math.max(CLOUD_MS, (ended - started) / CLOUD_SHARE);
        if (cloud && trainer === this.trainer) jobLog.setSplats(cloud);
      });
    } catch (err) {
      this.log(`3D view failed: ${String(err)}`);
    } finally {
      this.cloudPending = false;
    }
  }

  /** The viewer's canvases while it is on screen. */
  mountViewer(canvases: Canvases): () => void {
    this.canvases = canvases;
    void this.requestPreview();
    return () => {
      if (this.canvases === canvases) this.canvases = null;
    };
  }

  viewSize(view: number): { width: number; height: number } | null {
    return this.viewSizes[view] ?? null;
  }

  /** Draw the preview as soon as the trainer is free; calls until then share one drawing. */
  requestPreview = async (): Promise<void> => {
    if (this.previewPending || !this.canvases || document.hidden) return;
    this.previewPending = true;
    let started = false;
    try {
      await this.use(async (trainer) => {
        started = true;
        this.previewPending = false;
        const canvases = this.canvases;
        if (!canvases) return;
        if (this.state.mode === "compare") {
          const view = this.state.view;
          const { width, height } = this.viewSizes[view];
          drawRgbaToCanvas(canvases.photo, trainer.viewGroundTruthRgba(view), width, height);
          drawRgbaToCanvas(canvases.render, await trainer.renderViewRgba(view), width, height);
        } else {
          const { yaw, pitch, zoom } = this.orbit;
          const rgba = await trainer.renderOrbitRgba(yaw, pitch, zoom, ORBIT_SIZE, ORBIT_SIZE);
          drawRgbaToCanvas(canvases.orbit, rgba, ORBIT_SIZE, ORBIT_SIZE);
        }
      });
    } catch (err) {
      this.log(`Preview failed: ${String(err)}`);
    } finally {
      if (!started) this.previewPending = false;
      this.previewAt = performance.now();
    }
  };

  setMode = (mode: PreviewMode): void => {
    this.set({ mode, autoRotate: mode === "orbit" && this.state.autoRotate });
    void this.requestPreview();
  };

  setLayout = (layout: CompareLayout): void => this.set({ layout });
  setBackdrop = (backdrop: Backdrop): void => this.set({ backdrop });

  setView = (view: number): void => {
    this.set({ view });
    void this.requestPreview();
  };

  stepView = (delta: number): void => {
    const views = this.viewSizes.length;
    if (views > 0) this.setView((this.state.view + delta + views) % views);
  };

  setOrbit = (preset: OrbitPreset): void => {
    this.orbit = { ...ORBIT_PRESETS[preset] };
    void this.requestPreview();
  };

  dragOrbit = (dx: number, dy: number): void => {
    this.orbit.yaw -= dx * 0.01;
    this.orbit.pitch = Math.max(-1.35, Math.min(1.35, this.orbit.pitch + dy * 0.01));
    void this.requestPreview();
  };

  setOrbitDragging = (dragging: boolean): void => {
    this.orbitDragging = dragging;
  };

  zoomOrbit = (direction: number): void => {
    this.orbit.zoom = Math.max(0.35, Math.min(3, this.orbit.zoom * (1 + direction * 0.08)));
    void this.requestPreview();
  };

  toggleAutoRotate = (): void => {
    const autoRotate = !this.state.autoRotate;
    this.set({ autoRotate });
    if (!autoRotate) return;
    let previous = performance.now();
    const tick = (now: number) => {
      if (!this.state.autoRotate) return;
      const seconds = Math.min(0.1, (now - previous) / 1000);
      previous = now;
      if (!this.run && !this.orbitDragging && !this.previewPending) {
        this.orbit.yaw += seconds * 0.45;
        void this.requestPreview();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };

  // ---- Saving ------------------------------------------------------------------------

  exportPly = async (): Promise<void> => {
    this.set({ busy: "export" });
    try {
      this.log("Exporting binary .ply…");
      const bytes = await this.use((t) => t.exportPly());
      if (!bytes) return;
      const name = `po3dgs-step-${this.state.model?.step ?? 0}.ply`;
      const kib = (bytes.byteLength / 1024).toFixed(1);
      downloadBytes(bytes, name);
      this.log(`Downloaded ${name} (${kib} KiB).`);
      this.toast(this.t("toast.ply_exported", name, kib));
    } catch (err) {
      this.fail("PLY export failed", err);
    } finally {
      this.set({ busy: null });
    }
  };

  /** Save the camera poses of this job, or else of the cached session. */
  exportColmap = async (): Promise<void> => {
    const sfm = this.state.sfm ?? (await loadSfmSessionFromOpfs())?.sfm;
    if (!sfm) return;
    downloadBytes(sfm.camerasBin, "cameras.bin");
    downloadBytes(sfm.imagesBin, "images.bin");
    downloadBytes(sfm.points3dBin, "points3D.bin");
    this.log("Downloaded cameras.bin, images.bin, and points3D.bin.");
    this.toast(this.t("toast.colmap_exported"));
  };

  refreshCache = async (): Promise<void> => {
    this.set({ cached: await getOpfsSessionMeta() });
  };

  clearCache = async (): Promise<void> => {
    await clearOpfsSession();
    await this.refreshCache();
    this.log("Cleared OPFS session cache.");
    this.toast(this.t("toast.opfs_cleared"));
  };
}

export const studio = new StudioSession();

// Lets tests feed the pages without a GPU. Not in production builds.
if (process.env.NODE_ENV !== "production") Object.assign(globalThis, { po3dgs: { studio, jobLog } });

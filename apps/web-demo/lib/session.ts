import {
  CameraInputError,
  DEFAULT_VIEWS,
  DEVICE_PROFILES,
  DUST_MIN_OPACITY,
  GaussianTrainer,
  ProjectStorageError,
  SplatFormatError,
  VIDEO_FPS,
  convertSplats,
  createProjectStore,
  downloadBytes,
  gpuKind,
  gpuSwitch,
  initWebGpu,
  lensPair,
  mapOfSaved,
  previewVideo,
  readSplats,
  recognizePhotos,
  recognizeVideo,
  recommendDeviceProfile,
  resourceMonitor,
  runSmokeTest,
  viewSplats,
  type AdapterSummary,
  type CameraKind,
  type DeviceProfileId,
  type GpuSwitch,
  type MaskTargets,
  type PipelineEvent,
  type ProjectMeta,
  type Recognized,
  type Sampling,
  type SfmReconstruction,
  type SfmStats,
  type SplatFormat,
  type StepStats,
  type ViewSettings,
} from "@po3dgs/web-sdk";
import { endedAt, noteJob } from "./handheld";
import { jobLog } from "./job-log";
import { translate, type I18nKey, type Lang } from "./i18n";
import { restAfterCopy } from "./live-pace";
import { applyTheme, gpuHelpHidden, isDark, keepGpuHelpHidden, loadPrefs, onSystemThemeChange, savePrefs, type ThemeChoice } from "./theme";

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
export type Backdrop = "studio" | "daylight" | "paper";

export interface StagedInput {
  kind: "photos" | "video" | "colmap";
  /** What the pictures were taken with. The user may choose between `normal` and `equirect`. */
  camera: CameraKind;
  /** What the file itself says about it; null when it says nothing. */
  seen: Recognized | null;
  files: File[];
  label: string;
  totalBytes: number;
  /** Undefined while the picture is still made. */
  thumbUrl: string | null | undefined;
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
  /** The steps so far train small photos, so those to come take longer. */
  slowerLater: boolean;
}

/** A saved model or a model file on show, instead of one in training. */
export interface OpenedModel {
  name: string;
  bytes: number;
}

export interface StudioState {
  page: PageId;
  lang: Lang;
  theme: ThemeChoice;
  /** What the theme comes to now; drawings that use its colours follow this. */
  dark: boolean;
  adapter: AdapterSummary | null;
  gpuError: string | null;
  /** Telling how to make the browser use the fast graphics card. */
  gpuHelp: boolean;
  smokeRunning: boolean;
  recommended: DeviceProfileId;
  profile: DeviceProfileId;
  settings: SettingsForm;
  /** Compare frames of a video and take the sharpest of each moment, not simply one at its time. */
  pickSharp: boolean;
  /** Train the first half of the steps with photos of half the size. */
  smallFirst: boolean;
  /** Whether a network adds points on plain surfaces once the cameras are placed. */
  addPoints: boolean;
  /** What to leave out of the photos. With nothing chosen the model for it is not even loaded. */
  leaveOut: MaskTargets;
  /** How stitched 360 degree pictures are cut into flat views. */
  views: ViewSettings;
  staged: StagedInput | null;
  importError: string | null;
  /** The project that was saved last. */
  latest: ProjectMeta | null;
  /** Opening a project or file, making the demo scene, exporting or cleaning: the buttons for these are off. */
  busy: "open" | "synthetic" | "export" | "clean" | null;
  /** How far a slow export is, 0 to 100. */
  busyPct: number | null;
  lifecycle: JobLifecycle;
  scene: string;
  source: ProjectMeta["source"] | null;
  /** Where this job is saved; null while it is not, or cannot be. */
  project: string | null;
  /** What the placement of the cameras came to. */
  sfm: SfmStats | null;
  sfmStage: string;
  sfmPct: number;
  model: ModelSummary | null;
  opened: OpenedModel | null;
  /** Nearly transparent splats are left out, in the 3D view and in exports. */
  dustFree: boolean;
  backdrop: Backdrop;
  log: readonly string[];
  logOpen: boolean;
  toast: string | null;
}

/** Frames compared for each photo when the sharpest is wanted, as in the desktop app. */
const SHARP_CANDIDATES = 10;
const SPEED_WINDOW_MS = 1000;
const PHOTO = /\.(jpe?g|png|webp)$/i;
/** Cameras whose two fisheye pictures are used as they are. */
const hasTwoLenses = (camera: CameraKind | undefined) => camera === "osv" || camera === "insv";

type ColmapFiles = Pick<SfmReconstruction, "camerasBin" | "imagesBin" | "points3dBin">;

/** Pictures per second of video, as in the desktop app. Every moment of an Osmo 360 gives two. */
const fpsOf = (camera: CameraKind | undefined) => String(hasTwoLenses(camera) ? 1 : VIDEO_FPS);

function settingsOf(id: DeviceProfileId, camera?: CameraKind): SettingsForm {
  const p = DEVICE_PROFILES[id];
  return {
    iterations: String(p.trainConfig.iterations),
    maxSplats: String(p.trainConfig.max_splats),
    maxDim: String(p.trainMaxDim),
    videoFps: fpsOf(camera),
    videoFrames: String(p.videoFrames),
  };
}

/** A scene's name as a file name, without its own extension. */
const fileName = (scene: string) => scene.replace(/\.\w{2,4}$/, "").replace(/[\\/:*?"<>|\s]+/g, "-").replace(/^-+|-+$/g, "") || "model";

/** What finds the features: LoMa, or in a build with NEXT_PUBLIC_SIFT=blood the experiment of blood/README.md. */
const matcher = () =>
  process.env.NEXT_PUBLIC_SIFT === "blood"
    ? { bloodSiftUrl: new URL("blood/sift.wasm", document.baseURI).href }
    : { lomaModelUrl: new URL("models/loma/", document.baseURI).href };

const isAbort = (err: unknown) => err instanceof DOMException && err.name === "AbortError";

const colmapOf = ({ camerasBin, imagesBin, points3dBin }: ColmapFiles): ColmapFiles => ({ camerasBin, imagesBin, points3dBin });

/**
 * The studio's one job: its input, trainer, training and saved project.
 *
 * It lives outside React so that training at 30 steps a second does not render the page at that
 * rate. Components read `state` through `useStudio`.
 */
/** A small picture of the photo a third of the way in, because the first ones are often dark or moving. */
async function thumbnailOf(sfm: SfmReconstruction): Promise<Blob> {
  const photo = sfm.imageBlobs[Math.floor(sfm.imageBlobs.length / 3)] as Blob | Uint8Array<ArrayBuffer>;
  const small = await createImageBitmap(new Blob([photo]), { resizeWidth: 320, resizeQuality: "medium" });
  const canvas = new OffscreenCanvas(small.width, small.height);
  canvas.getContext("2d")!.drawImage(small, 0, 0);
  small.close();
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.8 });
}

class StudioSession {
  state: StudioState = {
    page: "welcome",
    lang: "en",
    theme: "system",
    dark: false,
    adapter: null,
    gpuError: null,
    gpuHelp: false,
    smokeRunning: false,
    recommended: "balanced",
    profile: "balanced",
    settings: settingsOf("balanced"),
    pickSharp: false,
    smallFirst: true,
    addPoints: false,
    leaveOut: {},
    views: DEFAULT_VIEWS,
    staged: null,
    importError: null,
    latest: null,
    busy: null,
    busyPct: null,
    lifecycle: "idle",
    scene: "",
    source: null,
    project: null,
    sfm: null,
    sfmStage: "",
    sfmPct: 0,
    model: null,
    opened: null,
    dustFree: false,
    backdrop: "studio",
    log: [],
    logOpen: false,
    toast: null,
  };

  private listeners = new Set<() => void>();
  private booted = false;
  private toastTimer = 0;

  readonly projects = createProjectStore();

  /** What the user chose to leave out, or to keep; the rest follows the camera. */
  private leaveOutChosen: MaskTargets = {};
  /** Counts the chosen inputs, so that one that is still being read gives way to a newer one. */
  private staging = 0;

  private trainer: GaussianTrainer | null = null;
  /** The training that goes on. */
  private run: AbortController | null = null;
  /** The job being prepared; a newer one replaces it. */
  private job: AbortController | null = null;
  /** The placed cameras for export. The photos stay in the saved project. */
  private colmap: ColmapFiles | null = null;
  /** The opened model, as a file that is read when something needs it. */
  private file: Blob | null = null;

  /** 3D views on screen. */
  private scenes = 0;
  private cloudPending = false;
  private cloudDue = 0;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(patch: Partial<StudioState>): void {
    const before = this.state;
    this.state = { ...before, ...patch };
    const { lifecycle, sfmStage } = this.state;
    if (lifecycle !== before.lifecycle || (lifecycle === "sfm" && sfmStage !== before.sfmStage)) {
      noteJob(lifecycle === "sfm" ? sfmStage : lifecycle === "ready" || lifecycle === "training" ? this.t("proc.stage.training") : null);
    }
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
    this.set({ dark: isDark() });
    document.documentElement.lang = prefs.lang;
    onSystemThemeChange(() => this.set({ dark: isDark() }));

    void this.refreshLatest();
    const ended = endedAt();
    if (ended) {
      const note = this.t("handheld.ended", ended);
      this.log(note);
      this.toast(note);
    }
    try {
      const adapter = await initWebGpu();
      const { id, label } = recommendDeviceProfile(adapter);
      this.set({ adapter, gpuError: null, recommended: id, profile: id, settings: settingsOf(id, this.state.staged?.camera) });
      this.log(`Initialized WebGPU (${adapter.name}, ${adapter.backend}). Auto-selected "${label}" profile.`);
      const kind = gpuKind(adapter.name);
      if (this.gpuSwitch && (kind === "integrated" || kind === "software") && !gpuHelpHidden()) this.set({ gpuHelp: true });
    } catch (err) {
      this.set({ gpuError: err instanceof Error ? err.message : String(err), gpuHelp: this.gpuSwitch !== null && !gpuHelpHidden() });
      this.log(`WebGPU init failed: ${String(err)}`);
    }
  }

  /** Null where the browser uses the fast graphics card when asked. */
  get gpuSwitch(): GpuSwitch | null {
    return typeof navigator === "undefined" ? null : gpuSwitch(navigator.userAgent);
  }

  showGpuHelp = (): void => this.set({ gpuHelp: true });

  hideGpuHelp = (): void => {
    keepGpuHelpHidden();
    this.set({ gpuHelp: false });
  };

  copyGpuFlag = async (): Promise<void> => {
    const flag = this.gpuSwitch?.flag;
    if (!flag) return;
    const copied = await navigator.clipboard.writeText(flag).then(() => true, () => false);
    this.toast(this.t(copied ? "gpu_help.copied" : "gpu_help.not_copied"));
  };

  navigate = (page: PageId): void => {
    this.set({ page });
  };

  setTheme = (theme: ThemeChoice): void => {
    applyTheme(theme);
    savePrefs({ lang: this.state.lang, theme });
    this.set({ theme, dark: isDark() });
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
    this.log(`${what}: ${err instanceof Error ? err.message : String(err)}`);
    this.toast(`${what}: ${this.reason(err)}`);
  }

  /** The error in the user's words, where there are some for it. */
  reason(err: unknown): string {
    if (err instanceof ProjectStorageError) {
      const mb = (bytes = 0) => Math.ceil(bytes / 1e6).toLocaleString();
      return this.t(`error.storage_${err.code}`, mb(err.needed), mb(err.free));
    }
    if (err instanceof SplatFormatError) return this.t(`error.model_${err.code}`);
    if (err instanceof CameraInputError) return this.t(`error.camera_${err.code}`);
    return err instanceof Error ? err.message : String(err);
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
    this.set({ profile: id, settings: settingsOf(id, this.state.staged?.camera) });
    const { label } = DEVICE_PROFILES[id];
    this.log(`Switched profile to "${label}".`);
    this.toast(this.t("toast.profile_switched", label));
  };

  resetProfile = (): void => this.set({ settings: settingsOf(this.state.profile, this.state.staged?.camera), pickSharp: false, smallFirst: true, addPoints: false });

  editSetting = (key: keyof SettingsForm, value: string): void => {
    this.set({ settings: { ...this.state.settings, [key]: value } });
  };

  togglePickSharp = (): void => this.set({ pickSharp: !this.state.pickSharp });

  toggleSmallFirst = (): void => this.set({ smallFirst: !this.state.smallFirst });
  toggleAddPoints = (): void => this.set({ addPoints: !this.state.addPoints });

  toggleLeaveOut = (target: keyof MaskTargets): void => {
    this.leaveOutChosen = { ...this.leaveOutChosen, [target]: !this.state.leaveOut[target] };
    this.set({ leaveOut: this.leaveOutFor(this.state.staged?.camera) });
  };

  /** As in the desktop app, the sky of an Osmo 360 is left out unless the user wants it. */
  private leaveOutFor(camera: CameraKind | undefined): MaskTargets {
    return { ...(hasTwoLenses(camera) && { sky: true }), ...this.leaveOutChosen };
  }

  editViews = (views: Partial<ViewSettings>): void => this.set({ views: { ...this.state.views, ...views } });

  private get options() {
    const { settings, profile, pickSharp, smallFirst } = this.state;
    const p = DEVICE_PROFILES[profile];
    return {
      maxDim: Number(settings.maxDim) || p.trainMaxDim,
      videoFps: Number(settings.videoFps) || Number(fpsOf(this.state.staged?.camera)),
      videoFrames: Number(settings.videoFrames) || p.videoFrames,
      candidates: pickSharp ? SHARP_CANDIDATES : 1,
      pictureBytes: p.pictureBytes,
      trainConfig: {
        iterations: Number(settings.iterations) || p.trainConfig.iterations,
        max_splats: Number(settings.maxSplats) || p.trainConfig.max_splats,
        schedule: smallFirst ? ("coarse" as const) : ("off" as const),
      },
    };
  }

  // ---- Choosing the input ------------------------------------------------------------

  private stage(staged: StagedInput | null, importError: string | null = null): void {
    const old = this.state.staged?.thumbUrl;
    if (old && old !== staged?.thumbUrl) URL.revokeObjectURL(old);
    this.staging++;
    const { settings, staged: before } = this.state;
    const camera = staged?.camera;
    // A number the user typed stays.
    const videoFps = settings.videoFps === fpsOf(before?.camera) ? fpsOf(camera) : settings.videoFps;
    this.set({ staged, importError, leaveOut: this.leaveOutFor(camera), settings: { ...settings, videoFps } });
  }

  /** Stage what `read` finds out about the files, unless others were chosen in the meantime. */
  private async stageRead(read: () => Promise<StagedInput>): Promise<void> {
    const turn = ++this.staging;
    const result = await read().catch((err: unknown) => this.reason(err));
    if (turn !== this.staging) return;
    if (typeof result === "string") this.stage(null, result);
    else this.stage(result);
  }

  /** The pictures come from an ordinary camera, or are stitched 360 degree ones after all. */
  setCamera = (camera: "normal" | "equirect"): void => {
    const { staged } = this.state;
    if (staged && !hasTwoLenses(staged.camera)) this.stage({ ...staged, camera });
  };

  clearStaged = (): void => this.stage(null);

  stagePhotos = async (files: File[]): Promise<void> => {
    const photos = files.filter((f) => PHOTO.test(f.name));
    if (photos.length < 2) {
      this.stage(null, this.t("import.drop_error"));
      return;
    }
    await this.stageRead(async () => {
      // A photo that cannot be read is reported when the model is built.
      const first = await createImageBitmap(photos[0]).catch(() => null);
      const seen = first && recognizePhotos(first.width, first.height);
      first?.close();
      return {
        kind: "photos",
        camera: seen?.kind ?? "normal",
        seen,
        files: photos,
        label: `${photos.length} photos`,
        totalBytes: photos.reduce((sum, f) => sum + f.size, 0),
        thumbUrl: URL.createObjectURL(photos[0]),
      };
    });
  };

  /** One video. Of several files only the two of an Insta360 with one for each lens belong together. */
  stageVideo = async (chosen: File[]): Promise<void> => {
    const files: File[] = lensPair(chosen) ?? chosen.slice(0, 1);
    const [file] = files;
    await this.stageRead(async () => {
      const seen = await recognizeVideo(files);
      return {
        kind: "video",
        camera: seen?.kind ?? "normal",
        seen,
        files,
        label: file.name,
        totalBytes: files.reduce((sum, f) => sum + f.size, 0),
        thumbUrl: undefined,
      };
    });
    const isStaged = () => this.state.staged?.files[0] === file;
    if (!isStaged()) return;
    const picture = await previewVideo(files).catch(() => null);
    // The camera may have been corrected in the meantime, or another file chosen.
    if (isStaged()) this.set({ staged: { ...this.state.staged!, thumbUrl: picture && URL.createObjectURL(picture) } });
  };

  stageColmap = (files: File[]): void => {
    if (files.length === 0) return;
    const photo = files.find((f) => PHOTO.test(f.name));
    this.stage({
      kind: "colmap",
      camera: "normal",
      seen: null,
      files,
      label: files[0].webkitRelativePath?.split("/")[0] || "COLMAP dataset",
      totalBytes: files.reduce((sum, f) => sum + f.size, 0),
      thumbUrl: photo ? URL.createObjectURL(photo) : null,
    });
  };

  stageDropped = (files: File[]): void => {
    if (files.length === 0) return;
    const videos = files.filter((f) => f.type.startsWith("video/") || /\.(mp4|mov|webm|m4v|mkv|osv|insv)$/i.test(f.name));
    if (videos.length > 0) void this.stageVideo(videos);
    else if (files.some((f) => /^(cameras|images|points3d)\.(bin|txt)$/i.test(f.name))) this.stageColmap(files);
    else void this.stagePhotos(files);
  };

  // ---- Building a model --------------------------------------------------------------

  /** Build the model from the chosen input, from photos to the trained splats. */
  build = async (): Promise<void> => {
    const { staged, views, leaveOut, addPoints, profile } = this.state;
    if (!staged) return;
    const { maxDim, videoFps, videoFrames, candidates, pictureBytes, trainConfig } = this.options;

    if (staged.kind === "colmap") {
      await this.prepare(staged.label, "COLMAP load", async (signal) => {
        this.set({ source: "colmap" });
        this.log(`Parsing COLMAP folder (${staged.files.length} files)…`);
        return GaussianTrainer.createFromColmapFiles(staged.files, { maxDim, config: trainConfig, photoMemory: pictureBytes, signal, onPhoto: this.photoLoaded });
      });
      return;
    }

    const { kind: source, camera, seen, files } = staged;
    await this.prepare(staged.label, "Reconstruction", async (signal) => {
      this.set({ source });
      const options = {
        maxDim,
        trainConfig,
        photoMemory: pictureBytes,
        onSampling: (sampling: Sampling) => {
          if (!signal.aborted) this.sampled(sampling);
        },
        sfm: {
          ...matcher(),
          denseFeatures: DEVICE_PROFILES[profile].denseFeatures,
          depth: addPoints ? { modelUrl: new URL("models/da3/", document.baseURI).href, settings: DEVICE_PROFILES[profile].depth } : undefined,
          // The masks of a stitched panorama would have to reach its flat views too, which is not done yet.
          masks: camera === "equirect" ? undefined : { modelUrl: new URL("models/eomt/", document.baseURI).href, targets: leaveOut },
          focal35mm: (camera === "normal" && seen?.focal35mm) || undefined,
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
        hasTwoLenses(camera)
          ? await GaussianTrainer.createFromLenses(files, { ...options, capture: { fps: videoFps, maxPhotos: videoFrames, candidates } })
          : camera === "equirect"
            ? await GaussianTrainer.createFromPanoramas(source === "video" ? files[0] : files, {
                ...options,
                capture: { fps: videoFps, maxPanoramas: videoFrames, candidates, views },
              })
            : source === "video"
              ? await GaussianTrainer.createFromVideo(files[0], { ...options, video: { fps: videoFps, maxFrames: videoFrames, candidates } })
              : await GaussianTrainer.createFromPhotos(files, options);
      if (!signal.aborted) {
        this.setSfm(sfm);
        await this.createProject(staged.label, source, sfm, signal);
      }
      return trainer;
    });
  };

  private photoLoaded = (done: number, total: number): void => jobLog.add([{ type: "loading", what: "photos", done, total }]);

  /** Says how many photos a video gives, and why when they are fewer than the settings ask for. */
  private sampled({ durationSec, askedFps, fps, photos, limit }: Sampling): void {
    const seconds = Math.round(durationSec);
    this.log(`Taking ${photos} photos from ${seconds} s of video (${+fps.toFixed(2)} moments a second).`);
    if (!limit) return;
    const note = this.t(`media.fps_lowered_${limit}`, askedFps, +fps.toFixed(2), seconds, photos);
    this.log(note);
    this.toast(note);
  }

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

  /** Train a project from its saved cameras. The model it had is replaced when the new one is done. */
  trainProject = async (id: string): Promise<void> => {
    if (this.isBusy()) return;
    this.set({ busy: "open" });
    try {
      const saved = await this.openSaved(id);
      const sfm = await this.projects.openSfm(id);
      if (!sfm) throw new ProjectStorageError("missing", "The project has no cameras");
      const { maxDim, pictureBytes, trainConfig } = this.options;
      await this.prepare(saved.meta.name, "Training", async (signal) => {
        this.setSfm(sfm);
        this.set({ source: saved.meta.source, project: id });
        jobLog.load(saved.cameras.photos, mapOfSaved(sfm, saved.report?.up), {
          ...(saved.report ?? { steps: {}, cameras: [], up: null }),
          trainMs: null,
          training: [],
          refines: [],
        });
        return GaussianTrainer.createFromSfm(sfm, { maxDim, config: trainConfig, photoMemory: pictureBytes, signal, onPhoto: this.photoLoaded });
      });
    } catch (err) {
      this.fail(this.t("error.open"), err);
    } finally {
      this.set({ busy: null });
    }
  };

  retrain = async (): Promise<void> => {
    const { project } = this.state;
    if (project) await this.trainProject(project);
  };

  cancel = (): void => {
    if (!this.job) return;
    this.job.abort();
    this.log("Cancelled the job.");
    this.toast(this.t("toast.sfm_cancelled"));
  };

  /** Whether a job would be lost by opening something else; says so if it is. */
  private isBusy(): boolean {
    const working = ["sfm", "training", "paused"].includes(this.state.lifecycle);
    if (working) this.toast(this.t("toast.job_running"));
    return working || this.state.busy !== null;
  }

  /** Forget the job, so that another can take its place. */
  private reset(scene: string): void {
    this.job?.abort();
    this.job = null;
    this.run?.abort();
    this.run = null;
    // Free the old model first: two of them may not fit on the GPU.
    this.trainer?.dispose();
    this.trainer = null;
    this.colmap = null;
    this.file = null;
    jobLog.clear();
    this.set({
      lifecycle: "idle",
      scene,
      source: null,
      project: null,
      sfm: null,
      sfmStage: "",
      sfmPct: 0,
      model: null,
      opened: null,
      dustFree: false,
    });
  }

  /** Replace the current job by a new one, and train what `make` returns. */
  private async prepare(
    scene: string,
    what: string,
    make: (signal: AbortSignal) => Promise<GaussianTrainer>
  ): Promise<void> {
    this.reset(scene);
    const job = new AbortController();
    this.job = job;
    this.set({ page: "process", lifecycle: "sfm", sfmStage: this.t("process.sfm_running") });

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
    this.colmap = colmapOf(sfm);
    this.set({ sfm: s });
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
    this.set({
      lifecycle: "ready",
      model: {
        step: trainer.stepCount,
        total: trainer.totalSteps,
        splats: trainer.numSplats,
        views,
        loss: null,
        psnr: null,
        stepMs: null,
        slowerLater: false,
      },
    });
    this.log(`Loaded ${this.state.scene}: ${views} views, ${trainer.numSplats.toLocaleString()} initial splats.`);
    for (const note of trainer.plan().notes) this.log(`Plan: ${note}`);
  }

  // ---- Training ----------------------------------------------------------------------

  toggleTraining = (): void => {
    if (this.run) {
      this.run.abort();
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
    const run = new AbortController();
    this.run = run;
    this.set({ dustFree: false, ...(steps === Infinity ? { lifecycle: "training" as const } : {}) });
    jobLog.trainingGoesOn();

    let stepMs = this.state.model?.stepMs ?? null;
    let timed = { at: performance.now(), step: trainer.stepCount };
    const onSteps = (batch: StepStats[]) => {
      if (this.trainer !== trainer) return;
      for (const stats of batch) {
        jobLog.trained(stats);
        if (stats.saturation) {
          this.log(`Growth has saturated at ${stats.saturation.splats.toLocaleString()} splats: ending at step ${stats.total}.`);
        }
      }
      const last = batch[batch.length - 1];
      const now = performance.now();
      if (now - timed.at > SPEED_WINDOW_MS) {
        stepMs = (now - timed.at) / (last.step - timed.step);
        timed = { at: now, step: last.step };
      }
      this.set({
        model: {
          step: last.step,
          total: last.total,
          splats: last.num_splats,
          views: trainer.numViews,
          loss: Number.isFinite(last.loss) ? last.loss : null,
          psnr: last.psnr,
          stepMs,
          slowerLater: last.shrink > 1,
        },
      });
      if (now > this.cloudDue) void this.requestCloud();
    };

    try {
      await trainer.train({ steps, signal: run.signal, onSteps });
    } catch (err) {
      if (this.trainer === trainer) {
        this.set({ lifecycle: "failed" });
        this.fail(this.t("error.training"), err);
      }
    }

    // Another model or run may have taken over while the last step ran.
    if (this.trainer !== trainer || (this.run && this.run !== run)) return;
    this.run = null;
    void this.requestCloud();
    if (this.state.lifecycle === "training" && trainer.stepCount >= trainer.totalSteps) await this.finish();
  }

  /** End the training here and keep the model. It can still be trained on. */
  finish = async (): Promise<void> => {
    const { trainer } = this;
    if (!trainer) return;
    this.run?.abort();
    this.run = null;
    this.set({ lifecycle: "complete" });
    const [steps, splats] = [trainer.stepCount.toLocaleString(), trainer.numSplats.toLocaleString()];
    this.log(`Finished ${steps} steps (${splats} splats).`);
    this.toast(this.t(this.state.project ? "toast.train_done" : "toast.train_done_unsaved", steps, splats));
    await this.saveModel(trainer);
  };

  // ---- 3D view -----------------------------------------------------------------------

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
    const { trainer } = this;
    if (!trainer || this.cloudPending || this.scenes === 0 || document.hidden || this.state.dustFree) return;
    if (jobLog.splats?.step === trainer.stepCount) return;
    this.cloudPending = true;
    try {
      const started = performance.now();
      const cloud = await trainer.splatCloud();
      const ended = performance.now();
      this.cloudDue = ended + restAfterCopy(ended - started, cloud?.count ?? 0);
      if (cloud && trainer === this.trainer && !this.state.dustFree) jobLog.setSplats(cloud);
    } catch (err) {
      if (trainer === this.trainer) this.log(`3D view failed: ${String(err)}`);
    } finally {
      this.cloudPending = false;
    }
  }

  setBackdrop = (backdrop: Backdrop): void => this.set({ backdrop });

  // ---- Saving ------------------------------------------------------------------------

  /** The model on show as a `.ply` of the caller's own. */
  private async modelPly(): Promise<Uint8Array> {
    if (this.trainer) return this.trainer.exportPly();
    if (!this.file) throw new Error("There is no model.");
    return readSplats(this.file);
  }

  exportModel = async (to: SplatFormat): Promise<void> => {
    if (this.state.busy) return;
    this.set({ busy: "export" });
    try {
      this.log(`Exporting .${to}…`);
      const ply = await this.modelPly();
      const { bytes, splats } = await convertSplats(ply, to, {
        minOpacity: this.state.dustFree ? DUST_MIN_OPACITY : undefined,
        onProgress: (progress) => this.set({ busyPct: Math.floor(progress * 100) }),
      });
      const name = `${fileName(this.state.scene)}.${to}`;
      const mb = (bytes.byteLength / 1e6).toFixed(1);
      downloadBytes(bytes, name);
      this.log(`Downloaded ${name} (${splats.toLocaleString()} splats, ${mb} MB).`);
      this.toast(this.t("toast.model_exported", name, mb));
    } catch (err) {
      this.fail(this.t("error.export"), err);
    } finally {
      this.set({ busy: null, busyPct: null });
    }
  };

  /** Leave nearly transparent splats out of the view and of exports. The model itself stays whole. */
  reduceDust = async (): Promise<void> => {
    if (this.state.busy || this.state.dustFree) return;
    this.set({ busy: "clean" });
    try {
      const { trainer, file } = this;
      const before = trainer?.numSplats ?? jobLog.splats?.count ?? 0;
      const model = file ?? new Blob([(await this.modelPly()) as Uint8Array<ArrayBuffer>]);
      const cloud = await viewSplats(model, { minOpacity: DUST_MIN_OPACITY });
      if (trainer !== this.trainer || file !== this.file || this.run) return;
      this.set({ dustFree: true });
      jobLog.setSplats(cloud);
      this.toast(this.t("toast.dust_reduced", Math.max(0, before - cloud.count).toLocaleString()));
    } catch (err) {
      this.fail(this.t("error.clean"), err);
    } finally {
      this.set({ busy: null });
    }
  };

  /** Save the placed cameras of this job for other programs. */
  exportColmap = (): void => {
    if (!this.colmap) return;
    downloadBytes(this.colmap.camerasBin, "cameras.bin");
    downloadBytes(this.colmap.imagesBin, "images.bin");
    downloadBytes(this.colmap.points3dBin, "points3D.bin");
    this.log("Downloaded cameras.bin, images.bin, and points3D.bin.");
    this.toast(this.t("toast.colmap_exported"));
  };

  // ---- Projects ----------------------------------------------------------------------

  refreshLatest = async (): Promise<void> => {
    this.set({ latest: (await this.projects.list().catch(() => []))[0] ?? null });
  };

  /** Delete a project for good. A model in training goes on, without a place to be saved. */
  removeProject = async (id: string): Promise<void> => {
    await this.projects.remove(id);
    if (this.state.project !== id) return;
    this.set({ project: null });
    if (this.state.opened) this.reset("");
  };

  private async createProject(name: string, source: ProjectMeta["source"], sfm: SfmReconstruction, signal: AbortSignal): Promise<void> {
    try {
      const { id } = await this.projects.create({ name, source }, sfm);
      if (!signal.aborted) this.set({ project: id });
      await this.projects.saveThumbnail(id, await thumbnailOf(sfm));
      this.log("Saved the cameras and photos as a project.");
      await this.refreshLatest();
    } catch (err) {
      // Training goes on; the model can still be downloaded.
      this.fail(this.t("error.save"), err);
    }
  }

  private async saveModel(trainer: GaussianTrainer): Promise<void> {
    const { project, model } = this.state;
    if (!project || !model) return;
    try {
      const report = jobLog.report();
      await this.projects.saveModel(project, await trainer.exportPly(), {
        splats: trainer.numSplats,
        steps: trainer.stepCount,
        psnr: jobLog.psnr,
      });
      await this.projects.saveReport(project, report);
      this.log("Saved the model in its project.");
    } catch (err) {
      if (trainer === this.trainer) this.fail(this.t("error.save"), err);
    }
    await this.refreshLatest();
  }

  private async openSaved(id: string) {
    const [list, cameras, report] = await Promise.all([
      this.projects.list(),
      this.projects.openCameras(id),
      this.projects.openReport(id),
    ]);
    const meta = list.find((project) => project.id === id);
    if (!meta || !cameras) throw new ProjectStorageError("missing", "This project is not there any more");
    return { meta, cameras, report };
  }

  /** Show a saved project: its model, or its cameras and points when it was never trained. */
  openProject = async (id: string): Promise<void> => {
    if (this.isBusy()) return;
    this.set({ busy: "open" });
    try {
      const [{ meta, cameras, report }, file] = await Promise.all([this.openSaved(id), this.projects.openModel(id)]);
      const cloud = file && (await viewSplats(file));
      this.reset(meta.name);
      this.colmap = colmapOf(cameras);
      this.file = file;
      jobLog.load(cameras.photos, mapOfSaved(cameras, report?.up), report);
      if (cloud) jobLog.setSplats(cloud);
      this.set({
        page: "result",
        source: meta.source,
        project: id,
        sfm: cameras.stats,
        opened: file && { name: meta.name, bytes: file.size },
      });
      this.log(`Opened the project "${meta.name}".`);
    } catch (err) {
      this.fail(this.t("error.open"), err);
    } finally {
      this.set({ busy: null });
    }
  };

  /** Show a model file from the computer. */
  openFile = async (file: File): Promise<void> => {
    if (this.isBusy()) return;
    this.set({ busy: "open" });
    try {
      const cloud = await viewSplats(file);
      this.reset(file.name.replace(/\.(ply|spz|sog)$/i, ""));
      this.file = file;
      jobLog.setSplats(cloud);
      this.set({ page: "result", opened: { name: file.name, bytes: file.size } });
      this.log(`Opened ${file.name} (${cloud.count.toLocaleString()} splats).`);
    } catch (err) {
      this.fail(this.t("error.open"), err);
    } finally {
      this.set({ busy: null });
    }
  };
}

export const studio = new StudioSession();

// Lets tests feed the pages without a GPU. Not in the published app.
if (process.env.NODE_ENV !== "production" || process.env.NEXT_PUBLIC_TEST_HOOKS) Object.assign(globalThis, { po3dgs: { studio, jobLog, resourceMonitor } });

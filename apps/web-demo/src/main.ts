import {
  AdapterSummary,
  CachedSessionMeta,
  DEVICE_PROFILES,
  DeviceProfile,
  DeviceProfileId,
  GaussianTrainer,
  SfmReconstruction,
  clearOpfsSession,
  downloadBytes,
  drawRgbaToCanvas,
  getOpfsSessionMeta,
  initWebGpu,
  loadSfmSessionFromOpfs,
  recommendDeviceProfile,
  runSmokeTest,
  saveSfmSessionToOpfs,
} from "@po3dgs/web-sdk";
import { drawLossChart, type LossPoint } from "./chart.js";
import { applyDomTranslations, getLang, setLang, t, tf, type I18nKey, type Lang } from "./i18n.js";
import {
  applyTheme,
  cycleTheme,
  getThemeChoice,
  loadPrefs,
  onSystemThemeChange,
  savePrefs,
  type ThemeChoice,
} from "./theme.js";

type PageId = "import" | "settings" | "process" | "result" | "history";
type JobLifecycle = "idle" | "sfm" | "ready" | "training" | "paused" | "complete" | "cancelled" | "failed";
type StageStatus = "pending" | "active" | "done" | "failed";
type StagedInput =
  | { kind: "photos"; files: File[]; label: string; totalBytes: number; thumbUrl: string | null }
  | { kind: "video"; file: File; label: string; totalBytes: number; thumbUrl: string | null }
  | { kind: "colmap"; files: File[]; label: string; totalBytes: number; thumbUrl: string | null };

// ---- DOM References ------------------------------------------------------------------

const gpuChip = document.getElementById("gpuChip") as HTMLDivElement;
const gpuDot = document.getElementById("gpuDot") as HTMLSpanElement;
const gpuStatus = document.getElementById("gpuStatus") as HTMLSpanElement;
const smokeBtn = document.getElementById("smokeBtn") as HTMLButtonElement;
const settingsSmokeBtn = document.getElementById("settingsSmokeBtn") as HTMLButtonElement;
const langToggleBtn = document.getElementById("langToggleBtn") as HTMLButtonElement;
const themeToggleBtn = document.getElementById("themeToggleBtn") as HTMLButtonElement;

const railItems = Array.from(document.querySelectorAll<HTMLButtonElement>(".rail-item"));
const railOpfsDot = document.getElementById("railOpfsDot") as HTMLSpanElement;
const railLogBtn = document.getElementById("railLogBtn") as HTMLButtonElement;
const railLogCount = document.getElementById("railLogCount") as HTMLSpanElement;

const pages: Record<PageId, HTMLElement> = {
  import: document.getElementById("page-import") as HTMLElement,
  settings: document.getElementById("page-settings") as HTMLElement,
  process: document.getElementById("page-process") as HTMLElement,
  result: document.getElementById("page-result") as HTMLElement,
  history: document.getElementById("page-history") as HTMLElement,
};

// Import page
const photosInput = document.getElementById("photosInput") as HTMLInputElement;
const videoInput = document.getElementById("videoInput") as HTMLInputElement;
const colmapInput = document.getElementById("colmapInput") as HTMLInputElement;
const dropZone = document.getElementById("dropZone") as HTMLDivElement;
const pickPhotosBtn = document.getElementById("pickPhotosBtn") as HTMLButtonElement;
const pickVideoBtn = document.getElementById("pickVideoBtn") as HTMLButtonElement;
const pickColmapBtn = document.getElementById("pickColmapBtn") as HTMLButtonElement;
const syntheticBtn = document.getElementById("syntheticBtn") as HTMLButtonElement;
const importHistoryBtn = document.getElementById("importHistoryBtn") as HTMLButtonElement;
const importOpfsCard = document.getElementById("importOpfsCard") as HTMLDivElement;
const importOpfsText = document.getElementById("importOpfsText") as HTMLSpanElement;
const importRestoreOpfsBtn = document.getElementById("importRestoreOpfsBtn") as HTMLButtonElement;
const importManageOpfsBtn = document.getElementById("importManageOpfsBtn") as HTMLButtonElement;
const importErrorCard = document.getElementById("importErrorCard") as HTMLDivElement;
const importErrorText = document.getElementById("importErrorText") as HTMLDivElement;
const stagedCard = document.getElementById("stagedCard") as HTMLDivElement;
const stagedThumbWrap = document.getElementById("stagedThumbWrap") as HTMLDivElement;
const stagedThumbImg = document.getElementById("stagedThumbImg") as HTMLImageElement;
const stagedTitle = document.getElementById("stagedTitle") as HTMLHeadingElement;
const stagedKindPill = document.getElementById("stagedKindPill") as HTMLSpanElement;
const stagedFacts = document.getElementById("stagedFacts") as HTMLDivElement;
const stagedHint = document.getElementById("stagedHint") as HTMLParagraphElement;
const stagedClearBtn = document.getElementById("stagedClearBtn") as HTMLButtonElement;
const stagedConfigureBtn = document.getElementById("stagedConfigureBtn") as HTMLButtonElement;
const stagedBuildBtn = document.getElementById("stagedBuildBtn") as HTMLButtonElement;

// Settings page
const profileCards = Array.from(document.querySelectorAll<HTMLButtonElement>(".profile-card"));
const recBadges = Array.from(document.querySelectorAll<HTMLElement>(".rec-badge"));
const totalStepsInput = document.getElementById("totalSteps") as HTMLInputElement;
const maxSplatsInput = document.getElementById("maxSplats") as HTMLInputElement;
const maxDimInput = document.getElementById("maxDim") as HTMLInputElement;
const videoFramesInput = document.getElementById("videoFrames") as HTMLInputElement;
const resetProfileBtn = document.getElementById("resetProfileBtn") as HTMLButtonElement;
const themeChoiceBtns = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-theme-choice]"));
const langChoiceBtns = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-lang-choice]"));
const diagAdapter = document.getElementById("diagAdapter") as HTMLElement;
const diagBackend = document.getElementById("diagBackend") as HTMLElement;
const diagBuffer = document.getElementById("diagBuffer") as HTMLElement;
const diagProfile = document.getElementById("diagProfile") as HTMLElement;
const settingsBackBtn = document.getElementById("settingsBackBtn") as HTMLButtonElement;
const settingsNoInputNote = document.getElementById("settingsNoInputNote") as HTMLSpanElement;
const settingsStartBtn = document.getElementById("settingsStartBtn") as HTMLButtonElement;

// Process page
const processIdle = document.getElementById("processIdle") as HTMLDivElement;
const processActive = document.getElementById("processActive") as HTMLDivElement;
const processToImportBtn = document.getElementById("processToImportBtn") as HTMLButtonElement;
const processIdleRestoreBtn = document.getElementById("processIdleRestoreBtn") as HTMLButtonElement;
const processJobName = document.getElementById("processJobName") as HTMLHeadingElement;
const processStatePill = document.getElementById("processStatePill") as HTMLSpanElement;
const processStageInline = document.getElementById("processStageInline") as HTMLSpanElement;
const cancelSfmBtn = document.getElementById("cancelSfmBtn") as HTMLButtonElement;
const startPauseBtn = document.getElementById("startPauseBtn") as HTMLButtonElement;
const stepOnceBtn = document.getElementById("stepOnceBtn") as HTMLButtonElement;
const processOpenResultBtn = document.getElementById("processOpenResultBtn") as HTMLButtonElement;
const processLogBtn = document.getElementById("processLogBtn") as HTMLButtonElement;
const processProgressBar = document.getElementById("processProgressBar") as HTMLDivElement;
const sfmProgressCard = document.getElementById("sfmProgressCard") as HTMLDivElement;
const sfmStageText = document.getElementById("sfmStageText") as HTMLSpanElement;
const sfmPctText = document.getElementById("sfmPctText") as HTMLElement;
const sfmSummaryInline = document.getElementById("sfmSummaryInline") as HTMLDivElement;
const sfmSummaryText = document.getElementById("sfmSummaryText") as HTMLSpanElement;
const processExportColmapBtn = document.getElementById("processExportColmapBtn") as HTMLButtonElement;
const mStep = document.getElementById("mStep") as HTMLDivElement;
const mLoss = document.getElementById("mLoss") as HTMLDivElement;
const mSplats = document.getElementById("mSplats") as HTMLDivElement;
const mSpeed = document.getElementById("mSpeed") as HTMLDivElement;
const processViewerSlot = document.getElementById("processViewerSlot") as HTMLDivElement;
const lossChartCanvas = document.getElementById("lossChartCanvas") as HTMLCanvasElement;
const lossLatestBadge = document.getElementById("lossLatestBadge") as HTMLSpanElement;

// Result page
const resultPageTitle = document.getElementById("resultPageTitle") as HTMLHeadingElement;
const resultTopExportPlyBtn = document.getElementById("resultTopExportPlyBtn") as HTMLButtonElement;
const resultViewerSlot = document.getElementById("resultViewerSlot") as HTMLDivElement;
const resultNoModel = document.getElementById("resultNoModel") as HTMLParagraphElement;
const resultModelGrid = document.getElementById("resultModelGrid") as HTMLDListElement;
const resScene = document.getElementById("resScene") as HTMLElement;
const resSplats = document.getElementById("resSplats") as HTMLElement;
const resViews = document.getElementById("resViews") as HTMLElement;
const resSteps = document.getElementById("resSteps") as HTMLElement;
const resState = document.getElementById("resState") as HTMLElement;
const resCams = document.getElementById("resCams") as HTMLElement;
const resPoints = document.getElementById("resPoints") as HTMLElement;
const resRmse = document.getElementById("resRmse") as HTMLElement;
const resSfmRows = Array.from(document.querySelectorAll<HTMLElement>(".res-sfm-row"));
const exportPlyBtn = document.getElementById("exportPlyBtn") as HTMLButtonElement;
const downloadColmapBtn = document.getElementById("downloadColmapBtn") as HTMLButtonElement;
const resultContinueBtn = document.getElementById("resultContinueBtn") as HTMLButtonElement;
const resultNewJobBtn = document.getElementById("resultNewJobBtn") as HTMLButtonElement;

// History page
const historyRefreshBtn = document.getElementById("historyRefreshBtn") as HTMLButtonElement;
const histKpiSessions = document.getElementById("histKpiSessions") as HTMLDivElement;
const histKpiCams = document.getElementById("histKpiCams") as HTMLDivElement;
const histKpiPoints = document.getElementById("histKpiPoints") as HTMLDivElement;
const histKpiRmse = document.getElementById("histKpiRmse") as HTMLDivElement;
const historyEmptyCard = document.getElementById("historyEmptyCard") as HTMLDivElement;
const historyToImportBtn = document.getElementById("historyToImportBtn") as HTMLButtonElement;
const historySessionCard = document.getElementById("historySessionCard") as HTMLDivElement;
const historySessionTitle = document.getElementById("historySessionTitle") as HTMLHeadingElement;
const historySessionMeta = document.getElementById("historySessionMeta") as HTMLDivElement;
const restoreOpfsBtn = document.getElementById("restoreOpfsBtn") as HTMLButtonElement;
const historyExportColmapBtn = document.getElementById("historyExportColmapBtn") as HTMLButtonElement;
const clearOpfsBtn = document.getElementById("clearOpfsBtn") as HTMLButtonElement;

// Shared Viewer Stage
const viewerStage = document.getElementById("viewerStage") as HTMLDivElement;
const modeCompareBtn = document.getElementById("modeCompareBtn") as HTMLButtonElement;
const modeOrbitBtn = document.getElementById("modeOrbitBtn") as HTMLButtonElement;
const ribbonCompareGroup = document.getElementById("ribbonCompareGroup") as HTMLDivElement;
const ribbonOrbitGroup = document.getElementById("ribbonOrbitGroup") as HTMLDivElement;
const prevViewBtn = document.getElementById("prevViewBtn") as HTMLButtonElement;
const nextViewBtn = document.getElementById("nextViewBtn") as HTMLButtonElement;
const viewSlider = document.getElementById("viewSlider") as HTMLInputElement;
const viewIdxLabel = document.getElementById("viewIdxLabel") as HTMLSpanElement;
const layoutWipeBtn = document.getElementById("layoutWipeBtn") as HTMLButtonElement;
const layoutSplitBtn = document.getElementById("layoutSplitBtn") as HTMLButtonElement;
const orbitResetBtn = document.getElementById("orbitResetBtn") as HTMLButtonElement;
const orbitPresetBtns = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-orbit-preset]"));
const orbitAutoRotateBtn = document.getElementById("orbitAutoRotateBtn") as HTMLButtonElement;
const backdropBtns = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-backdrop]"));
const viewportFrame = document.getElementById("viewportFrame") as HTMLDivElement;
const viewerEmptyOverlay = document.getElementById("viewerEmptyOverlay") as HTMLDivElement;
const compareContainer = document.getElementById("compareContainer") as HTMLDivElement;
const gtCanvas = document.getElementById("gtCanvas") as HTMLCanvasElement;
const renderCanvas = document.getElementById("renderCanvas") as HTMLCanvasElement;
const orbitWrap = document.getElementById("orbitWrap") as HTMLDivElement;
const orbitCanvas = document.getElementById("orbitCanvas") as HTMLCanvasElement;

// Log Drawer & Toast
const logDrawer = document.getElementById("logDrawer") as HTMLElement;
const logBox = document.getElementById("logBox") as HTMLPreElement;
const logEntryCount = document.getElementById("logEntryCount") as HTMLSpanElement;
const clearLogBtn = document.getElementById("clearLogBtn") as HTMLButtonElement;
const closeLogBtn = document.getElementById("closeLogBtn") as HTMLButtonElement;
const toastEl = document.getElementById("toast") as HTMLDivElement;

// ---- Application State ---------------------------------------------------------------

let currentPage: PageId = "import";
let gpuAdapter: AdapterSummary | null = null;
let gpuInitFailed = false;
let recommendedProfileId: DeviceProfileId = "balanced";
let activeProfile: DeviceProfile = DEVICE_PROFILES.balanced;

let stagedInput: StagedInput | null = null;
let cachedOpfsMeta: CachedSessionMeta | null = null;

let trainer: GaussianTrainer | null = null;
let currentSceneLabel = "";
let lastSfm: SfmReconstruction | null = null;
let activeAbort: AbortController | null = null;

let lifecycle: JobLifecycle = "idle";
let running = false;
let sfmRunning = false;
let sfmProgressPct = 0;
let lastStepMs: number | null = null;
let lastLossVal: number | null = null;
let lossHistory: LossPoint[] = [];

let previewMode: "compare" | "orbit" = "compare";
let compareLayout: "wipe" | "split" = "wipe";
let compareSplitPct = 50;
let orbitYaw = 0.45;
let orbitPitch = -0.25;
let orbitZoom = 1.0;
let orbitAutoRotate = false;
let orbitRafId: number | null = null;
let lastOrbitFrameTs = 0;

let previewInFlight = false;
let previewDirty = false;
let logCount = 0;
let logOpen = false;
let toastTimer: number | null = null;

// ---- Utilities -----------------------------------------------------------------------

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function log(msg: string): void {
  const ts = new Date().toLocaleTimeString();
  logCount += 1;
  logBox.textContent = `[${ts}] ${msg}\n${logBox.textContent ?? ""}`;
  railLogCount.textContent = String(logCount);
  logEntryCount.textContent = String(logCount);
}

function showToast(message: string): void {
  toastEl.textContent = message;
  toastEl.classList.remove("hidden");
  if (toastTimer !== null) {
    window.clearTimeout(toastTimer);
  }
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add("hidden");
    toastTimer = null;
  }, 4500);
}

function setLogOpen(open: boolean): void {
  logOpen = open;
  logDrawer.classList.toggle("hidden", !open);
  railLogBtn.classList.toggle("active", open);
  processLogBtn.classList.toggle("active", open);
}

// ---- Navigation & Rail ---------------------------------------------------------------

function navigate(page: PageId): void {
  currentPage = page;
  for (const [id, el] of Object.entries(pages) as Array<[PageId, HTMLElement]>) {
    el.classList.toggle("hidden", id !== page);
  }
  for (const btn of railItems) {
    btn.classList.toggle("active", btn.dataset.page === page);
  }

  // Mount the single shared live viewer stage into the active viewport page.
  if (page === "process") {
    processViewerSlot.appendChild(viewerStage);
    viewerStage.classList.remove("hidden");
    requestAnimationFrame(() => drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty")));
    if (trainer && !running) void requestPreview();
  } else if (page === "result") {
    resultViewerSlot.appendChild(viewerStage);
    viewerStage.classList.remove("hidden");
    syncResultPanel();
    if (trainer && !running) void requestPreview();
  } else {
    viewerStage.classList.add("hidden");
  }

  if (page === "history") {
    void refreshOpfsState();
  }

  updateRailStates();
}

function updateRailStates(): void {
  const doneMap: Record<PageId, boolean> = {
    import: stagedInput !== null || trainer !== null || sfmRunning,
    settings: trainer !== null || sfmRunning,
    process: lifecycle === "complete",
    result: false,
    history: false,
  };
  const stepNumbers: Partial<Record<PageId, string>> = {
    import: "1",
    settings: "2",
    process: "3",
    result: "4",
  };

  for (const btn of railItems) {
    const page = btn.dataset.page as PageId | undefined;
    if (!page) continue;
    const isActive = page === currentPage;
    const isDone = doneMap[page];
    const isBusy = page === "process" && (sfmRunning || running);

    btn.classList.toggle("active", isActive);
    btn.classList.toggle("done", isDone);
    btn.classList.toggle("busy", isBusy);

    const mark = btn.querySelector<HTMLElement>(".rail-mark");
    if (mark && page in stepNumbers) {
      mark.textContent = isDone && !isActive ? "✓" : stepNumbers[page]!;
    }
  }
}

// ---- Theme & Language ----------------------------------------------------------------

function updateThemeUI(): void {
  const choice = getThemeChoice();
  const key: I18nKey =
    choice === "light" ? "theme.light" : choice === "dark" ? "theme.dark" : "theme.system";
  themeToggleBtn.textContent = t(key);

  for (const btn of themeChoiceBtns) {
    btn.classList.toggle("active", btn.dataset.themeChoice === choice);
  }
  drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty"));
}

function updateLanguageUI(): void {
  const lang = getLang();
  applyDomTranslations();
  for (const btn of langChoiceBtns) {
    btn.classList.toggle("active", btn.dataset.langChoice === lang);
  }
  updateThemeUI();
  updateGpuDisplay();
  updateProfileCardsText();
  renderStagedCard();
  syncProcessHeader();
  syncResultPanel();
  renderOpfsViews();
  updateViewSliderLabel();
  drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty"));
}

function persistPrefs(): void {
  savePrefs({ lang: getLang(), theme: getThemeChoice() });
}

function setAppTheme(choice: ThemeChoice): void {
  applyTheme(choice);
  persistPrefs();
  updateThemeUI();
}

function setAppLang(lang: Lang): void {
  setLang(lang);
  persistPrefs();
  updateLanguageUI();
}

// ---- GPU & Profiles ------------------------------------------------------------------

function updateGpuDisplay(): void {
  if (gpuAdapter) {
    const maxMb = Math.round(gpuAdapter.max_buffer_size / (1024 * 1024));
    const rec = DEVICE_PROFILES[recommendedProfileId];
    gpuDot.className = "gpu-dot ok";
    gpuStatus.textContent = `${gpuAdapter.name || gpuAdapter.device_type} · ${rec.label}`;
    gpuChip.title = `WebGPU: ${gpuAdapter.name || gpuAdapter.device_type} (${gpuAdapter.backend}, max buf ${maxMb} MiB)`;
    diagAdapter.textContent = gpuAdapter.name || gpuAdapter.device_type;
    diagBackend.textContent = `${gpuAdapter.backend} (${gpuAdapter.device_type})`;
    diagBuffer.textContent = `${maxMb} MiB`;
    diagProfile.textContent = rec.label;
  } else if (gpuInitFailed) {
    gpuDot.className = "gpu-dot err";
    gpuStatus.textContent = t("gpu.unavailable");
    gpuChip.title = t("gpu.unavailable");
    diagAdapter.textContent = t("gpu.unavailable");
    diagBackend.textContent = "—";
    diagBuffer.textContent = "—";
    diagProfile.textContent = "—";
  } else {
    gpuDot.className = "gpu-dot warn";
    gpuStatus.textContent = t("gpu.initializing");
  }
}

function updateProfileCardsText(): void {
  for (const id of ["lite", "balanced", "high"] as DeviceProfileId[]) {
    const p = DEVICE_PROFILES[id];
    const stepsEl = document.querySelector<HTMLElement>(`[data-profile-steps="${id}"]`);
    const splatsEl = document.querySelector<HTMLElement>(`[data-profile-splats="${id}"]`);
    const dimEl = document.querySelector<HTMLElement>(`[data-profile-dim="${id}"]`);
    if (stepsEl) stepsEl.textContent = tf("quality.steps", [p.trainConfig.total_steps.toLocaleString()]);
    if (splatsEl) splatsEl.textContent = tf("quality.splats_cap", [p.trainConfig.max_splats.toLocaleString()]);
    if (dimEl) dimEl.textContent = tf("quality.dim_frames", [p.trainMaxDim, p.videoFrames]);
  }
  for (const badge of recBadges) {
    badge.classList.toggle("hidden", badge.dataset.recFor !== recommendedProfileId);
  }
}

function applyProfile(profile: DeviceProfile): void {
  activeProfile = profile;
  totalStepsInput.value = String(profile.trainConfig.total_steps);
  maxSplatsInput.value = String(profile.trainConfig.max_splats);
  maxDimInput.value = String(profile.trainMaxDim);
  videoFramesInput.value = String(profile.videoFrames);
  for (const card of profileCards) {
    card.classList.toggle("active", card.dataset.profile === profile.id);
  }
  syncProcessHeader();
}

function readTrainConfig() {
  return {
    total_steps: Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps,
    max_splats: Number(maxSplatsInput.value) || activeProfile.trainConfig.max_splats,
    sh_degree: activeProfile.trainConfig.sh_degree,
    refine_every: activeProfile.trainConfig.refine_every,
  };
}

// ---- Staged Input (Import Page) ------------------------------------------------------

function clearStagedInput(): void {
  if (stagedInput?.thumbUrl) {
    URL.revokeObjectURL(stagedInput.thumbUrl);
  }
  stagedInput = null;
  importErrorCard.classList.add("hidden");
  renderStagedCard();
  updateRailStates();
}

function showImportError(msg: string): void {
  importErrorText.textContent = msg;
  importErrorCard.classList.remove("hidden");
}

function stagePhotos(files: File[]): void {
  clearStagedInput();
  const imgExt = /\.(jpe?g|png|webp)$/i;
  const filtered = files.filter((f) => imgExt.test(f.name) || f.type.startsWith("image/"));
  if (filtered.length < 2) {
    showImportError(t("import.drop_error"));
    return;
  }
  const totalBytes = filtered.reduce((sum, f) => sum + f.size, 0);
  const thumbUrl = URL.createObjectURL(filtered[0]);
  stagedInput = {
    kind: "photos",
    files: filtered,
    label: `${filtered.length} photos`,
    totalBytes,
    thumbUrl,
  };
  renderStagedCard();
  updateRailStates();
}

function stageVideo(file: File): void {
  clearStagedInput();
  stagedInput = {
    kind: "video",
    file,
    label: file.name,
    totalBytes: file.size,
    thumbUrl: null,
  };
  renderStagedCard();
  updateRailStates();
}

function stageColmap(files: File[]): void {
  clearStagedInput();
  if (files.length === 0) return;
  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);
  const firstImg = files.find((f) => /\.(jpe?g|png|webp)$/i.test(f.name));
  const firstRel = (files[0] as File & { webkitRelativePath?: string }).webkitRelativePath;
  const folderName = firstRel ? firstRel.split("/")[0] : "COLMAP dataset";
  stagedInput = {
    kind: "colmap",
    files,
    label: folderName || "COLMAP dataset",
    totalBytes,
    thumbUrl: firstImg ? URL.createObjectURL(firstImg) : null,
  };
  renderStagedCard();
  updateRailStates();
}

function renderStagedCard(): void {
  const hasInput = stagedInput !== null;
  stagedCard.classList.toggle("hidden", !hasInput);
  dropZone.classList.toggle("compact", hasInput);
  settingsStartBtn.classList.toggle("hidden", !hasInput);
  settingsNoInputNote.classList.toggle("hidden", hasInput);

  if (!stagedInput) return;

  stagedTitle.textContent = stagedInput.label;
  if (stagedInput.thumbUrl) {
    stagedThumbImg.src = stagedInput.thumbUrl;
    stagedThumbWrap.classList.remove("hidden");
  } else {
    stagedThumbImg.removeAttribute("src");
    stagedThumbWrap.classList.add("hidden");
  }

  if (stagedInput.kind === "photos") {
    stagedKindPill.textContent = t("import.staged.photos");
    stagedFacts.textContent = tf("import.staged.count", [
      stagedInput.files.length,
      formatBytes(stagedInput.totalBytes),
    ]);
    stagedHint.textContent = t("import.staged.hint_photos");
  } else if (stagedInput.kind === "video") {
    stagedKindPill.textContent = t("import.staged.video");
    stagedFacts.textContent = tf("import.staged.video_meta", [formatBytes(stagedInput.totalBytes)]);
    stagedHint.textContent = t("import.staged.hint_video");
  } else {
    stagedKindPill.textContent = t("import.staged.colmap");
    stagedFacts.textContent = tf("import.staged.count", [
      stagedInput.files.length,
      formatBytes(stagedInput.totalBytes),
    ]);
    stagedHint.textContent = t("import.staged.hint_colmap");
  }
}

// ---- OPFS / History ------------------------------------------------------------------

async function refreshOpfsState(): Promise<void> {
  cachedOpfsMeta = await getOpfsSessionMeta();
  renderOpfsViews();
}

function renderOpfsViews(): void {
  const meta = cachedOpfsMeta;
  const hasCache = meta !== null;

  railOpfsDot.classList.toggle("hidden", !hasCache);
  importOpfsCard.classList.toggle("hidden", !hasCache);
  processIdleRestoreBtn.classList.toggle("hidden", !hasCache);
  historyEmptyCard.classList.toggle("hidden", hasCache);
  historySessionCard.classList.toggle("hidden", !hasCache);

  if (!meta) {
    histKpiSessions.textContent = "0";
    histKpiCams.textContent = "—";
    histKpiPoints.textContent = "—";
    histKpiRmse.textContent = "—";
    return;
  }

  importOpfsText.textContent = tf("import.opfs_ready", [
    meta.label,
    `${meta.stats.registered_images}/${meta.stats.total_images}`,
    meta.stats.num_points.toLocaleString(),
  ]);

  histKpiSessions.textContent = "1";
  histKpiCams.textContent = `${meta.stats.registered_images}/${meta.stats.total_images}`;
  histKpiPoints.textContent = meta.stats.num_points.toLocaleString();
  histKpiRmse.textContent = `${meta.stats.mean_reproj_error_px.toFixed(2)} px`;

  const savedAt = new Date(meta.savedAtIso).toLocaleString();
  historySessionTitle.textContent = meta.label;
  historySessionMeta.textContent = tf("history.meta_line", [
    savedAt,
    meta.stats.registered_images,
    meta.stats.total_images,
    meta.stats.num_points.toLocaleString(),
    meta.stats.verified_pairs,
    (meta.stats.elapsed_ms / 1000).toFixed(1),
  ]);
}

async function restoreOpfsSession(): Promise<void> {
  activeAbort?.abort();
  activeAbort = null;
  sfmRunning = false;
  restoreOpfsBtn.disabled = true;
  importRestoreOpfsBtn.disabled = true;
  processIdleRestoreBtn.disabled = true;
  try {
    log("Restoring cached SfM session from OPFS…");
    const restored = await loadSfmSessionFromOpfs();
    if (!restored) {
      log("No cached OPFS session found.");
      await refreshOpfsState();
      return;
    }
    showSfmSummary(restored.sfm);
    const next = await GaussianTrainer.createFromSfm(restored.sfm, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      config: readTrainConfig(),
    });
    await attachTrainer(next, `OPFS: ${restored.meta.label}`);
    showToast(tf("toast.opfs_restored", [restored.meta.label]));
    navigate("process");
  } catch (err) {
    log(`OPFS restore failed: ${String(err)}`);
    showToast(`OPFS restore failed: ${String(err)}`);
  } finally {
    restoreOpfsBtn.disabled = false;
    importRestoreOpfsBtn.disabled = false;
    processIdleRestoreBtn.disabled = false;
  }
}

// ---- Pipeline & Stage Status ---------------------------------------------------------

function setStageStatus(stage: "prepare" | "sfm" | "train", status: StageStatus): void {
  const item = document.querySelector<HTMLElement>(`.stage-item[data-stage="${stage}"]`);
  const mark = document.querySelector<HTMLElement>(`[data-stage-mark="${stage}"]`);
  if (item) {
    item.classList.toggle("active", status === "active");
    item.classList.toggle("done", status === "done");
  }
  if (mark) {
    mark.className = `status-mark ${status}`;
  }
}

function updateProcessStages(): void {
  if (lifecycle === "sfm") {
    setStageStatus("prepare", sfmProgressPct >= 20 ? "done" : "active");
    setStageStatus("sfm", sfmProgressPct >= 20 ? "active" : "pending");
    setStageStatus("train", "pending");
  } else if (lifecycle === "ready") {
    setStageStatus("prepare", "done");
    setStageStatus("sfm", "done");
    setStageStatus("train", "pending");
  } else if (lifecycle === "training" || lifecycle === "paused") {
    setStageStatus("prepare", "done");
    setStageStatus("sfm", "done");
    setStageStatus("train", "active");
  } else if (lifecycle === "complete") {
    setStageStatus("prepare", "done");
    setStageStatus("sfm", "done");
    setStageStatus("train", "done");
  } else if (lifecycle === "failed") {
    setStageStatus("prepare", "done");
    setStageStatus("sfm", trainer ? "done" : "failed");
    setStageStatus("train", trainer ? "failed" : "pending");
  } else {
    setStageStatus("prepare", "pending");
    setStageStatus("sfm", "pending");
    setStageStatus("train", "pending");
  }
}

function syncProcessHeader(): void {
  const hasWork = sfmRunning || trainer !== null || lifecycle === "failed" || lifecycle === "cancelled";
  processIdle.classList.toggle("hidden", hasWork);
  processActive.classList.toggle("hidden", !hasWork);

  if (!hasWork) {
    updateRailStates();
    return;
  }

  processJobName.textContent = currentSceneLabel || "—";
  const targetSteps = Math.max(1, Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps);

  let pillText = t("state.running");
  let pillClass = "chip chip-accent";
  let barPct = 0;
  let barClass = "progress-fill";

  if (lifecycle === "sfm") {
    pillText = `${t("state.sfm")} · ${sfmProgressPct}%`;
    pillClass = "chip chip-accent";
    barPct = sfmProgressPct;
  } else if (lifecycle === "ready") {
    pillText = t("state.ready");
    pillClass = "chip chip-teal";
    barPct = 0;
  } else if (lifecycle === "training") {
    const pct = trainer ? Math.min(100, Math.round((trainer.stepCount / targetSteps) * 100)) : 0;
    pillText = `${t("state.training")} · ${pct}%`;
    pillClass = "chip chip-accent";
    barPct = pct;
  } else if (lifecycle === "paused") {
    const pct = trainer ? Math.min(100, Math.round((trainer.stepCount / targetSteps) * 100)) : 0;
    pillText = `${t("state.paused")} · ${pct}%`;
    pillClass = "chip chip-teal";
    barPct = pct;
    barClass = "progress-fill paused";
  } else if (lifecycle === "complete") {
    pillText = t("state.complete");
    pillClass = "chip chip-ok";
    barPct = 100;
    barClass = "progress-fill complete";
  } else if (lifecycle === "cancelled") {
    pillText = t("state.cancelled");
    pillClass = "chip chip-muted";
    barPct = 0;
  } else if (lifecycle === "failed") {
    pillText = t("state.failed");
    pillClass = "chip chip-err";
    barPct = 100;
    barClass = "progress-fill failed";
  }

  processStatePill.textContent = pillText;
  processStatePill.className = pillClass;
  processProgressBar.style.width = `${barPct}%`;
  processProgressBar.className = barClass;

  cancelSfmBtn.classList.toggle("hidden", !sfmRunning);
  sfmProgressCard.classList.toggle("hidden", !sfmRunning);

  if (running) {
    startPauseBtn.textContent = t("process.pause");
  } else if (trainer && trainer.stepCount > 0 && trainer.stepCount < targetSteps) {
    startPauseBtn.textContent = t("process.resume");
  } else {
    startPauseBtn.textContent = t("process.start_train");
  }

  const canTrain = trainer !== null && !sfmRunning;
  startPauseBtn.disabled = !canTrain;
  stepOnceBtn.disabled = !canTrain || running;
  processOpenResultBtn.disabled = trainer === null;

  if (trainer) {
    mStep.textContent = `${trainer.stepCount.toLocaleString()} / ${targetSteps.toLocaleString()}`;
    mSplats.textContent = trainer.numSplats.toLocaleString();
    mLoss.textContent = lastLossVal !== null ? lastLossVal.toFixed(4) : "—";
    mSpeed.textContent = lastStepMs !== null ? `${lastStepMs.toFixed(1)} ms` : "—";
    processStageInline.textContent = `${trainer.numViews} ${t("result.views")}`;
  } else {
    processStageInline.textContent = "";
  }

  if (lastSfm) {
    sfmSummaryText.textContent = tf("process.sfm_summary", [
      lastSfm.stats.registered_images,
      lastSfm.stats.total_images,
      lastSfm.stats.num_points.toLocaleString(),
      lastSfm.stats.mean_reproj_error_px.toFixed(2),
      (lastSfm.stats.elapsed_ms / 1000).toFixed(1),
    ]);
    sfmSummaryInline.classList.remove("hidden");
  } else {
    sfmSummaryInline.classList.add("hidden");
  }

  if (lastLossVal !== null) {
    lossLatestBadge.textContent = `Loss ${lastLossVal.toFixed(4)}`;
    lossLatestBadge.classList.remove("hidden");
  } else {
    lossLatestBadge.classList.add("hidden");
  }

  updateProcessStages();
  updateRailStates();
}

function showSfmSummary(sfm: SfmReconstruction): void {
  lastSfm = sfm;
  const summary =
    `SfM OK: ${sfm.stats.registered_images}/${sfm.stats.total_images} cams · ` +
    `${sfm.stats.num_points.toLocaleString()} pts · ` +
    `RMSE ${sfm.stats.mean_reproj_error_px.toFixed(2)} px (${(sfm.stats.elapsed_ms / 1000).toFixed(1)}s)`;
  log(summary);
  syncProcessHeader();
  syncResultPanel();
}

function updateSfmProgress(stage: string, pct: number): void {
  const clamped = Math.round(Math.max(0, Math.min(1, pct)) * 100);
  sfmProgressPct = clamped;
  sfmStageText.textContent = stage;
  sfmPctText.textContent = `${clamped}%`;
  syncProcessHeader();
}

// ---- Result Page Sync ----------------------------------------------------------------

function stateLabelForLifecycle(state: JobLifecycle): string {
  switch (state) {
    case "complete":
      return t("state.complete");
    case "paused":
      return t("state.paused");
    case "training":
      return t("state.training");
    case "sfm":
      return t("state.sfm");
    case "failed":
      return t("state.failed");
    case "cancelled":
      return t("state.cancelled");
    case "ready":
      return t("state.ready");
    default:
      return "—";
  }
}

function syncResultPanel(): void {
  const hasModel = trainer !== null;
  resultNoModel.classList.toggle("hidden", hasModel);
  resultModelGrid.classList.toggle("hidden", !hasModel);
  exportPlyBtn.disabled = !hasModel;
  resultTopExportPlyBtn.disabled = !hasModel;
  resultContinueBtn.disabled = !hasModel;
  downloadColmapBtn.disabled = lastSfm === null;

  resultPageTitle.textContent = hasModel && currentSceneLabel ? currentSceneLabel : t("result.title");

  if (!trainer) {
    for (const el of resSfmRows) el.classList.add("hidden");
    return;
  }

  const targetSteps = Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps;
  resScene.textContent = currentSceneLabel || "—";
  resSplats.textContent = trainer.numSplats.toLocaleString();
  resViews.textContent = String(trainer.numViews);
  resSteps.textContent = `${trainer.stepCount.toLocaleString()} / ${targetSteps.toLocaleString()}`;
  resState.textContent = stateLabelForLifecycle(lifecycle);

  const hasSfm = lastSfm !== null;
  for (const el of resSfmRows) el.classList.toggle("hidden", !hasSfm);
  if (lastSfm) {
    resCams.textContent = `${lastSfm.stats.registered_images} / ${lastSfm.stats.total_images}`;
    resPoints.textContent = lastSfm.stats.num_points.toLocaleString();
    resRmse.textContent = `${lastSfm.stats.mean_reproj_error_px.toFixed(2)} px`;
  }
}

// ---- Viewer & Compare ----------------------------------------------------------------

function updateViewSliderLabel(): void {
  if (!trainer) {
    viewIdxLabel.textContent = "—";
    return;
  }
  const idx = Number(viewSlider.value) || 0;
  viewIdxLabel.textContent = tf("viewer.view_n", [idx + 1, trainer.numViews]);
}

function setCompareSplit(pct: number): void {
  compareSplitPct = Math.max(0, Math.min(100, pct));
  compareContainer.style.setProperty("--split", `${compareSplitPct.toFixed(1)}%`);
}

function setCompareLayout(layout: "wipe" | "split"): void {
  compareLayout = layout;
  compareContainer.classList.toggle("compare-wipe", layout === "wipe");
  compareContainer.classList.toggle("compare-split", layout === "split");
  layoutWipeBtn.classList.toggle("active", layout === "wipe");
  layoutSplitBtn.classList.toggle("active", layout === "split");
}

function setPreviewMode(mode: "compare" | "orbit"): void {
  previewMode = mode;
  modeCompareBtn.classList.toggle("active", mode === "compare");
  modeOrbitBtn.classList.toggle("active", mode === "orbit");
  ribbonCompareGroup.classList.toggle("hidden", mode !== "compare");
  ribbonOrbitGroup.classList.toggle("hidden", mode !== "orbit");

  syncViewerVisibility();
  if (mode !== "orbit") {
    stopAutoRotate();
  }
  if (!running) void requestPreview();
}

function syncViewerVisibility(): void {
  const hasModel = trainer !== null;
  viewerEmptyOverlay.classList.toggle("hidden", hasModel);
  compareContainer.classList.toggle("hidden", !hasModel || previewMode !== "compare");
  orbitWrap.classList.toggle("hidden", !hasModel || previewMode !== "orbit");
  viewSlider.disabled = !hasModel;
  prevViewBtn.disabled = !hasModel;
  nextViewBtn.disabled = !hasModel;
}

async function requestPreview(): Promise<void> {
  if (!trainer) return;
  if (previewInFlight) {
    previewDirty = true;
    return;
  }
  previewInFlight = true;
  try {
    do {
      previewDirty = false;
      if (!trainer) break;
      if (previewMode === "compare") {
        const idx = Math.max(0, Math.min(trainer.numViews - 1, Number(viewSlider.value) || 0));
        const { width, height } = trainer.viewSize(idx);
        compareContainer.style.aspectRatio = `${width} / ${height}`;
        const gt = trainer.viewGroundTruthRgba(idx);
        drawRgbaToCanvas(gtCanvas, gt, width, height);
        const rendered = await trainer.renderViewRgba(idx);
        drawRgbaToCanvas(renderCanvas, rendered, width, height);
      } else {
        const rendered = await trainer.renderOrbitRgba(orbitYaw, orbitPitch, orbitZoom, 400, 400);
        drawRgbaToCanvas(orbitCanvas, rendered, 400, 400);
      }
    } while (previewDirty);
  } finally {
    previewInFlight = false;
  }
}

function stepCameraView(delta: number): void {
  if (!trainer || trainer.numViews <= 0) return;
  const n = trainer.numViews;
  const cur = Number(viewSlider.value) || 0;
  const next = (cur + delta + n) % n;
  viewSlider.value = String(next);
  updateViewSliderLabel();
  if (!running) void requestPreview();
}

function stopAutoRotate(): void {
  orbitAutoRotate = false;
  orbitAutoRotateBtn.classList.remove("active");
  if (orbitRafId !== null) {
    cancelAnimationFrame(orbitRafId);
    orbitRafId = null;
  }
}

function tickAutoRotate(ts: number): void {
  if (!orbitAutoRotate || previewMode !== "orbit" || !trainer) {
    stopAutoRotate();
    return;
  }
  const dt = lastOrbitFrameTs ? Math.min(0.1, (ts - lastOrbitFrameTs) / 1000) : 0.016;
  lastOrbitFrameTs = ts;
  if (!running && !orbitDragging && !previewInFlight) {
    orbitYaw += dt * 0.45;
    void requestPreview();
  }
  orbitRafId = requestAnimationFrame(tickAutoRotate);
}

// ---- Trainer Lifecycle ---------------------------------------------------------------

async function attachTrainer(next: GaussianTrainer, label: string): Promise<void> {
  running = false;
  stopAutoRotate();
  if (trainer) {
    trainer.dispose();
  }
  trainer = next;
  currentSceneLabel = label;
  lifecycle = "ready";
  lossHistory = [];
  lastLossVal = null;
  lastStepMs = null;

  viewSlider.max = String(Math.max(0, trainer.numViews - 1));
  viewSlider.value = "0";
  updateViewSliderLabel();
  syncViewerVisibility();
  syncProcessHeader();
  syncResultPanel();
  drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty"));

  log(`Loaded ${label}: ${trainer.numViews} views, ${trainer.numSplats.toLocaleString()} initial splats.`);
  await requestPreview();
}

async function runOneStep(): Promise<void> {
  if (!trainer) return;
  const stats = await trainer.step();
  lastLossVal = stats.loss;
  lastStepMs = stats.step_ms;
  lossHistory.push({ step: stats.step, loss: stats.loss });
  if (lossHistory.length > 300) lossHistory.shift();

  syncProcessHeader();
  drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty"));
}

async function trainLoop(): Promise<void> {
  const targetSteps = Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps;
  lifecycle = "training";
  syncProcessHeader();

  while (running && trainer && trainer.stepCount < targetSteps) {
    try {
      await runOneStep();
      if (trainer.stepCount === 1 || trainer.stepCount % 10 === 0) {
        await requestPreview();
      }
      await new Promise((r) => requestAnimationFrame(r));
    } catch (err) {
      running = false;
      lifecycle = "failed";
      syncProcessHeader();
      syncResultPanel();
      log(`Training error: ${String(err)}`);
      showToast(`Training error: ${String(err)}`);
      break;
    }
  }

  if (trainer && trainer.stepCount >= targetSteps) {
    running = false;
    lifecycle = "complete";
    await requestPreview();
    syncProcessHeader();
    syncResultPanel();
    log(`Finished ${trainer.stepCount} steps (${trainer.numSplats.toLocaleString()} splats).`);
    showToast(tf("toast.train_done", [trainer.stepCount.toLocaleString(), trainer.numSplats.toLocaleString()]));
  }
}

// ---- Running Staged Pipelines --------------------------------------------------------

async function runPhotosPipeline(files: File[] | FileList): Promise<void> {
  const list = Array.from(files);
  if (list.length === 0) return;

  activeAbort?.abort();
  const controller = new AbortController();
  activeAbort = controller;

  running = false;
  sfmRunning = true;
  lastSfm = null;
  currentSceneLabel = `${list.length} photos`;
  lifecycle = "sfm";
  updateSfmProgress(t("process.sfm_running"), 0);
  navigate("process");

  try {
    log(`Starting SfM Web Worker on ${list.length} photos…`);
    const { trainer: next, sfm } = await GaussianTrainer.createFromPhotos(list, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      sfmConfig: activeProfile.sfmConfig,
      trainConfig: readTrainConfig(),
      useWorker: true,
      signal: controller.signal,
      onProgress: updateSfmProgress,
    });

    sfmRunning = false;
    showSfmSummary(sfm);
    const saved = await saveSfmSessionToOpfs(sfm, `${list.length} photos`);
    if (saved) {
      log("Saved SfM session to browser OPFS cache.");
      await refreshOpfsState();
    }
    await attachTrainer(next, "Reconstructed Photo Scene");
  } catch (err) {
    sfmRunning = false;
    if (err instanceof DOMException && err.name === "AbortError") {
      lifecycle = trainer ? "ready" : "cancelled";
      syncProcessHeader();
    } else {
      lifecycle = "failed";
      syncProcessHeader();
      log(`Photo SfM pipeline failed: ${String(err)}`);
      showToast(`SfM failed: ${String(err)}`);
    }
  } finally {
    activeAbort = null;
  }
}

async function runVideoPipeline(file: File): Promise<void> {
  activeAbort?.abort();
  const controller = new AbortController();
  activeAbort = controller;

  running = false;
  sfmRunning = true;
  lastSfm = null;
  currentSceneLabel = file.name;
  lifecycle = "sfm";
  updateSfmProgress(`Opening video ${file.name}…`, 0);
  navigate("process");

  try {
    const targetFrames = Number(videoFramesInput.value) || activeProfile.videoFrames;
    log(`Extracting ${targetFrames} sharp frames from ${file.name} and running SfM Worker…`);

    const { trainer: next, sfm } = await GaussianTrainer.createFromVideo(file, {
      video: {
        targetFrames,
        maxDim: Math.max(activeProfile.sfmConfig.max_image_dim, Number(maxDimInput.value) || 768),
        sharpnessCandidates: 3,
      },
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      sfmConfig: activeProfile.sfmConfig,
      trainConfig: readTrainConfig(),
      useWorker: true,
      signal: controller.signal,
      onProgress: updateSfmProgress,
    });

    sfmRunning = false;
    showSfmSummary(sfm);
    const saved = await saveSfmSessionToOpfs(sfm, file.name);
    if (saved) {
      log("Saved video SfM session to browser OPFS cache.");
      await refreshOpfsState();
    }
    await attachTrainer(next, `Video: ${file.name}`);
  } catch (err) {
    sfmRunning = false;
    if (err instanceof DOMException && err.name === "AbortError") {
      lifecycle = trainer ? "ready" : "cancelled";
      syncProcessHeader();
    } else {
      lifecycle = "failed";
      syncProcessHeader();
      log(`Video pipeline failed: ${String(err)}`);
      showToast(`Video failed: ${String(err)}`);
    }
  } finally {
    activeAbort = null;
  }
}

async function runColmapPipeline(files: File[] | FileList, label: string): Promise<void> {
  const list = Array.from(files);
  if (list.length === 0) return;

  activeAbort?.abort();
  activeAbort = null;
  running = false;
  sfmRunning = false;
  sfmProgressPct = 0;
  lastSfm = null;
  currentSceneLabel = label;
  lifecycle = "sfm";
  navigate("process");

  try {
    log(`Parsing COLMAP folder (${list.length} files)…`);
    const next = await GaussianTrainer.createFromColmapFiles(list, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      config: readTrainConfig(),
    });
    await attachTrainer(next, label || "COLMAP dataset");
  } catch (err) {
    lifecycle = "failed";
    syncProcessHeader();
    log(`COLMAP load failed: ${String(err)}`);
    showToast(`COLMAP load failed: ${String(err)}`);
  }
}

async function launchStagedInput(): Promise<void> {
  if (!stagedInput) return;
  if (stagedInput.kind === "photos") {
    await runPhotosPipeline(stagedInput.files);
  } else if (stagedInput.kind === "video") {
    await runVideoPipeline(stagedInput.file);
  } else {
    await runColmapPipeline(stagedInput.files, stagedInput.label);
  }
}

// ---- Export Helpers ------------------------------------------------------------------

async function exportPly(): Promise<void> {
  if (!trainer) return;
  exportPlyBtn.disabled = true;
  resultTopExportPlyBtn.disabled = true;
  try {
    log("Exporting binary .ply…");
    const bytes = await trainer.exportPly();
    const filename = `po3dgs-step-${trainer.stepCount}.ply`;
    downloadBytes(bytes, filename);
    const kib = (bytes.byteLength / 1024).toFixed(1);
    log(`Downloaded ${filename} (${kib} KiB).`);
    showToast(tf("toast.ply_exported", [filename, kib]));
  } catch (err) {
    log(`PLY export failed: ${String(err)}`);
    showToast(`PLY export failed: ${String(err)}`);
  } finally {
    syncResultPanel();
  }
}

function downloadColmapBins(sfm: SfmReconstruction): void {
  downloadBytes(sfm.camerasBin, "cameras.bin");
  downloadBytes(sfm.imagesBin, "images.bin");
  downloadBytes(sfm.points3dBin, "points3D.bin");
  log("Downloaded cameras.bin, images.bin, and points3D.bin.");
  showToast(t("toast.colmap_exported"));
}

// ---- Smoke Test ----------------------------------------------------------------------

async function handleSmokeTest(): Promise<void> {
  smokeBtn.disabled = true;
  settingsSmokeBtn.disabled = true;
  smokeBtn.textContent = t("gpu.smoke.running");
  try {
    const t0 = performance.now();
    await runSmokeTest();
    const ms = (performance.now() - t0).toFixed(0);
    log(`WebGPU forward + backward smoke test PASSED in ${ms} ms.`);
    showToast(tf("toast.smoke_ok", [ms]));
  } catch (err) {
    log(`Smoke test FAILED: ${String(err)}`);
    showToast(t("toast.smoke_fail"));
  } finally {
    smokeBtn.textContent = t("gpu.smoke");
    smokeBtn.disabled = false;
    settingsSmokeBtn.disabled = false;
  }
}

// ---- Event Wiring --------------------------------------------------------------------

// Navigation
for (const btn of railItems) {
  btn.addEventListener("click", () => {
    const page = btn.dataset.page as PageId | undefined;
    if (page) navigate(page);
  });
}

// Topbar & Appearance
themeToggleBtn.addEventListener("click", () => setAppTheme(cycleTheme()));
langToggleBtn.addEventListener("click", () => setAppLang(getLang() === "th" ? "en" : "th"));
smokeBtn.addEventListener("click", () => void handleSmokeTest());
settingsSmokeBtn.addEventListener("click", () => void handleSmokeTest());

for (const btn of themeChoiceBtns) {
  btn.addEventListener("click", () => {
    const choice = btn.dataset.themeChoice as ThemeChoice | undefined;
    if (choice) setAppTheme(choice);
  });
}
for (const btn of langChoiceBtns) {
  btn.addEventListener("click", () => {
    const lang = btn.dataset.langChoice as Lang | undefined;
    if (lang) setAppLang(lang);
  });
}

// Collapsible Log Drawer
railLogBtn.addEventListener("click", () => setLogOpen(!logOpen));
processLogBtn.addEventListener("click", () => setLogOpen(!logOpen));
closeLogBtn.addEventListener("click", () => setLogOpen(false));
clearLogBtn.addEventListener("click", () => {
  logBox.textContent = "";
  logCount = 0;
  railLogCount.textContent = "0";
  logEntryCount.textContent = "0";
});

// Import page controls
pickPhotosBtn.addEventListener("click", () => photosInput.click());
pickVideoBtn.addEventListener("click", () => videoInput.click());
pickColmapBtn.addEventListener("click", () => colmapInput.click());
importHistoryBtn.addEventListener("click", () => navigate("history"));
importManageOpfsBtn.addEventListener("click", () => navigate("history"));
importRestoreOpfsBtn.addEventListener("click", () => void restoreOpfsSession());
processIdleRestoreBtn.addEventListener("click", () => void restoreOpfsSession());

dropZone.addEventListener("click", () => photosInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    photosInput.click();
  }
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const dropped = Array.from(e.dataTransfer?.files ?? []);
  if (dropped.length === 0) return;

  const videoFile = dropped.find((f) => f.type.startsWith("video/") || /\.(mp4|mov|webm|m4v|mkv)$/i.test(f.name));
  if (videoFile) {
    stageVideo(videoFile);
    return;
  }
  const hasColmapBin = dropped.some((f) => /^(cameras|images|points3d)\.(bin|txt)$/i.test(f.name));
  if (hasColmapBin) {
    stageColmap(dropped);
    return;
  }
  stagePhotos(dropped);
});

photosInput.addEventListener("change", () => {
  const files = photosInput.files ? Array.from(photosInput.files) : [];
  photosInput.value = "";
  if (files.length > 0) stagePhotos(files);
});

videoInput.addEventListener("change", () => {
  const file = videoInput.files?.[0];
  videoInput.value = "";
  if (file) stageVideo(file);
});

colmapInput.addEventListener("change", () => {
  const files = colmapInput.files ? Array.from(colmapInput.files) : [];
  colmapInput.value = "";
  if (files.length > 0) stageColmap(files);
});

stagedClearBtn.addEventListener("click", () => clearStagedInput());
stagedConfigureBtn.addEventListener("click", () => navigate("settings"));
stagedBuildBtn.addEventListener("click", () => void launchStagedInput());

syntheticBtn.addEventListener("click", async () => {
  activeAbort?.abort();
  activeAbort = null;
  running = false;
  syntheticBtn.disabled = true;
  sfmRunning = false;
  lastSfm = null;
  try {
    log("Generating synthetic 3D scene on WebGPU…");
    const next = await GaussianTrainer.createSynthetic({
      numViews: 16,
      width: 256,
      height: 256,
      config: readTrainConfig(),
    });
    await attachTrainer(next, "Synthetic 3D Torus");
    navigate("process");
  } catch (err) {
    log(`Synthetic scene error: ${String(err)}`);
    showToast(`Synthetic scene error: ${String(err)}`);
  } finally {
    syntheticBtn.disabled = false;
  }
});

// Settings page controls
for (const card of profileCards) {
  card.addEventListener("click", () => {
    const id = card.dataset.profile as DeviceProfileId | undefined;
    if (id && id in DEVICE_PROFILES) {
      applyProfile(DEVICE_PROFILES[id]);
      log(`Switched profile to "${DEVICE_PROFILES[id].label}".`);
      showToast(tf("toast.profile_switched", [DEVICE_PROFILES[id].label]));
    }
  });
}

resetProfileBtn.addEventListener("click", () => applyProfile(activeProfile));
settingsBackBtn.addEventListener("click", () => navigate("import"));
settingsStartBtn.addEventListener("click", () => void launchStagedInput());
totalStepsInput.addEventListener("change", () => {
  syncProcessHeader();
  syncResultPanel();
});

// Process page controls
processToImportBtn.addEventListener("click", () => navigate("import"));
processOpenResultBtn.addEventListener("click", () => navigate("result"));

cancelSfmBtn.addEventListener("click", () => {
  if (activeAbort) {
    activeAbort.abort();
    activeAbort = null;
    log("Cancelled active SfM / video job.");
    showToast(t("toast.sfm_cancelled"));
  }
});

startPauseBtn.addEventListener("click", () => {
  if (!trainer) return;
  if (running) {
    running = false;
    lifecycle = "paused";
    syncProcessHeader();
    syncResultPanel();
    log(`Paused at step ${trainer.stepCount}.`);
  } else {
    running = true;
    stopAutoRotate();
    log(`Training started (target ${totalStepsInput.value} steps)…`);
    void trainLoop();
  }
});

stepOnceBtn.addEventListener("click", async () => {
  if (!trainer || running) return;
  stepOnceBtn.disabled = true;
  try {
    lifecycle = "paused";
    await runOneStep();
    await requestPreview();
    syncResultPanel();
  } catch (err) {
    log(`Step failed: ${String(err)}`);
  } finally {
    stepOnceBtn.disabled = false;
    syncProcessHeader();
  }
});

processExportColmapBtn.addEventListener("click", () => {
  if (lastSfm) downloadColmapBins(lastSfm);
});

// Result page controls
exportPlyBtn.addEventListener("click", () => void exportPly());
resultTopExportPlyBtn.addEventListener("click", () => void exportPly());
downloadColmapBtn.addEventListener("click", () => {
  if (lastSfm) downloadColmapBins(lastSfm);
});
resultContinueBtn.addEventListener("click", () => navigate("process"));
resultNewJobBtn.addEventListener("click", () => navigate("import"));

// History page controls
historyRefreshBtn.addEventListener("click", () => void refreshOpfsState());
historyToImportBtn.addEventListener("click", () => navigate("import"));
restoreOpfsBtn.addEventListener("click", () => void restoreOpfsSession());

historyExportColmapBtn.addEventListener("click", async () => {
  if (lastSfm) {
    downloadColmapBins(lastSfm);
    return;
  }
  const restored = await loadSfmSessionFromOpfs();
  if (restored) {
    downloadColmapBins(restored.sfm);
  }
});

clearOpfsBtn.addEventListener("click", async () => {
  await clearOpfsSession();
  await refreshOpfsState();
  log("Cleared OPFS session cache.");
  showToast(t("toast.opfs_cleared"));
});

// Viewer ribbon controls
modeCompareBtn.addEventListener("click", () => setPreviewMode("compare"));
modeOrbitBtn.addEventListener("click", () => setPreviewMode("orbit"));
layoutWipeBtn.addEventListener("click", () => setCompareLayout("wipe"));
layoutSplitBtn.addEventListener("click", () => setCompareLayout("split"));

prevViewBtn.addEventListener("click", () => stepCameraView(-1));
nextViewBtn.addEventListener("click", () => stepCameraView(1));
viewSlider.addEventListener("input", () => {
  updateViewSliderLabel();
  if (!running) void requestPreview();
});

// Interactive Compare Wipe Dragging (matches desktop draw_comparison)
let wipeDragging = false;
function updateWipeFromPointer(clientX: number): void {
  const rect = compareContainer.getBoundingClientRect();
  if (rect.width <= 0) return;
  const pct = ((clientX - rect.left) / rect.width) * 100;
  setCompareSplit(pct);
}

compareContainer.addEventListener("pointerdown", (e) => {
  if (compareLayout !== "wipe") return;
  wipeDragging = true;
  compareContainer.setPointerCapture(e.pointerId);
  updateWipeFromPointer(e.clientX);
});
compareContainer.addEventListener("pointermove", (e) => {
  if (!wipeDragging) return;
  updateWipeFromPointer(e.clientX);
});
compareContainer.addEventListener("pointerup", () => {
  wipeDragging = false;
});
compareContainer.addEventListener("pointercancel", () => {
  wipeDragging = false;
});

// Orbit Camera Presets & Auto-rotate
const ORBIT_PRESETS: Record<string, { yaw: number; pitch: number; zoom: number }> = {
  iso: { yaw: 0.45, pitch: -0.25, zoom: 1.0 },
  front: { yaw: 0.0, pitch: 0.0, zoom: 1.0 },
  top: { yaw: 0.0, pitch: -1.25, zoom: 1.0 },
  side: { yaw: Math.PI / 2, pitch: -0.1, zoom: 1.0 },
};

orbitResetBtn.addEventListener("click", () => {
  orbitYaw = 0.45;
  orbitPitch = -0.25;
  orbitZoom = 1.0;
  if (!running) void requestPreview();
});

for (const btn of orbitPresetBtns) {
  btn.addEventListener("click", () => {
    const preset = btn.dataset.orbitPreset ? ORBIT_PRESETS[btn.dataset.orbitPreset] : undefined;
    if (!preset) return;
    orbitYaw = preset.yaw;
    orbitPitch = preset.pitch;
    orbitZoom = preset.zoom;
    if (!running) void requestPreview();
  });
}

orbitAutoRotateBtn.addEventListener("click", () => {
  if (orbitAutoRotate) {
    stopAutoRotate();
  } else {
    orbitAutoRotate = true;
    orbitAutoRotateBtn.classList.add("active");
    lastOrbitFrameTs = 0;
    orbitRafId = requestAnimationFrame(tickAutoRotate);
  }
});

// Backdrop Switcher (Studio / Daylight / White)
for (const btn of backdropBtns) {
  btn.addEventListener("click", () => {
    const bg = btn.dataset.backdrop;
    if (!bg) return;
    viewportFrame.classList.remove("backdrop-studio", "backdrop-daylight", "backdrop-paper");
    viewportFrame.classList.add(`backdrop-${bg}`);
    for (const b of backdropBtns) {
      b.classList.toggle("active", b === btn);
    }
  });
}

// Orbit Pointer & Wheel Interaction
let orbitDragging = false;
let lastOrbitX = 0;
let lastOrbitY = 0;

orbitCanvas.addEventListener("pointerdown", (e) => {
  orbitDragging = true;
  lastOrbitX = e.clientX;
  lastOrbitY = e.clientY;
  orbitCanvas.setPointerCapture(e.pointerId);
});
orbitCanvas.addEventListener("pointermove", (e) => {
  if (!orbitDragging) return;
  orbitYaw -= (e.clientX - lastOrbitX) * 0.01;
  orbitPitch = Math.max(-1.35, Math.min(1.35, orbitPitch + (e.clientY - lastOrbitY) * 0.01));
  lastOrbitX = e.clientX;
  lastOrbitY = e.clientY;
  if (!running) void requestPreview();
});
orbitCanvas.addEventListener("pointerup", () => {
  orbitDragging = false;
});
orbitCanvas.addEventListener("pointercancel", () => {
  orbitDragging = false;
});
orbitCanvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    orbitZoom = Math.max(0.35, Math.min(3.0, orbitZoom * (1 + Math.sign(e.deltaY) * 0.08)));
    if (!running) void requestPreview();
  },
  { passive: false }
);

// Keyboard navigation for Compare views (← / →)
window.addEventListener("keydown", (e) => {
  if (currentPage !== "process" && currentPage !== "result") return;
  if (previewMode !== "compare" || !trainer) return;
  const tag = (e.target as HTMLElement | null)?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (e.key === "ArrowLeft") {
    e.preventDefault();
    stepCameraView(-1);
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    stepCameraView(1);
  }
});

window.addEventListener("resize", () => {
  if (currentPage === "process") {
    drawLossChart(lossChartCanvas, lossHistory, t("process.loss_empty"));
  }
});

// ---- Boot ----------------------------------------------------------------------------

async function boot(): Promise<void> {
  const prefs = loadPrefs();
  setLang(prefs.lang);
  applyTheme(prefs.theme);
  onSystemThemeChange(() => updateThemeUI());

  applyProfile(DEVICE_PROFILES.balanced);
  setCompareSplit(50);
  setCompareLayout("wipe");
  setPreviewMode("compare");
  updateLanguageUI();
  navigate("import");

  await refreshOpfsState();

  try {
    const adapter = await initWebGpu();
    gpuAdapter = adapter;
    gpuInitFailed = false;
    const rec = recommendDeviceProfile(adapter);
    recommendedProfileId = rec.id;
    applyProfile(rec);
    updateProfileCardsText();
    updateGpuDisplay();
    log(
      `Initialized WebGPU (${adapter.name}, ${adapter.backend}). Auto-selected "${rec.label}" profile.`
    );
  } catch (err) {
    gpuAdapter = null;
    gpuInitFailed = true;
    updateGpuDisplay();
    log(`WebGPU init failed: ${String(err)}`);
  }
}

void boot();

import {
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

const gpuStatus = document.getElementById("gpuStatus") as HTMLSpanElement;
const smokeBtn = document.getElementById("smokeBtn") as HTMLButtonElement;
const photosInput = document.getElementById("photosInput") as HTMLInputElement;
const videoInput = document.getElementById("videoInput") as HTMLInputElement;
const syntheticBtn = document.getElementById("syntheticBtn") as HTMLButtonElement;
const colmapInput = document.getElementById("colmapInput") as HTMLInputElement;

const totalStepsInput = document.getElementById("totalSteps") as HTMLInputElement;
const maxSplatsInput = document.getElementById("maxSplats") as HTMLInputElement;
const maxDimInput = document.getElementById("maxDim") as HTMLInputElement;
const videoFramesInput = document.getElementById("videoFrames") as HTMLInputElement;
const presetButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".preset-btn"));

const opfsBanner = document.getElementById("opfsBanner") as HTMLDivElement;
const opfsText = document.getElementById("opfsText") as HTMLSpanElement;
const restoreOpfsBtn = document.getElementById("restoreOpfsBtn") as HTMLButtonElement;
const clearOpfsBtn = document.getElementById("clearOpfsBtn") as HTMLButtonElement;

const startPauseBtn = document.getElementById("startPauseBtn") as HTMLButtonElement;
const stepOnceBtn = document.getElementById("stepOnceBtn") as HTMLButtonElement;
const exportPlyBtn = document.getElementById("exportPlyBtn") as HTMLButtonElement;

const sfmProgressWrap = document.getElementById("sfmProgressWrap") as HTMLDivElement;
const sfmStageText = document.getElementById("sfmStageText") as HTMLSpanElement;
const sfmPctText = document.getElementById("sfmPctText") as HTMLElement;
const sfmProgressBar = document.getElementById("sfmProgressBar") as HTMLDivElement;
const cancelSfmBtn = document.getElementById("cancelSfmBtn") as HTMLButtonElement;
const sfmSummary = document.getElementById("sfmSummary") as HTMLDivElement;
const sfmSummaryText = document.getElementById("sfmSummaryText") as HTMLSpanElement;
const downloadColmapBtn = document.getElementById("downloadColmapBtn") as HTMLButtonElement;

const mStep = document.getElementById("mStep") as HTMLElement;
const mLoss = document.getElementById("mLoss") as HTMLElement;
const mSplats = document.getElementById("mSplats") as HTMLElement;
const mSpeed = document.getElementById("mSpeed") as HTMLElement;
const lossChart = document.getElementById("lossChart") as unknown as SVGSVGElement;
const logBox = document.getElementById("logBox") as HTMLPreElement;

const modeCompareBtn = document.getElementById("modeCompareBtn") as HTMLButtonElement;
const modeOrbitBtn = document.getElementById("modeOrbitBtn") as HTMLButtonElement;
const viewSliderWrap = document.getElementById("viewSliderWrap") as HTMLLabelElement;
const viewSlider = document.getElementById("viewSlider") as HTMLInputElement;
const viewIdxLabel = document.getElementById("viewIdxLabel") as HTMLElement;
const compareGrid = document.getElementById("compareGrid") as HTMLDivElement;
const orbitWrap = document.getElementById("orbitWrap") as HTMLDivElement;

const gtCanvas = document.getElementById("gtCanvas") as HTMLCanvasElement;
const renderCanvas = document.getElementById("renderCanvas") as HTMLCanvasElement;
const orbitCanvas = document.getElementById("orbitCanvas") as HTMLCanvasElement;

let trainer: GaussianTrainer | null = null;
let lastSfm: SfmReconstruction | null = null;
let activeAbort: AbortController | null = null;
let activeProfile: DeviceProfile = DEVICE_PROFILES.balanced;
let running = false;
let lossHistory: number[] = [];
let previewMode: "compare" | "orbit" = "compare";
let orbitYaw = 0.45;
let orbitPitch = -0.25;
let orbitZoom = 1.0;

function log(msg: string): void {
  const ts = new Date().toLocaleTimeString();
  logBox.textContent = `[${ts}] ${msg}\n${logBox.textContent ?? ""}`;
}

function applyProfile(profile: DeviceProfile): void {
  activeProfile = profile;
  totalStepsInput.value = String(profile.trainConfig.total_steps);
  maxSplatsInput.value = String(profile.trainConfig.max_splats);
  maxDimInput.value = String(profile.trainMaxDim);
  videoFramesInput.value = String(profile.videoFrames);
  for (const btn of presetButtons) {
    btn.classList.toggle("active", btn.dataset.profile === profile.id);
  }
}

function readTrainConfig() {
  return {
    total_steps: Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps,
    max_splats: Number(maxSplatsInput.value) || activeProfile.trainConfig.max_splats,
    sh_degree: activeProfile.trainConfig.sh_degree,
    refine_every: activeProfile.trainConfig.refine_every,
  };
}

function renderSparkline(): void {
  if (lossHistory.length < 2) {
    lossChart.innerHTML = "";
    return;
  }
  const w = 280;
  const h = 72;
  const pad = 6;
  const maxL = Math.max(...lossHistory, 1e-4);
  const minL = Math.min(...lossHistory, 0);
  const span = Math.max(maxL - minL, 1e-4);
  const pts = lossHistory
    .map((val, i) => {
      const x = pad + (i / (lossHistory.length - 1)) * (w - pad * 2);
      const y = h - pad - ((val - minL) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  lossChart.innerHTML = `<polyline fill="none" stroke="#4f8cff" stroke-width="2" points="${pts}" />`;
}

function setControlsEnabled(enabled: boolean): void {
  startPauseBtn.disabled = !enabled;
  stepOnceBtn.disabled = !enabled;
  exportPlyBtn.disabled = !enabled;
  viewSlider.disabled = !enabled;
}

async function refreshOpfsBanner(): Promise<void> {
  const meta = await getOpfsSessionMeta();
  if (meta) {
    opfsText.textContent = `Cached: ${meta.label} (${meta.stats.registered_images} cams, ${meta.stats.num_points} pts)`;
    opfsBanner.classList.remove("hidden");
  } else {
    opfsBanner.classList.add("hidden");
  }
}

async function refreshPreview(): Promise<void> {
  if (!trainer) return;
  if (previewMode === "compare") {
    const idx = Number(viewSlider.value) || 0;
    const { width, height } = trainer.viewSize(idx);
    const gt = trainer.viewGroundTruthRgba(idx);
    drawRgbaToCanvas(gtCanvas, gt, width, height);
    const rendered = await trainer.renderViewRgba(idx);
    drawRgbaToCanvas(renderCanvas, rendered, width, height);
  } else {
    const rendered = await trainer.renderOrbitRgba(orbitYaw, orbitPitch, orbitZoom, 400, 400);
    drawRgbaToCanvas(orbitCanvas, rendered, 400, 400);
  }
}

async function attachTrainer(next: GaussianTrainer, label: string): Promise<void> {
  running = false;
  startPauseBtn.textContent = "Start Training";
  if (trainer) {
    trainer.dispose();
  }
  trainer = next;
  lossHistory = [];
  renderSparkline();

  viewSlider.max = String(Math.max(0, trainer.numViews - 1));
  viewSlider.value = "0";
  viewIdxLabel.textContent = "0";
  mStep.textContent = "0";
  mLoss.textContent = "—";
  mSplats.textContent = trainer.numSplats.toLocaleString();
  mSpeed.textContent = "—";
  setControlsEnabled(true);

  log(`Loaded ${label}: ${trainer.numViews} views, ${trainer.numSplats.toLocaleString()} initial splats.`);
  await refreshPreview();
}

function showSfmSummary(sfm: SfmReconstruction): void {
  lastSfm = sfm;
  sfmSummaryText.textContent =
    `SfM OK: ${sfm.stats.registered_images}/${sfm.stats.total_images} cams · ` +
    `${sfm.stats.num_points.toLocaleString()} pts · ` +
    `RMSE ${sfm.stats.mean_reproj_error_px.toFixed(2)} px (${(sfm.stats.elapsed_ms / 1000).toFixed(1)}s)`;
  sfmSummary.classList.remove("hidden");
  log(sfmSummaryText.textContent);
}

function updateProgress(stage: string, pct: number): void {
  const clamped = Math.round(Math.max(0, Math.min(1, pct)) * 100);
  sfmStageText.textContent = stage;
  sfmPctText.textContent = `${clamped}%`;
  sfmProgressBar.style.width = `${clamped}%`;
}

async function runOneStep(): Promise<void> {
  if (!trainer) return;
  const stats = await trainer.step();
  lossHistory.push(stats.loss);
  if (lossHistory.length > 250) lossHistory.shift();

  mStep.textContent = `${stats.step} / ${totalStepsInput.value}`;
  mLoss.textContent = stats.loss.toFixed(4);
  mSplats.textContent = stats.num_splats.toLocaleString();
  mSpeed.textContent = `${stats.step_ms.toFixed(1)} ms`;
  renderSparkline();
}

async function trainLoop(): Promise<void> {
  const targetSteps = Number(totalStepsInput.value) || activeProfile.trainConfig.total_steps;
  while (running && trainer && trainer.stepCount < targetSteps) {
    try {
      await runOneStep();
      if (trainer.stepCount === 1 || trainer.stepCount % 10 === 0) {
        await refreshPreview();
      }
      await new Promise((r) => requestAnimationFrame(r));
    } catch (err) {
      running = false;
      startPauseBtn.textContent = "Start Training";
      log(`Training error: ${String(err)}`);
      break;
    }
  }
  if (trainer && trainer.stepCount >= targetSteps) {
    running = false;
    startPauseBtn.textContent = "Start Training";
    await refreshPreview();
    log(`Finished ${trainer.stepCount} steps (${trainer.numSplats.toLocaleString()} splats).`);
  }
}

async function boot(): Promise<void> {
  await refreshOpfsBanner();
  try {
    const adapter = await initWebGpu();
    const maxMb = Math.round(adapter.max_buffer_size / (1024 * 1024));
    const rec = recommendDeviceProfile(adapter);
    applyProfile(rec);
    gpuStatus.textContent = `WebGPU: ${adapter.name || adapter.device_type} (${adapter.backend}, max buf ${maxMb} MiB · ${rec.label})`;
    gpuStatus.classList.add("ok");
    log(
      `Initialized WebGPU (${adapter.name}, ${adapter.backend}). Auto-selected "${rec.label}" profile.`
    );
  } catch (err) {
    gpuStatus.textContent = "WebGPU unavailable";
    gpuStatus.classList.add("err");
    log(`WebGPU init failed: ${String(err)}`);
  }
}

for (const btn of presetButtons) {
  btn.addEventListener("click", () => {
    const id = btn.dataset.profile as DeviceProfileId | undefined;
    if (id && id in DEVICE_PROFILES) {
      applyProfile(DEVICE_PROFILES[id]);
      log(`Switched profile to "${DEVICE_PROFILES[id].label}".`);
    }
  });
}

smokeBtn.addEventListener("click", async () => {
  smokeBtn.disabled = true;
  try {
    const t0 = performance.now();
    await runSmokeTest();
    log(`WebGPU forward + backward smoke test PASSED in ${(performance.now() - t0).toFixed(0)} ms.`);
  } catch (err) {
    log(`Smoke test FAILED: ${String(err)}`);
  } finally {
    smokeBtn.disabled = false;
  }
});

cancelSfmBtn.addEventListener("click", () => {
  if (activeAbort) {
    activeAbort.abort();
    activeAbort = null;
    log("Cancelled active SfM / video job.");
  }
});

photosInput.addEventListener("change", async () => {
  const files = photosInput.files;
  if (!files || files.length === 0) return;

  activeAbort?.abort();
  const controller = new AbortController();
  activeAbort = controller;

  sfmProgressWrap.classList.remove("hidden");
  sfmSummary.classList.add("hidden");
  updateProgress("Starting SfM Web Worker…", 0);

  try {
    log(`Starting SfM Web Worker on ${files.length} photos…`);
    const { trainer: next, sfm } = await GaussianTrainer.createFromPhotos(files, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      sfmConfig: activeProfile.sfmConfig,
      trainConfig: readTrainConfig(),
      useWorker: true,
      signal: controller.signal,
      onProgress: updateProgress,
    });

    showSfmSummary(sfm);
    const saved = await saveSfmSessionToOpfs(sfm, `${files.length} photos`);
    if (saved) {
      log("Saved SfM session to browser OPFS cache.");
      await refreshOpfsBanner();
    }
    await attachTrainer(next, "Reconstructed Photo Scene");
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      updateProgress("Cancelled", 0);
    } else {
      log(`Photo SfM pipeline failed: ${String(err)}`);
      sfmStageText.textContent = "SfM failed (see log)";
    }
  } finally {
    activeAbort = null;
    photosInput.value = "";
  }
});

videoInput.addEventListener("change", async () => {
  const file = videoInput.files?.[0];
  if (!file) return;

  activeAbort?.abort();
  const controller = new AbortController();
  activeAbort = controller;

  sfmProgressWrap.classList.remove("hidden");
  sfmSummary.classList.add("hidden");
  updateProgress(`Opening video ${file.name}…`, 0);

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
      onProgress: updateProgress,
    });

    showSfmSummary(sfm);
    const saved = await saveSfmSessionToOpfs(sfm, file.name);
    if (saved) {
      log("Saved video SfM session to browser OPFS cache.");
      await refreshOpfsBanner();
    }
    await attachTrainer(next, `Video: ${file.name}`);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      updateProgress("Cancelled", 0);
    } else {
      log(`Video pipeline failed: ${String(err)}`);
      sfmStageText.textContent = "Video pipeline failed (see log)";
    }
  } finally {
    activeAbort = null;
    videoInput.value = "";
  }
});

restoreOpfsBtn.addEventListener("click", async () => {
  restoreOpfsBtn.disabled = true;
  try {
    log("Restoring cached SfM session from OPFS…");
    const restored = await loadSfmSessionFromOpfs();
    if (!restored) {
      log("No cached OPFS session found.");
      await refreshOpfsBanner();
      return;
    }
    showSfmSummary(restored.sfm);
    const next = await GaussianTrainer.createFromSfm(restored.sfm, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      config: readTrainConfig(),
    });
    await attachTrainer(next, `OPFS: ${restored.meta.label}`);
  } catch (err) {
    log(`OPFS restore failed: ${String(err)}`);
  } finally {
    restoreOpfsBtn.disabled = false;
  }
});

clearOpfsBtn.addEventListener("click", async () => {
  await clearOpfsSession();
  await refreshOpfsBanner();
  log("Cleared OPFS session cache.");
});

downloadColmapBtn.addEventListener("click", () => {
  if (!lastSfm) return;
  downloadBytes(lastSfm.camerasBin, "cameras.bin");
  downloadBytes(lastSfm.imagesBin, "images.bin");
  downloadBytes(lastSfm.points3dBin, "points3D.bin");
  log("Downloaded cameras.bin, images.bin, and points3D.bin.");
});

syntheticBtn.addEventListener("click", async () => {
  syntheticBtn.disabled = true;
  sfmProgressWrap.classList.add("hidden");
  sfmSummary.classList.add("hidden");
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
  } catch (err) {
    log(`Synthetic scene error: ${String(err)}`);
  } finally {
    syntheticBtn.disabled = false;
  }
});

colmapInput.addEventListener("change", async () => {
  const files = colmapInput.files;
  if (!files || files.length === 0) return;
  sfmProgressWrap.classList.add("hidden");
  sfmSummary.classList.add("hidden");
  lastSfm = null;
  try {
    log(`Parsing COLMAP folder (${files.length} files)…`);
    const next = await GaussianTrainer.createFromColmapFiles(files, {
      maxDim: Number(maxDimInput.value) || activeProfile.trainMaxDim,
      config: readTrainConfig(),
    });
    await attachTrainer(next, "COLMAP dataset");
  } catch (err) {
    log(`COLMAP load failed: ${String(err)}`);
  } finally {
    colmapInput.value = "";
  }
});

startPauseBtn.addEventListener("click", () => {
  if (!trainer) return;
  if (running) {
    running = false;
    startPauseBtn.textContent = "Resume Training";
    log(`Paused at step ${trainer.stepCount}.`);
  } else {
    running = true;
    startPauseBtn.textContent = "Pause";
    log(`Training started (target ${totalStepsInput.value} steps)…`);
    void trainLoop();
  }
});

stepOnceBtn.addEventListener("click", async () => {
  if (!trainer || running) return;
  stepOnceBtn.disabled = true;
  try {
    await runOneStep();
    await refreshPreview();
  } catch (err) {
    log(`Step failed: ${String(err)}`);
  } finally {
    stepOnceBtn.disabled = false;
  }
});

exportPlyBtn.addEventListener("click", async () => {
  if (!trainer) return;
  exportPlyBtn.disabled = true;
  try {
    log("Exporting binary .ply…");
    const bytes = await trainer.exportPly();
    downloadBytes(bytes, `po3dgs-step-${trainer.stepCount}.ply`);
    log(`Downloaded po3dgs-step-${trainer.stepCount}.ply (${(bytes.byteLength / 1024).toFixed(1)} KiB).`);
  } catch (err) {
    log(`PLY export failed: ${String(err)}`);
  } finally {
    exportPlyBtn.disabled = false;
  }
});

viewSlider.addEventListener("input", () => {
  viewIdxLabel.textContent = viewSlider.value;
  if (!running) void refreshPreview();
});

modeCompareBtn.addEventListener("click", () => {
  previewMode = "compare";
  modeCompareBtn.classList.add("active");
  modeOrbitBtn.classList.remove("active");
  compareGrid.classList.remove("hidden");
  viewSliderWrap.classList.remove("hidden");
  orbitWrap.classList.add("hidden");
  if (!running) void refreshPreview();
});

modeOrbitBtn.addEventListener("click", () => {
  previewMode = "orbit";
  modeOrbitBtn.classList.add("active");
  modeCompareBtn.classList.remove("active");
  compareGrid.classList.add("hidden");
  viewSliderWrap.classList.add("hidden");
  orbitWrap.classList.remove("hidden");
  if (!running) void refreshPreview();
});

let dragging = false;
let lastX = 0;
let lastY = 0;
orbitCanvas.addEventListener("pointerdown", (e) => {
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  orbitCanvas.setPointerCapture(e.pointerId);
});
orbitCanvas.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  orbitYaw -= (e.clientX - lastX) * 0.01;
  orbitPitch = Math.max(-1.35, Math.min(1.35, orbitPitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX;
  lastY = e.clientY;
  if (!running) void refreshPreview();
});
orbitCanvas.addEventListener("pointerup", () => {
  dragging = false;
});
orbitCanvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    orbitZoom = Math.max(0.35, Math.min(3.0, orbitZoom * (1 + Math.sign(e.deltaY) * 0.08)));
    if (!running) void refreshPreview();
  },
  { passive: false }
);

void boot();

import { PIPELINE_STEPS, type PipelineStep } from "@po3dgs/web-sdk";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useJobLog, type StepTiming } from "../../lib/job-log";
import { studio, type JobLifecycle } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { SceneView } from "../viewer3d/scene-view";
import { fmtSplatsCompact, formatDuration } from "./format";
import { FramesView } from "./frames-view";
import { PairsView } from "./pairs-view";
import { QualityStrip, TrainingCharts } from "./training-panel";

/** Share of photos that need a place; the desktop app warns below it. */
const MIN_COVERAGE = 0.95;

type ProcessTab = "3d" | "frames" | "pairs";

const PILLS: Record<JobLifecycle, string> = {
  idle: "chip-accent",
  sfm: "chip-accent",
  ready: "chip-teal",
  training: "chip-accent",
  paused: "chip-teal",
  complete: "chip-ok",
  cancelled: "chip-muted",
  failed: "chip-err",
};

function stepLabelKey(step: PipelineStep) {
  return `proc.step.${step}` as const;
}

/** The steps of this job. Most jobs leave nothing out of their photos. */
function stepsOf(steps: readonly StepTiming[]): readonly PipelineStep[] {
  return steps.some((s) => s.step === "masks") ? PIPELINE_STEPS : PIPELINE_STEPS.filter((step) => step !== "masks");
}

/** Decide which view matches what the job is currently doing when Follow is on. */
function followTargetTab(
  lifecycle: JobLifecycle,
  steps: readonly StepTiming[],
  hasTraining: boolean,
  hasPairs: boolean,
  hasMap: boolean,
  hasPhotos: boolean
): ProcessTab {
  if (
    lifecycle === "training" ||
    lifecycle === "paused" ||
    lifecycle === "complete" ||
    lifecycle === "ready" ||
    hasTraining
  ) {
    return "3d";
  }

  // Look at the active (unfinished) step first, else the latest recorded step.
  let current: StepTiming | undefined;
  for (let i = steps.length - 1; i >= 0; i--) {
    if (steps[i].ended === null) {
      current = steps[i];
      break;
    }
  }
  current ??= steps[steps.length - 1];

  if (current) {
    if (current.step === "frames" || current.step === "masks" || current.step === "features") return "frames";
    if (current.step === "matching" || current.step === "radius" || current.step === "completion") {
      return hasPairs ? "pairs" : hasPhotos ? "frames" : "pairs";
    }
    if (current.step === "cameras" || current.step === "refine" || current.step === "export") {
      return "3d";
    }
  }

  if (hasMap) return "3d";
  if (hasPairs) return "pairs";
  if (hasPhotos) return "frames";
  return "3d";
}

export function ProcessPage() {
  const lifecycle = useStudio((s) => s.lifecycle);
  const log = useJobLog();

  const hasJobData =
    log.photos.length > 0 ||
    log.steps.length > 0 ||
    log.pairs.length > 0 ||
    log.map !== null ||
    log.splats !== null ||
    log.training.length > 0 ||
    log.refines.length > 0 ||
    log.cloud !== null;

  if (lifecycle === "idle" && !hasJobData) {
    return (
      <section className="page">
        <Idle />
      </section>
    );
  }

  return <ActiveProcess />;
}

function Idle() {
  const t = useT();
  const latest = useStudio((s) => s.latest);
  const busy = useStudio((s) => s.busy);
  return (
    <div className="process-idle">
      <div className="page-header">
        <div className="eyebrow">{t("process.eyebrow")}</div>
        <h1 className="page-title">{t("process.title")}</h1>
        <p className="page-subtitle">{t("process.idle")}</p>
      </div>
      <div className="card empty-card">
        <p className="muted">{t("process.idle.hint")}</p>
        <div className="empty-actions">
          <button className="btn-primary" type="button" onClick={() => studio.navigate("import")}>
            {t("process.to_import")}
          </button>
          {latest && (
            <button className="btn-subtle" type="button" disabled={busy !== null} onClick={() => studio.openProject(latest.id)}>
              {t("import.open_latest", latest.name)}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function ActiveProcess() {
  const t = useT();
  const log = useJobLog();
  const lifecycle = useStudio((s) => s.lifecycle);
  const sfm = useStudio((s) => s.sfm);
  const model = useStudio((s) => s.model);

  const [tab, setTab] = useState<ProcessTab>("3d");
  const [follow, setFollow] = useState(true);
  const [showCharts, setShowCharts] = useState(true);
  const [logPanelOpen, setLogPanelOpen] = useState(false);
  const [framePick, setFramePick] = useState<number | null>(null);
  const [pairPick, setPairPick] = useState<number | null>(null);
  const [pickedCamera, setPickedCamera] = useState<number | null>(null);

  const hasTraining =
    log.training.length > 0 ||
    log.refines.length > 0 ||
    log.cloud !== null ||
    log.splats !== null ||
    model !== null;

  const autoTab = followTargetTab(
    lifecycle,
    log.steps,
    hasTraining,
    log.pairs.length > 0 || log.samples.length > 0,
    log.map !== null,
    log.photos.length > 0
  );

  // Sync view when Follow is enabled.
  useEffect(() => {
    if (follow) {
      setTab(autoTab);
    }
  }, [follow, autoTab]);

  const activeTab = follow ? autoTab : tab;

  const handleSelectTab = useCallback((next: ProcessTab) => {
    setFollow(false);
    setTab(next);
  }, []);

  const handleToggleFollow = useCallback(() => {
    setFollow((prev) => {
      const next = !prev;
      if (next) {
        setFramePick(null);
        setPairPick(null);
      }
      return next;
    });
  }, []);

  const handlePickFrame = useCallback((index: number) => {
    setFollow(false);
    setTab("frames");
    setFramePick(index);
  }, []);

  const handlePickPair = useCallback((index: number) => {
    setFollow(false);
    setTab("pairs");
    setPairPick(index);
  }, []);

  const handleResumeFollow = useCallback(() => {
    setFramePick(null);
    setPairPick(null);
    setFollow(true);
  }, []);

  const showStepStrip =
    (lifecycle === "sfm" || log.steps.length > 0) && (!hasTraining || activeTab !== "3d");

  const lowCoverage =
    sfm !== null &&
    sfm.total_images > 0 &&
    sfm.registered_images < MIN_COVERAGE * sfm.total_images;

  return (
    <section id="page-process" className="page process-page">
      <div className="process-shell">
        <JobHeader
          hasTraining={hasTraining}
          logPanelOpen={logPanelOpen}
          onToggleLogPanel={() => setLogPanelOpen((v) => !v)}
        />

        <div className="process-ribbon" role="toolbar" aria-label={t("process.title")}>
          <div className="process-ribbon-group" role="tablist" aria-label={t("process.title")}>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "3d"}
              title={t("proc.tab.3d.hint")}
              className={`process-tab-btn${activeTab === "3d" ? " process-active" : ""}`}
              onClick={() => handleSelectTab("3d")}
            >
              {t("proc.tab.3d")}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "frames"}
              className={`process-tab-btn${activeTab === "frames" ? " process-active" : ""}`}
              onClick={() => handleSelectTab("frames")}
            >
              {t("proc.tab.frames")}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "pairs"}
              title={t("proc.tab.pairs.hint")}
              className={`process-tab-btn${activeTab === "pairs" ? " process-active" : ""}`}
              onClick={() => handleSelectTab("pairs")}
            >
              {t("proc.tab.pairs")}
            </button>

            {hasTraining && (
              <>
                <span className="process-ribbon-sep" aria-hidden="true" />
                <button
                  type="button"
                  aria-pressed={showCharts}
                  className={`process-tab-btn${showCharts ? " process-active" : ""}`}
                  onClick={() => setShowCharts((v) => !v)}
                >
                  {t("proc.tab.charts")}
                </button>
              </>
            )}

            <span className="process-ribbon-sep" aria-hidden="true" />
            <button
              type="button"
              aria-pressed={follow}
              title={t("proc.follow.hint")}
              className={`process-follow-btn${follow ? " process-active" : ""}`}
              onClick={handleToggleFollow}
            >
              {t("proc.follow")}
            </button>
          </div>

          {hasTraining && <QualityStrip />}
        </div>

        {showStepStrip && <StepStrip />}

        {lowCoverage && sfm && (
          <div className="card card-compact coverage-warning" role="alert">
            {t("process.low_coverage", sfm.total_images - sfm.registered_images, sfm.total_images)}
          </div>
        )}

        <div className="process-body">
          <div className="process-main">
            {activeTab === "3d" && (
              <Live3DStage
                pickedCamera={pickedCamera}
                onPickCamera={setPickedCamera}
                onOpenFrame={(camIdx) => {
                  setPickedCamera(null);
                  handlePickFrame(camIdx);
                }}
              />
            )}
            {activeTab === "frames" && (
              <FramesView
                follow={follow}
                framePick={framePick}
                onPickFrame={handlePickFrame}
                onResumeFollow={handleResumeFollow}
              />
            )}
            {activeTab === "pairs" && (
              <PairsView
                follow={follow}
                pairPick={pairPick}
                onPickPair={handlePickPair}
                onResumeFollow={handleResumeFollow}
              />
            )}
          </div>

          {logPanelOpen && <LogSidePanel onClose={() => setLogPanelOpen(false)} />}
        </div>

        {hasTraining && showCharts && <TrainingCharts />}
      </div>
    </section>
  );
}

function JobHeader({
  hasTraining,
  logPanelOpen,
  onToggleLogPanel,
}: {
  hasTraining: boolean;
  logPanelOpen: boolean;
  onToggleLogPanel: () => void;
}) {
  const t = useT();
  const log = useJobLog();
  const lifecycle = useStudio((s) => s.lifecycle);
  const scene = useStudio((s) => s.scene);
  const sfmPct = useStudio((s) => s.sfmPct);
  const sfm = useStudio((s) => s.sfm);
  const model = useStudio((s) => s.model);

  // Infer effective display state when fixture data is injected without studio.build().
  const effectiveState: JobLifecycle =
    lifecycle === "idle" ? (hasTraining ? "training" : "sfm") : lifecycle;

  // Compute honest progress percentage from available real data.
  let pct: number | null = null;
  if (effectiveState === "training" || effectiveState === "paused") {
    if (model && model.total > 0) {
      pct = Math.min(100, Math.round((model.step / model.total) * 100));
    }
  } else if (effectiveState === "sfm") {
    if (lifecycle === "sfm" && sfmPct > 0) {
      pct = sfmPct;
    } else if (log.steps.length > 0) {
      let progressSum = 0;
      for (const s of log.steps) {
        if (s.ended !== null) progressSum += 1;
        else if (s.total > 0) progressSum += Math.min(1, s.done / s.total);
      }
      pct = Math.min(99, Math.round((progressSum / stepsOf(log.steps).length) * 100));
    }
  }

  let stateText: string;
  if (effectiveState === "sfm") {
    stateText = pct !== null ? `${t("proc.stage.cameras")} · ${pct}%` : t("proc.stage.cameras");
  } else if (effectiveState === "training") {
    stateText = pct !== null ? `${t("proc.stage.training")} · ${pct}%` : t("proc.stage.training");
  } else if (effectiveState === "paused") {
    stateText = pct !== null ? `${t("state.paused")} · ${pct}%` : t("state.paused");
  } else {
    stateText = t(`state.${effectiveState}`);
  }

  const barWidth =
    effectiveState === "complete" || effectiveState === "failed" ? 100 : pct ?? 0;
  const barTone =
    effectiveState === "complete"
      ? " process-state-complete"
      : effectiveState === "paused"
        ? " process-state-paused"
        : effectiveState === "failed"
          ? " process-state-failed"
          : "";

  // Photos, cameras placed, 3D points
  const photosCount = log.photos.length || sfm?.total_images || 0;
  const camerasPlaced = log.map ? log.map.photos.length : (sfm?.registered_images ?? 0);
  const pointsCount = log.map ? Math.floor(log.map.points.length / 3) : (sfm?.num_points ?? 0);

  // Training telemetry
  const latestTrain = log.training.at(-1) ?? null;
  const latestPsnr = model?.psnr ?? log.psnr;
  const currentStep = model?.step ?? latestTrain?.step ?? null;
  const totalSteps = model?.total ?? null;
  const currentSplats = model?.splats ?? latestTrain?.splats ?? log.splats?.count ?? null;

  // Honest time left (ETA) — only shown when measured rate & remaining work exist.
  let etaSec: number | null = null;
  if (
    effectiveState === "training" &&
    model &&
    model.stepMs !== null &&
    model.stepMs > 0 &&
    model.total > model.step
  ) {
    const est = ((model.total - model.step) * model.stepMs) / 1000;
    if (est >= 1) etaSec = est;
  } else if (effectiveState === "sfm") {
    // Active step ETA only if >= 1s has actually elapsed on that step.
    for (let i = log.steps.length - 1; i >= 0; i--) {
      const st = log.steps[i];
      if (st.ended === null && st.done > 0 && st.total > st.done) {
        const elapsedMs = performance.now() - st.started;
        if (elapsedMs >= 1000) {
          const est = ((st.total - st.done) / st.done) * (elapsedMs / 1000);
          if (est >= 1) etaSec = est;
        }
        break;
      }
    }
  }

  const elapsedSec =
    etaSec === null && log.trainMs !== null && log.trainMs >= 1000 ? log.trainMs / 1000 : null;

  const finished = model !== null && model.step >= model.total;
  const canCancel = lifecycle === "sfm";

  // Build telemetry segments cleanly with middot separators.
  const segments: Array<{ key: string; node: React.ReactNode }> = [];

  if (hasTraining && (currentStep !== null || currentSplats !== null)) {
    if (currentStep !== null) {
      segments.push({
        key: "step",
        node: (
          <span className="process-telemetry-value">
            {totalSteps !== null
              ? `${currentStep.toLocaleString()}/${totalSteps.toLocaleString()}`
              : `${t("stat.step")} ${currentStep.toLocaleString()}`}
          </span>
        ),
      });
    }
    if (currentSplats !== null && currentSplats > 0) {
      segments.push({
        key: "splats",
        node: (
          <span>
            {fmtSplatsCompact(currentSplats)} {t("proc.stat.splats")}
          </span>
        ),
      });
    }
    if (latestPsnr !== null) {
      segments.push({
        key: "psnr",
        node: <span className="process-telemetry-psnr">{latestPsnr.toFixed(1)} dB</span>,
      });
    }
  } else {
    if (camerasPlaced > 0 || photosCount > 0) {
      segments.push({
        key: "cams",
        node: (
          <span>
            <span className="process-telemetry-label">{t("proc.stat.cameras")} </span>
            <span className="process-telemetry-value">
              {camerasPlaced > 0 && photosCount > 0
                ? `${camerasPlaced.toLocaleString()}/${photosCount.toLocaleString()}`
                : camerasPlaced > 0
                  ? camerasPlaced.toLocaleString()
                  : t("proc.stat.frames_n", photosCount.toLocaleString())}
            </span>
          </span>
        ),
      });
    }
    if (pointsCount > 0) {
      segments.push({
        key: "pts",
        node: (
          <span>
            <span className="process-telemetry-label">{t("proc.stat.points")} </span>
            <span className="process-telemetry-value">{pointsCount.toLocaleString()}</span>
          </span>
        ),
      });
    }
  }

  if (etaSec !== null) {
    segments.push({
      key: "eta",
      node: (
        <span className="process-telemetry-time">
          {t("proc.stat.eta_short")} {formatDuration(etaSec)}
        </span>
      ),
    });
  } else if (elapsedSec !== null) {
    segments.push({
      key: "elapsed",
      node: <span className="process-telemetry-time">{formatDuration(elapsedSec)}</span>,
    });
  }

  return (
    <header className="process-header">
      <div className="process-header-row">
        <div className="process-header-left">
          {scene && (
            <h1 className="process-name" title={scene}>
              {scene}
            </h1>
          )}
          <span className={`chip process-state-chip ${PILLS[effectiveState]}`}>{stateText}</span>
          {segments.length > 0 && (
            <div className="process-telemetry">
              {segments.map((seg, i) => (
                <span key={seg.key} style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                  {i > 0 && <span className="process-telemetry-sep" aria-hidden="true">·</span>}
                  {seg.node}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="process-header-actions">
          {model && !finished && (
            <button
              className={lifecycle === "training" ? "btn-subtle btn-sm" : "btn-primary btn-sm"}
              type="button"
              onClick={studio.toggleTraining}
            >
              {t(lifecycle === "training" ? "process.pause" : model.step ? "process.resume" : "process.start_train")}
            </button>
          )}
          {model && !finished && lifecycle !== "training" && (
            <button className="btn-subtle btn-sm" type="button" onClick={studio.stepOnce}>
              {t("process.step_once")}
            </button>
          )}
          {model && !finished && lifecycle !== "complete" && model.step > 0 && (
            <button className="btn-subtle btn-sm" type="button" title={t("process.finish_hint")} onClick={studio.finish}>
              {t("process.finish")}
            </button>
          )}
          {(canCancel || effectiveState === "sfm") && (
            <button
              className="btn-subtle btn-sm"
              type="button"
              disabled={!canCancel}
              onClick={studio.cancel}
            >
              {t("process.cancel")}
            </button>
          )}
          {model && (
            <button
              className={effectiveState === "complete" ? "btn-primary btn-sm" : "btn-subtle btn-sm"}
              type="button"
              onClick={() => studio.navigate("result")}
            >
              {t("process.open_result")}
            </button>
          )}
          <button
            className={`btn-subtle btn-sm${logPanelOpen ? " active" : ""}`}
            type="button"
            aria-expanded={logPanelOpen}
            title={t(logPanelOpen ? "proc.action.log_hide" : "proc.action.log_show")}
            onClick={onToggleLogPanel}
          >
            {t("process.details_short")}
          </button>
        </div>
      </div>

      <div
        className="process-progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={barWidth}
        aria-label={stateText}
      >
        <div className={`process-progress-fill${barTone}`} style={{ width: `${barWidth}%` }} />
      </div>
    </header>
  );
}

function StepStrip() {
  const t = useT();
  const log = useJobLog();
  const lifecycle = useStudio((s) => s.lifecycle);

  const byStep = useMemo(() => {
    const map = new Map<PipelineStep, StepTiming>();
    for (const s of log.steps) map.set(s.step, s);
    return map;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [log.version]);

  return (
    <div className="process-steps" role="list" aria-label={t("proc.log.steps")}>
      {stepsOf(log.steps).map((step, idx) => {
        const timing = byStep.get(step);
        let status: "waiting" | "running" | "done" | "failed" = "waiting";
        let detail = "";

        if (timing) {
          if (timing.ended !== null) {
            status = "done";
            const secs = Math.max(0, (timing.ended - timing.started) / 1000);
            detail = ` · ${formatDuration(secs)}`;
          } else if (lifecycle === "failed") {
            status = "failed";
            if (timing.total > 0) detail = ` ${timing.done}/${timing.total}`;
          } else {
            status = "running";
            if (timing.total > 0) detail = ` ${timing.done}/${timing.total}`;
          }
        }

        return (
          <span key={step} role="listitem" style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
            {idx > 0 && (
              <span className="process-step-sep" aria-hidden="true">
                ›
              </span>
            )}
            <span className={`process-step-pill process-step-${status}`}>
              {t(stepLabelKey(step))}
              {detail}
            </span>
          </span>
        );
      })}
    </div>
  );
}

function Live3DStage({
  pickedCamera,
  onPickCamera,
  onOpenFrame,
}: {
  pickedCamera: number | null;
  onPickCamera: (cam: number | null) => void;
  onOpenFrame: (cam: number) => void;
}) {
  const t = useT();
  const log = useJobLog();
  const model = useStudio((s) => s.model);

  const latestTrain = log.training.at(-1) ?? null;
  const splatCount = model?.splats ?? latestTrain?.splats ?? log.splats?.count ?? null;
  const stepNum = model?.step ?? latestTrain?.step ?? null;
  const camCount = log.map?.photos.length ?? 0;
  const ptCount = log.map ? Math.floor(log.map.points.length / 3) : 0;

  let badge: string | null = null;
  if (splatCount !== null && splatCount > 0) {
    badge =
      stepNum !== null
        ? t("proc.live.splats", stepNum.toLocaleString(), splatCount.toLocaleString())
        : t("proc.live.splats_only", splatCount.toLocaleString());
  } else if (camCount > 0 || ptCount > 0) {
    badge = t("proc.live.cameras", camCount.toLocaleString(), ptCount.toLocaleString());
  }

  const pickedPhotoIndex =
    pickedCamera !== null && log.map && pickedCamera < log.map.photos.length
      ? log.map.photos[pickedCamera]
      : pickedCamera;
  const pickedFile = pickedPhotoIndex !== null ? log.photos[pickedPhotoIndex] : undefined;

  return (
    <div className="process-stage-3d">
      <SceneView toolbar onPick={onPickCamera} />

      {badge && <div className="process-live-badge">{badge}</div>}

      {!badge && (
        <div className="process-stage-empty">
          <div className="process-stage-empty-box">{t("proc.live.waiting")}</div>
        </div>
      )}

      {pickedCamera !== null && (
        <div className="process-cam-card" role="region" aria-label={t("proc.camera.selected")}>
          <div className="process-cam-card-title">
            {pickedFile?.name ?? `#${(pickedPhotoIndex ?? pickedCamera) + 1}`}
          </div>
          <div className="process-cam-card-actions">
            {pickedPhotoIndex !== null && pickedPhotoIndex < log.photos.length && (
              <button
                type="button"
                className="btn-subtle btn-xs"
                onClick={() => onOpenFrame(pickedPhotoIndex)}
              >
                {t("proc.camera.open_frame")}
              </button>
            )}
            <button type="button" className="btn-subtle btn-xs" onClick={() => onPickCamera(null)}>
              {t("proc.camera.free_view")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function LogSidePanel({ onClose }: { onClose: () => void }) {
  const t = useT();
  const log = useJobLog();
  const lifecycle = useStudio((s) => s.lifecycle);
  const messages = useStudio((s) => s.log);

  const byStep = useMemo(() => {
    const map = new Map<PipelineStep, StepTiming>();
    for (const s of log.steps) map.set(s.step, s);
    return map;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [log.version]);

  return (
    <aside className="card process-log-panel" aria-label={t("proc.log.title")}>
      <div className="process-log-head">
        <h2 className="section-title">{t("proc.log.title")}</h2>
        <div className="process-log-actions">
          {messages.length > 0 && (
            <button type="button" className="btn-subtle btn-xs" onClick={studio.clearLog}>
              {t("common.clear")}
            </button>
          )}
          <button type="button" className="btn-subtle btn-xs" onClick={onClose}>
            {t("common.close")}
          </button>
        </div>
      </div>

      {log.steps.length > 0 && (
        <div className="process-log-steps">
          {stepsOf(log.steps).map((step) => {
            const timing = byStep.get(step);
            let mark: "pending" | "active" | "done" | "failed" = "pending";
            let meta = t("proc.log.waiting");
            if (timing) {
              if (timing.ended !== null) {
                mark = "done";
                meta = formatDuration(Math.max(0, (timing.ended - timing.started) / 1000));
              } else if (lifecycle === "failed") {
                mark = "failed";
                meta = timing.total > 0 ? `${timing.done}/${timing.total}` : t("state.failed");
              } else {
                mark = "active";
                meta = timing.total > 0 ? `${timing.done}/${timing.total}` : t("state.running");
              }
            }
            return (
              <div key={step} className="process-log-step-row">
                <span className="process-log-step-left">
                  <span className={`status-mark ${mark}`} aria-hidden="true" />
                  <span>{t(stepLabelKey(step))}</span>
                </span>
                <span className="process-log-step-meta">{meta}</span>
              </div>
            );
          })}
        </div>
      )}

      <pre className="process-log-messages">{messages.join("\n") || t("proc.log.empty")}</pre>
    </aside>
  );
}

/** Shared KPI tile used by other pages (e.g. `projects-page.tsx`). */
export function Kpi({ value, label, className = "" }: { value: string; label: string; className?: string }) {
  return (
    <div className="card kpi-tile">
      <div className={`kpi-value ${className}`}>{value}</div>
      <div className="kpi-label">{label}</div>
    </div>
  );
}

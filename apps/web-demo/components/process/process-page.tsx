import { useEffect, useRef } from "react";
import { drawLossChart } from "../../lib/chart";
import { studio, type JobLifecycle } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { Viewer } from "../viewer";

/** Share of photos that need a place; the desktop app stops below it. */
const MIN_COVERAGE = 0.95;

type StageStatus = "pending" | "active" | "done" | "failed";

/** Share of the reconstruction's progress that goes into reading photos and video frames. */
const PREPARE_PCT = 20;

/** Status of the three stages: preparing the photos, placing the cameras and training. */
function stageStatus(lifecycle: JobLifecycle, pct: number, hasModel: boolean): [StageStatus, StageStatus, StageStatus] {
  switch (lifecycle) {
    case "sfm":
      return pct >= PREPARE_PCT ? ["done", "active", "pending"] : ["active", "pending", "pending"];
    case "ready":
      return ["done", "done", "pending"];
    case "training":
    case "paused":
      return ["done", "done", "active"];
    case "complete":
      return ["done", "done", "done"];
    case "failed":
      return hasModel ? ["done", "done", "failed"] : ["done", "failed", "pending"];
    default:
      return ["pending", "pending", "pending"];
  }
}

const PILLS: Record<JobLifecycle, string> = {
  idle: "chip-muted",
  sfm: "chip-accent",
  ready: "chip-teal",
  training: "chip-accent",
  paused: "chip-teal",
  complete: "chip-ok",
  cancelled: "chip-muted",
  failed: "chip-err",
};

export function ProcessPage() {
  const lifecycle = useStudio((s) => s.lifecycle);
  return (
    <section className="page">
      {lifecycle === "idle" ? (
        <Idle />
      ) : (
        <div className="process-active">
          <Header />
          <Stages />
          <Numbers />
          <div className="viewer-slot">
            <Viewer />
          </div>
          <LossCard />
        </div>
      )}
    </section>
  );
}

function Idle() {
  const t = useT();
  const cached = useStudio((s) => s.cached !== null);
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
          {cached && (
            <button className="btn-subtle" type="button" disabled={busy !== null} onClick={studio.restore}>
              {t("import.opfs_restore")}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function Header() {
  const t = useT();
  const lifecycle = useStudio((s) => s.lifecycle);
  const scene = useStudio((s) => s.scene);
  const sfmPct = useStudio((s) => s.sfmPct);
  const model = useStudio((s) => s.model);
  const logOpen = useStudio((s) => s.logOpen);

  const trained = model ? Math.min(100, Math.floor((model.step / Math.max(1, model.total)) * 100)) : 0;
  const pct = lifecycle === "sfm" ? sfmPct : lifecycle === "training" || lifecycle === "paused" ? trained : null;
  const width = pct ?? (lifecycle === "complete" || lifecycle === "failed" ? 100 : 0);
  const bar = { paused: " paused", complete: " complete", failed: " failed" }[lifecycle as string] ?? "";
  const finished = model !== null && model.step >= model.total;

  return (
    <div className="process-head">
      <div className="process-head-row">
        <div className="process-head-left">
          <h1 className="process-job-name">{scene || "—"}</h1>
          <span className={`chip ${PILLS[lifecycle]}`}>
            {t(`state.${lifecycle === "idle" ? "running" : lifecycle}`)}
            {pct !== null && ` · ${pct}%`}
          </span>
          {model && (
            <span className="small muted">
              {model.views} {t("result.views")}
            </span>
          )}
        </div>
        <div className="process-head-actions">
          {lifecycle === "sfm" && (
            <button className="btn-danger btn-sm" type="button" onClick={studio.cancel}>
              {t("process.cancel")}
            </button>
          )}
          <button
            className="btn-primary btn-sm"
            type="button"
            disabled={!model || finished}
            onClick={studio.toggleTraining}
          >
            {t(lifecycle === "training" ? "process.pause" : model?.step ? "process.resume" : "process.start_train")}
          </button>
          <button
            className="btn-subtle btn-sm"
            type="button"
            disabled={!model || finished || lifecycle === "training"}
            onClick={studio.stepOnce}
          >
            {t("process.step_once")}
          </button>
          <button
            className="btn-subtle btn-sm"
            type="button"
            disabled={!model}
            onClick={() => studio.navigate("result")}
          >
            {t("process.open_result")}
          </button>
          <button className={`btn-subtle btn-sm${logOpen ? " active" : ""}`} type="button" onClick={studio.toggleLog}>
            {t("process.details_short")}
          </button>
        </div>
      </div>
      <div className="progress-track">
        <div className={`progress-fill${bar}`} style={{ width: `${width}%` }} />
      </div>
    </div>
  );
}

function Stages() {
  const t = useT();
  const lifecycle = useStudio((s) => s.lifecycle);
  const sfmPct = useStudio((s) => s.sfmPct);
  const sfmStage = useStudio((s) => s.sfmStage);
  const hasModel = useStudio((s) => s.model !== null);
  const sfm = useStudio((s) => s.sfm);
  const status = stageStatus(lifecycle, sfmPct, hasModel);

  return (
    <>
      <div className="stage-strip">
        {(["stage.prepare", "stage.cameras", "stage.training"] as const).map((key, i) => (
          <div key={key} style={{ display: "contents" }}>
            {i > 0 && <span className="stage-sep">›</span>}
            <div className={`stage-item ${status[i]}`}>
              <span className={`status-mark ${status[i]}`} />
              <span>{t(key)}</span>
            </div>
          </div>
        ))}
        {sfm && (
          <div className="sfm-summary-inline">
            <span className="small">
              {t(
                "process.sfm_summary",
                sfm.stats.registered_images,
                sfm.stats.total_images,
                sfm.stats.num_points.toLocaleString(),
                sfm.stats.mean_reproj_error_px.toFixed(2),
                (sfm.stats.elapsed_ms / 1000).toFixed(1)
              )}
            </span>
            <button className="link-btn" type="button" onClick={studio.exportColmap}>
              {t("process.export_colmap")}
            </button>
          </div>
        )}
      </div>
      {sfm && sfm.stats.registered_images < MIN_COVERAGE * sfm.stats.total_images && (
        <div className="card card-compact coverage-warning" role="alert">
          {t("process.low_coverage", sfm.stats.total_images - sfm.stats.registered_images, sfm.stats.total_images)}
        </div>
      )}
      {lifecycle === "sfm" && (
        <div className="card card-compact sfm-progress-card">
          <div className="sfm-progress-head">
            <div className="sfm-progress-left">
              <span className="spinner" aria-hidden="true" />
              <span className="semibold">{sfmStage}</span>
            </div>
            <strong className="accent-text">{sfmPct}%</strong>
          </div>
        </div>
      )}
    </>
  );
}

function Numbers() {
  const t = useT();
  const model = useStudio((s) => s.model);
  return (
    <div className="kpi-strip">
      <Kpi
        className="accent-text"
        value={model ? `${model.step.toLocaleString()} / ${model.total.toLocaleString()}` : "—"}
        label={t("stat.step")}
      />
      <Kpi className="teal-text" value={model?.loss?.toFixed(4) ?? "—"} label={t("stat.loss")} />
      <Kpi value={model?.splats.toLocaleString() ?? "—"} label={t("stat.splats")} />
      <Kpi value={model?.stepMs ? `${model.stepMs.toFixed(1)} ms` : "—"} label={t("stat.speed")} />
    </div>
  );
}

export function Kpi({ value, label, className = "" }: { value: string; label: string; className?: string }) {
  return (
    <div className="card kpi-tile">
      <div className={`kpi-value ${className}`}>{value}</div>
      <div className="kpi-label">{label}</div>
    </div>
  );
}

function LossCard() {
  const t = useT();
  const points = useStudio((s) => s.loss);
  const canvas = useRef<HTMLCanvasElement>(null);
  const last = points.at(-1);

  useEffect(() => {
    const draw = () => drawLossChart(canvas.current!, points, t("process.loss_empty"));
    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [points, t]);

  return (
    <div className="card chart-card">
      <div className="card-title-row">
        <h2 className="section-title">{t("process.loss_chart")}</h2>
        {last && <span className="chip chip-teal">Loss {last.loss.toFixed(4)}</span>}
      </div>
      <canvas ref={canvas} className="loss-canvas" aria-label={t("process.loss_chart")} />
    </div>
  );
}

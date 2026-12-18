import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import { useJobLog } from "../../lib/job-log";
import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { formatBytes, formatDuration } from "../report/format";
import { blobToDataUrl, isValidImageDataUrl, reportStore } from "../report/report-views";
import { SceneView } from "../viewer3d/scene-view";
import { useResultHandlers, type ResultHandlers } from "./result-handlers";

export interface ResultPageProps {
  /** Optional handler overrides; merges on top of `connectResultHandlers`. */
  handlers?: Partial<ResultHandlers>;
}

export function ResultPage({ handlers: propHandlers }: ResultPageProps = {}) {
  const t = useT();
  const model = useStudio((s) => s.model);
  const scene = useStudio((s) => s.scene);
  const sfm = useStudio((s) => s.sfm);
  const lifecycle = useStudio((s) => s.lifecycle);
  const studioBusy = useStudio((s) => s.busy);
  const log = useJobLog();
  const connected = useResultHandlers();

  const handlers: ResultHandlers = propHandlers ? { ...connected, ...propHandlers } : connected;

  const [pickedCamera, setPickedCamera] = useState<number | null>(null);
  const [actionBusy, setActionBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const noticeTimer = useRef<number>(0);

  const showNotice = useCallback((message: string) => {
    window.clearTimeout(noticeTimer.current);
    setNotice(message);
    noticeTimer.current = window.setTimeout(() => setNotice(null), 3600);
  }, []);

  useEffect(() => () => window.clearTimeout(noticeTimer.current), []);

  // Derive real model information; hide any value that does not exist yet.
  const latestTraining = log.training.at(-1) ?? null;
  const splatsCount = model?.splats ?? log.splats?.count ?? latestTraining?.splats ?? null;
  const has3dContent = model !== null || log.splats !== null || log.map !== null || Boolean(handlers.modelMeta?.fileName);
  const photoCount = sfm?.stats.total_images ?? (log.photos.length > 0 ? log.photos.length : null);
  const placedCameras = sfm?.stats.registered_images ?? (log.map ? log.map.photos.length : null);
  const latestPsnr =
    model?.psnr ??
    (() => {
      for (let i = log.training.length - 1; i >= 0; i--) {
        const p = log.training[i].psnr;
        if (p !== null && Number.isFinite(p)) return p;
      }
      return null;
    })();
  const trainMs = log.trainMs !== null && log.trainMs > 0 ? log.trainMs : null;
  const fileBytes = handlers.modelMeta?.bytes && handlers.modelMeta.bytes > 0 ? handlers.modelMeta.bytes : null;
  const fileName = handlers.modelMeta?.fileName || scene || null;
  const trainedSteps = model?.step ?? latestTraining?.step ?? null;
  const totalSteps = model?.total ?? null;
  const isBusy = studioBusy !== null || actionBusy !== null;

  const runAction = useCallback(async (id: string, fn: () => Promise<void> | void) => {
    setActionBusy(id);
    try {
      await fn();
    } finally {
      setActionBusy((prev) => (prev === id ? null : prev));
    }
  }, []);

  const handleOpenFileChange = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file || !handlers.openFile) return;
      void runAction("openFile", () => handlers.openFile!(file));
    },
    [handlers.openFile, runAction]
  );

  const handleCaptureView = useCallback(() => {
    if (!handlers.captureView) return;
    void runAction("captureView", async () => {
      const result = await handlers.captureView!();
      if (!result) return;
      const dataUrl = typeof result === "string" ? result : await blobToDataUrl(result);
      if (!isValidImageDataUrl(dataUrl)) return;
      const count = reportStore.getSnapshot().views.length + 1;
      reportStore.addView({ dataUrl, caption: t("report.view_caption", count) });
      showNotice(t("result.action_view_added", count));
    });
  }, [handlers.captureView, runAction, showNotice, t]);

  // Determine which actions are genuinely available (no dead buttons).
  const onExportPly = handlers.exportPly ?? (model !== null ? studio.exportPly : undefined);
  const onContinue =
    handlers.continueTraining ??
    (model !== null && model.step < model.total ? () => studio.navigate("process") : undefined);
  const onViewReport = handlers.viewReport ?? (() => studio.navigate("report"));

  const pickedPhotoName =
    pickedCamera !== null && log.map && pickedCamera >= 0 && pickedCamera < log.map.photos.length
      ? log.photos[log.map.photos[pickedCamera]]?.name ?? null
      : pickedCamera !== null
        ? log.photos[pickedCamera]?.name ?? null
        : null;

  const heading = scene || handlers.modelMeta?.fileName || t("result.title");

  return (
    <section className="page result-page" id="page-result">
      <header className="result-top-bar">
        <div className="result-title-group">
          <h1 className="page-title">{heading}</h1>
          {lifecycle !== "idle" && (
            <span
              className={`chip ${
                lifecycle === "complete"
                  ? "chip-ok"
                  : lifecycle === "failed"
                    ? "chip-err"
                    : lifecycle === "paused"
                      ? "chip-teal"
                      : "chip-accent"
              }`}
            >
              {t(`state.${lifecycle}`)}
            </span>
          )}
        </div>

        <div className="result-top-actions">
          {handlers.openFile && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept=".ply,.sog,.spz"
                className="hidden"
                aria-hidden="true"
                tabIndex={-1}
                onChange={handleOpenFileChange}
              />
              <button
                className="btn-subtle btn-sm"
                type="button"
                disabled={isBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                {t("result.action_open_file")}
              </button>
            </>
          )}
          {handlers.captureView && has3dContent && (
            <button className="btn-primary btn-sm" type="button" disabled={isBusy} onClick={handleCaptureView}>
              {t("result.action_add_view")}
            </button>
          )}
        </div>
      </header>

      <div className="result-split">
        <div className="result-viewer-wrap">
          <SceneView toolbar onPick={setPickedCamera} />

          {!has3dContent && (
            <div className="result-empty-overlay">
              <h2 className="section-title">{t("result.no_model")}</h2>
              <p className="muted small">{t("result.no_model_hint")}</p>
              <div className="result-empty-actions">
                <button className="btn-primary btn-sm" type="button" onClick={() => studio.navigate("import")}>
                  {t("result.go_import")}
                </button>
                {handlers.openFile && (
                  <button
                    className="btn-subtle btn-sm"
                    type="button"
                    disabled={isBusy}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    {t("result.action_open_file")}
                  </button>
                )}
              </div>
            </div>
          )}

          {pickedCamera !== null && has3dContent && (
            <div className="result-picked-card" role="status">
              <div className="result-picked-meta">
                <span className="semibold small">{t("result.picked_camera", pickedCamera + 1)}</span>
                {pickedPhotoName && (
                  <span className="muted small" title={pickedPhotoName}>
                    {t("result.picked_camera_name", pickedPhotoName)}
                  </span>
                )}
              </div>
              <button
                className="btn-subtle btn-xs"
                type="button"
                aria-label={t("common.close")}
                onClick={() => setPickedCamera(null)}
              >
                ×
              </button>
            </div>
          )}

          {notice && (
            <div className="result-notice-bar" role="status" aria-live="polite">
              {notice}
            </div>
          )}
        </div>

        <aside className="result-side" aria-label={t("result.model")}>
          <div className="card">
            <h2 className="section-title">{t("result.model")}</h2>
            {has3dContent ? (
              <dl className="result-kv">
                {fileName && (
                  <>
                    <dt>{t("result.info_file")}</dt>
                    <dd title={fileName}>{fileName}</dd>
                  </>
                )}
                {photoCount !== null && (
                  <>
                    <dt>{t("result.info_photos")}</dt>
                    <dd>{photoCount.toLocaleString()}</dd>
                  </>
                )}
                {placedCameras !== null && (
                  <>
                    <dt>{t("result.info_cameras")}</dt>
                    <dd>
                      {photoCount !== null && photoCount >= placedCameras
                        ? `${placedCameras.toLocaleString()} / ${photoCount.toLocaleString()}`
                        : placedCameras.toLocaleString()}
                    </dd>
                  </>
                )}
                {splatsCount !== null && splatsCount > 0 && (
                  <>
                    <dt>{t("result.info_splats")}</dt>
                    <dd>{splatsCount.toLocaleString()}</dd>
                  </>
                )}
                {fileBytes !== null && (
                  <>
                    <dt>{t("result.info_size")}</dt>
                    <dd>{formatBytes(fileBytes)}</dd>
                  </>
                )}
                {latestPsnr !== null && (
                  <>
                    <dt>{t("result.info_quality")}</dt>
                    <dd className="teal-text">{latestPsnr.toFixed(1)} dB</dd>
                  </>
                )}
                {trainedSteps !== null && trainedSteps > 0 && (
                  <>
                    <dt>{t("result.steps")}</dt>
                    <dd>
                      {totalSteps !== null && totalSteps > 0
                        ? `${trainedSteps.toLocaleString()} / ${totalSteps.toLocaleString()}`
                        : trainedSteps.toLocaleString()}
                    </dd>
                  </>
                )}
                {trainMs !== null && (
                  <>
                    <dt>{t("result.info_train_time")}</dt>
                    <dd>{formatDuration(trainMs)}</dd>
                  </>
                )}
                {log.cloud && (
                  <>
                    <dt>{t("result.info_solid")}</dt>
                    <dd>{log.cloud.solid_pct.toFixed(0)}%</dd>
                  </>
                )}
                {lifecycle !== "idle" && (
                  <>
                    <dt>{t("result.state")}</dt>
                    <dd>{t(`state.${lifecycle}`)}</dd>
                  </>
                )}
              </dl>
            ) : (
              <p className="muted small">{t("result.no_model")}</p>
            )}
          </div>

          <div className="card">
            <h2 className="section-title">{t("result.actions")}</h2>
            <div className="result-actions-list">
              {handlers.reduceDust && has3dContent && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  title={t("result.action_reduce_dust_hint")}
                  onClick={() => void runAction("reduceDust", handlers.reduceDust!)}
                >
                  {t("result.action_reduce_dust")}
                </button>
              )}

              {onExportPly && has3dContent && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  onClick={() => void runAction("exportPly", onExportPly)}
                >
                  {t("result.action_export_ply")}
                </button>
              )}

              {handlers.exportSog && has3dContent && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  onClick={() => void runAction("exportSog", handlers.exportSog!)}
                >
                  {t("result.action_export_sog")}
                </button>
              )}

              {handlers.exportSpz && has3dContent && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  onClick={() => void runAction("exportSpz", handlers.exportSpz!)}
                >
                  {t("result.action_export_spz")}
                </button>
              )}

              {sfm && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  onClick={() => void runAction("exportColmap", studio.exportColmap)}
                >
                  {t("result.export_colmap")}
                </button>
              )}

              {onContinue && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  title={t("result.action_continue_hint")}
                  onClick={() => void runAction("continueTraining", onContinue)}
                >
                  {t("result.continue")}
                </button>
              )}

              {handlers.retrain && (
                <button
                  className="btn-subtle btn-full result-action-btn"
                  type="button"
                  disabled={isBusy}
                  title={t("result.action_retrain_hint")}
                  onClick={() => void runAction("retrain", handlers.retrain!)}
                >
                  {t("result.action_retrain")}
                </button>
              )}

              {has3dContent && (
                <button className="btn-subtle btn-full result-action-btn" type="button" onClick={onViewReport}>
                  {t("result.action_to_report")}
                </button>
              )}

              <button
                className="btn-subtle btn-full result-action-btn"
                type="button"
                onClick={() => studio.navigate("import")}
              >
                {t("result.new_job")}
              </button>
            </div>

            {isBusy && (
              <div className="result-busy-row" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>{t("result.busy_working")}</span>
              </div>
            )}
          </div>

          <div className="card">
            <h2 className="section-title">{t("result.controls")}</h2>
            <ul className="result-help-list">
              <li>{t("result.help_orbit")}</li>
              <li>{t("result.help_pan")}</li>
              <li>{t("result.help_zoom")}</li>
              <li>{t("result.help_fly")}</li>
              <li>{t("result.help_frame")}</li>
              <li>{t("result.help_camera")}</li>
            </ul>
          </div>
        </aside>
      </div>
    </section>
  );
}

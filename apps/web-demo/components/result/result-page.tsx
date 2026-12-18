import { useCallback, useEffect, useRef, useState, type ChangeEvent, type ReactNode } from "react";
import { useJobLog } from "../../lib/job-log";
import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { formatBytes, formatDuration } from "../report/format";
import { blobToDataUrl, reportStore } from "../report/report-views";
import { SceneView } from "../viewer3d/scene-view";
import { useResultActions } from "./result-actions";

export function ResultPage() {
  const t = useT();
  const model = useStudio((s) => s.model);
  const scene = useStudio((s) => s.scene);
  const sfm = useStudio((s) => s.sfm);
  const lifecycle = useStudio((s) => s.lifecycle);
  const studioBusy = useStudio((s) => s.busy);
  const log = useJobLog();
  const actions = useResultActions();
  const opened = useStudio((s) => s.opened);
  const dustFree = useStudio((s) => s.dustFree);
  const busyPct = useStudio((s) => s.busyPct);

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
  const splatsCount = (dustFree ? null : model?.splats) ?? log.splats?.count ?? latestTraining?.splats ?? null;
  const has3dContent = model !== null || log.splats !== null || log.map !== null;
  const photoCount = sfm?.total_images ?? (log.photos.length > 0 ? log.photos.length : null);
  const placedCameras = sfm?.registered_images ?? (log.map ? log.map.photos.length : null);
  const latestPsnr = model?.psnr ?? log.psnr;
  const trainMs = log.trainMs !== null && log.trainMs > 0 ? log.trainMs : null;
  const fileBytes = opened?.bytes ?? null;
  const fileName = opened?.name || scene || null;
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
      if (file) void studio.openFile(file);
    },
    []
  );

  const handleCaptureView = useCallback(() => {
    const { captureView } = actions;
    if (!captureView) return;
    void runAction("captureView", async () => {
      const dataUrl = await blobToDataUrl(await captureView());
      const count = reportStore.getSnapshot().views.length + 1;
      reportStore.addView({ dataUrl, caption: t("report.view_caption", count) });
      showNotice(t("result.action_view_added", count));
    });
  }, [actions, runAction, showNotice, t]);

  const pickedPhotoName =
    pickedCamera !== null && log.map && pickedCamera >= 0 && pickedCamera < log.map.photos.length
      ? log.photos[log.map.photos[pickedCamera]]?.name ?? null
      : pickedCamera !== null
        ? log.photos[pickedCamera]?.name ?? null
        : null;

  const heading = scene || t("result.title");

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
          <input ref={fileInputRef} type="file" accept=".ply,.sog,.spz" hidden onChange={handleOpenFileChange} />
          <button
            className="btn-subtle btn-sm"
            type="button"
            disabled={isBusy}
            onClick={() => fileInputRef.current?.click()}
          >
            {t("result.action_open_file")}
          </button>
          {actions.captureView && (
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
                <button
                  className="btn-subtle btn-sm"
                  type="button"
                  disabled={isBusy}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {t("result.action_open_file")}
                </button>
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
              {actions.reduceDust && (
                <ActionButton disabled={isBusy} hint={t("result.action_reduce_dust_hint")} onClick={actions.reduceDust}>
                  {t("result.action_reduce_dust")}
                </ActionButton>
              )}
              {actions.exportModel &&
                (["ply", "sog", "spz"] as const).map((format) => (
                  <ActionButton key={format} disabled={isBusy} onClick={() => actions.exportModel!(format)}>
                    {t(`result.action_export_${format}`)}
                  </ActionButton>
                ))}
              {actions.exportColmap && (
                <ActionButton disabled={isBusy} onClick={actions.exportColmap}>
                  {t("result.export_colmap")}
                </ActionButton>
              )}
              {actions.continueTraining && (
                <ActionButton disabled={isBusy} hint={t("result.action_continue_hint")} onClick={actions.continueTraining}>
                  {t("result.continue")}
                </ActionButton>
              )}
              {actions.retrain && (
                <ActionButton
                  disabled={isBusy}
                  hint={t(splatsCount ? "result.action_retrain_hint" : "projects.action_train_hint")}
                  onClick={actions.retrain}
                >
                  {t(splatsCount ? "result.action_retrain" : "projects.action_train")}
                </ActionButton>
              )}
              {has3dContent && (
                <button className="btn-subtle btn-full result-action-btn" type="button" onClick={() => studio.navigate("report")}>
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
                <span>
                  {t("result.busy_working")}
                  {busyPct !== null && ` ${busyPct}%`}
                </span>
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

function ActionButton(props: { disabled: boolean; hint?: string; onClick: () => void; children: ReactNode }) {
  return (
    <button
      className="btn-subtle btn-full result-action-btn"
      type="button"
      disabled={props.disabled}
      title={props.hint}
      onClick={props.onClick}
    >
      {props.children}
    </button>
  );
}

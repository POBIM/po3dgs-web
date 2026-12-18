import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useJobLog } from "../../lib/job-log";
import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { buildSelfContainedReportHtml, downloadSelfContainedHtml } from "./export-html";
import { formatDuration, formatSplatsCompact } from "./format";
import { drawCameraMap, drawQualityChart, drawTimingChart } from "./report-charts";
import { prepareReport } from "./report-data";
import { reportStore, useReportStore } from "./report-views";

const INITIAL_PHOTO_ROWS = 20;

export function ReportPage() {
  const t = useT();
  const lang = useStudio((s) => s.lang);
  const theme = useStudio((s) => s.theme);
  const studioState = useStudio((s) => s);
  const log = useJobLog(1000);
  const store = useReportStore();

  const [renderingViews, setRenderingViews] = useState(false);
  const [showAllPhotos, setShowAllPhotos] = useState(false);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const noticeTimer = useRef<number>(0);

  const timingCanvasRef = useRef<HTMLCanvasElement>(null);
  const mapCanvasRef = useRef<HTMLCanvasElement>(null);
  const qualityCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => () => window.clearTimeout(noticeTimer.current), []);

  const report = useMemo(
    () => prepareReport(studioState, log, store, t, lang),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [studioState, log.version, store, t, lang]
  );

  // Redraw timing bar chart on data/theme/language/resize change (no polling).
  useEffect(() => {
    const canvas = timingCanvasRef.current;
    if (!canvas || report.timingBars.length === 0) return;
    const draw = () => drawTimingChart(canvas, report.timingBars, t("report.unit_minutes"), t("report.unit_seconds"));
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [report.timingBars, theme, lang, t]);

  // Redraw top-down camera map on data/theme/resize change.
  useEffect(() => {
    const canvas = mapCanvasRef.current;
    if (!canvas || !report.cameraMap) return;
    const draw = () => drawCameraMap(canvas, report.cameraMap, t("report.coverage_empty"));
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [report.cameraMap, theme, lang, t]);

  // Redraw quality chart on data/theme/language/resize change. The curve grows in place, so its
  // identity says nothing; the report is a new object whenever something was added.
  useEffect(() => {
    const canvas = qualityCanvasRef.current;
    if (!canvas || report.training.length < 2) return;
    const draw = () =>
      drawQualityChart(canvas, report.training, report.refines, {
        stepAxis: t("report.chart_step"),
        psnrLegend: t("report.chart_psnr"),
        lossLegend: t("report.chart_loss"),
        splatsLegend: (peak) => t("report.chart_splats", peak),
      });
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [report, theme, lang, t]);

  const handleSaveReport = useCallback(() => {
    const html = buildSelfContainedReportHtml(report, store.views, t, lang);
    const filename = downloadSelfContainedHtml(html, report.title);
    window.clearTimeout(noticeTimer.current);
    setSaveNotice(t("report.saved_toast", filename));
    noticeTimer.current = window.setTimeout(() => setSaveNotice(null), 4000);
  }, [report, store.views, t, lang]);

  const handleRenderStandardViews = useCallback(async () => {
    const fn = store.handlers.renderStandardViews;
    if (!fn || renderingViews) return;
    setRenderingViews(true);
    try {
      const rendered = await fn();
      if (rendered.length > 0) {
        for (const v of rendered) {
          reportStore.addView({ dataUrl: v.dataUrl, caption: v.caption, preset: v.preset });
        }
      }
    } finally {
      setRenderingViews(false);
    }
  }, [store.handlers.renderStandardViews, renderingViews]);

  if (!report.hasData) {
    return (
      <section className="page report-page" id="page-report">
        <div className="page-header">
          <div className="eyebrow">{t("report.eyebrow")}</div>
          <h1 className="page-title">{t("report.title")}</h1>
          <p className="page-subtitle">{t("report.empty")}</p>
        </div>
        <div className="card empty-card">
          <p className="muted">{t("report.empty")}</p>
          <div className="empty-actions">
            <button className="btn-primary" type="button" onClick={() => studio.navigate("projects")}>
              {t("report.pick_job")}
            </button>
            <button className="btn-subtle" type="button" onClick={() => studio.navigate("import")}>
              {t("report.go_import")}
            </button>
          </div>
        </div>
      </section>
    );
  }

  const kpis: Array<{ id: string; value: string; label: string; className?: string }> = [];
  if (report.registeredCameras !== null) {
    const value =
      report.totalPhotos !== null
        ? `${report.registeredCameras.toLocaleString()}/${report.totalPhotos.toLocaleString()}`
        : report.registeredCameras.toLocaleString();
    kpis.push({ id: "cameras", value, label: t("report.kpi_cameras"), className: "accent-text" });
  }
  if (report.registrationPct !== null) {
    kpis.push({
      id: "registration",
      value: `${report.registrationPct.toFixed(1)}%`,
      label: t("report.kpi_registration"),
      className: report.registrationPct >= 95 ? "ok-text" : "report-kpi-warn",
    });
  }
  if (report.pointsCount !== null) {
    kpis.push({ id: "points", value: report.pointsCount.toLocaleString(), label: t("report.kpi_points") });
  }
  if (report.splatsCount !== null) {
    kpis.push({ id: "splats", value: formatSplatsCompact(report.splatsCount), label: t("report.kpi_splats") });
  }
  if (report.latestPsnr !== null) {
    kpis.push({
      id: "psnr",
      value: `${report.latestPsnr.toFixed(1)} dB`,
      label: t("report.kpi_psnr"),
      className: "teal-text",
    });
  }
  if (report.totalTimeMs !== null) {
    kpis.push({ id: "time", value: formatDuration(report.totalTimeMs), label: t("report.kpi_total_time") });
  }

  const hasTiming = report.timingBars.length > 0;
  const hasMap = report.cameraMap !== null;
  const visiblePhotos = showAllPhotos ? report.photoRows : report.photoRows.slice(0, INITIAL_PHOTO_ROWS);
  const lastLoss = (() => {
    for (let i = report.training.length - 1; i >= 0; i--) {
      const l = report.training[i].loss;
      if (l !== null && Number.isFinite(l)) return l;
    }
    return null;
  })();

  return (
    <section className="page report-page" id="page-report">
      <header className="report-header">
        <div className="report-header-text">
          <div className="eyebrow">{t("report.eyebrow")}</div>
          <h1 className="page-title">{report.title}</h1>
          {report.subtitle && <p className="page-subtitle">{report.subtitle}</p>}
        </div>

        <div className="report-header-actions report-no-print">
          {store.handlers.renderStandardViews && (
            <button
              className="btn-subtle btn-sm"
              type="button"
              disabled={renderingViews}
              onClick={() => void handleRenderStandardViews()}
            >
              {t(renderingViews ? "report.rendering_views" : "report.render_views")}
            </button>
          )}
          <button className="btn-subtle btn-sm" type="button" onClick={() => window.print()}>
            {t("report.print")}
          </button>
          <button
            className="btn-primary btn-sm"
            type="button"
            title={t("report.save_html_hint")}
            onClick={handleSaveReport}
          >
            {t("report.save_html")}
          </button>
        </div>
      </header>

      {saveNotice && (
        <div className="card card-compact report-no-print" role="status" aria-live="polite">
          <span className="small semibold ok-text">{saveNotice}</span>
        </div>
      )}

      {kpis.length > 0 && (
        <div className="report-kpi-grid" aria-label={t("report.title")}>
          {kpis.map((tile) => (
            <div key={tile.id} className="card report-kpi-tile">
              <div className={`report-kpi-value ${tile.className ?? ""}`}>{tile.value}</div>
              <div className="report-kpi-label">{tile.label}</div>
            </div>
          ))}
        </div>
      )}

      {(hasTiming || hasMap) && (
        <div className={`report-two-col${hasTiming && hasMap ? "" : " report-single-col"}`}>
          {hasTiming && (
            <article className="card report-card">
              <h2 className="section-title">{t("report.timing")}</h2>
              <canvas
                ref={timingCanvasRef}
                className="report-timing-canvas"
                aria-label={t("report.timing")}
              />
              <ul className="report-timing-list">
                {report.timingBars.map((bar) => (
                  <li key={bar.id} className="report-timing-item">
                    <span className="report-timing-item-left">
                      <span className={`report-swatch report-swatch-${bar.tone}`} aria-hidden="true" />
                      <span>{bar.label}</span>
                    </span>
                    <span>{formatDuration(bar.ms)}</span>
                  </li>
                ))}
              </ul>
            </article>
          )}

          {hasMap && report.cameraMap && (
            <article className="card report-card">
              <h2 className="section-title">{t("report.coverage")}</h2>
              <canvas
                ref={mapCanvasRef}
                className="report-map-canvas"
                aria-label={t("report.coverage")}
              />
              <div className="report-map-footer">
                <span>
                  {report.cameraMap.totalPointCount > 0
                    ? t(
                        "report.coverage_points",
                        report.cameraMap.cameras.length.toLocaleString(),
                        report.cameraMap.totalPointCount.toLocaleString()
                      )
                    : t("report.coverage_positions", report.cameraMap.cameras.length.toLocaleString())}
                </span>
                <span className="report-legend-inline">
                  <span className="report-legend-item">
                    <span className="report-dot report-dot-accent" aria-hidden="true" />
                    {t("report.coverage_camera_legend")}
                  </span>
                  {report.cameraMap.totalPointCount > 0 && (
                    <span className="report-legend-item">
                      <span className="report-dot report-dot-points" aria-hidden="true" />
                      {t("report.coverage_points_legend")}
                    </span>
                  )}
                </span>
              </div>
            </article>
          )}
        </div>
      )}

      {report.training.length >= 2 && (
        <article className="card report-card">
          <div className="report-card-head">
            <h2 className="section-title">{t("report.quality")}</h2>
            <div className="report-card-chips">
              {report.latestPsnr !== null ? (
                <span className="chip chip-teal">{t("report.chart_final_psnr", report.latestPsnr.toFixed(1))}</span>
              ) : lastLoss !== null ? (
                <span className="chip chip-teal">{t("report.chart_final_loss", lastLoss.toFixed(4))}</span>
              ) : null}
              {report.refines.length > 0 && (
                <span className="chip chip-muted">{t("report.chart_refines", report.refines.length)}</span>
              )}
            </div>
          </div>
          <canvas
            ref={qualityCanvasRef}
            className="report-quality-canvas"
            aria-label={t("report.quality")}
          />
        </article>
      )}

      <article className="card report-card">
        <div className="report-card-head">
          <h2 className="section-title">{t("report.views")}</h2>
          {store.views.length > 0 && (
            <button
              className="btn-subtle btn-xs report-no-print"
              type="button"
              onClick={() => reportStore.clearViews()}
            >
              {t("common.clear")}
            </button>
          )}
        </div>

        {store.views.length === 0 ? (
          <div className="report-views-empty">
            <p className="muted small">
              {t(store.handlers.renderStandardViews ? "report.no_views_with_render" : "report.no_views")}
            </p>
            <div className="report-views-footer report-no-print">
              {store.handlers.renderStandardViews && (
                <button
                  className="btn-primary btn-sm"
                  type="button"
                  disabled={renderingViews}
                  onClick={() => void handleRenderStandardViews()}
                >
                  {t(renderingViews ? "report.rendering_views" : "report.render_views")}
                </button>
              )}
              <button className="btn-subtle btn-sm" type="button" onClick={() => studio.navigate("result")}>
                {t("report.to_viewer")}
              </button>
            </div>
          </div>
        ) : (
          <div className="report-views-grid">
            {store.views.map((view) => (
              <figure key={view.id} className="report-view-figure">
                <div className="report-view-img-wrap">
                  <img className="report-view-img" src={view.dataUrl} alt={view.caption} />
                </div>
                <figcaption className="report-view-caption-row">
                  <span className="report-view-caption">{view.caption}</span>
                  <button
                    className="btn-subtle btn-xs report-no-print"
                    type="button"
                    aria-label={t("report.remove_view")}
                    onClick={() => reportStore.removeView(view.id)}
                  >
                    ×
                  </button>
                </figcaption>
              </figure>
            ))}
          </div>
        )}
      </article>

      {report.photoRows.length > 0 && (
        <article className="card report-card">
          <div>
            <h2 className="section-title">{t("report.photos_title")}</h2>
            <p className="muted small" style={{ margin: "3px 0 0" }}>
              {t("report.photos_subtitle")}
            </p>
          </div>

          <div className="report-table-wrap">
            <table className="report-table">
              <thead>
                <tr>
                  <th scope="col">{t("report.photos_col_name")}</th>
                  <th scope="col">{t("report.photos_col_status")}</th>
                  {report.hasFeatures && (
                    <th scope="col" className="report-num">
                      {t("report.photos_col_features")}
                    </th>
                  )}
                  {report.hasPairs && (
                    <th scope="col" className="report-num">
                      {t("report.photos_col_pairs")}
                    </th>
                  )}
                  {report.hasPairs && (
                    <th scope="col" className="report-num">
                      {t("report.photos_col_inliers")}
                    </th>
                  )}
                  <th scope="col">{t("report.photos_col_share")}</th>
                </tr>
              </thead>
              <tbody>
                {visiblePhotos.map((row) => {
                  const pct = Math.round(row.share * 100);
                  return (
                    <tr key={row.index}>
                      <td className="report-photo-name" title={row.name}>
                        {row.name}
                      </td>
                      <td>
                        {row.placed === true ? (
                          <span className="chip chip-ok">{t("report.photos_placed")}</span>
                        ) : row.placed === false ? (
                          <span className="chip chip-err">{t("report.photos_unplaced")}</span>
                        ) : (
                          "—"
                        )}
                      </td>
                      {report.hasFeatures && (
                        <td className="report-num">
                          {row.featuresKept !== null && row.featuresTotal !== null
                            ? `${row.featuresKept.toLocaleString()} / ${row.featuresTotal.toLocaleString()}`
                            : "—"}
                        </td>
                      )}
                      {report.hasPairs && <td className="report-num">{row.validPairs.toLocaleString()}</td>}
                      {report.hasPairs && <td className="report-num">{row.inliers.toLocaleString()}</td>}
                      <td className="report-share-cell">
                        <div className="report-share-bar">
                          <div className="report-share-track" aria-hidden="true">
                            <div
                              className={`report-share-fill${pct < 20 ? " report-share-low" : ""}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="report-share-pct">{pct}%</span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {report.photoRows.length > INITIAL_PHOTO_ROWS && (
            <div className="report-no-print">
              <button
                className="btn-subtle btn-sm"
                type="button"
                onClick={() => setShowAllPhotos((prev) => !prev)}
              >
                {showAllPhotos
                  ? t("report.photos_show_less")
                  : t("report.photos_show_all", report.photoRows.length.toLocaleString())}
              </button>
            </div>
          )}
        </article>
      )}

      {(report.missingPhotos.length > 0 || report.warnings.length > 0) && (
        <article className="card report-card report-notes-card">
          <h2 className="section-title">{t("report.notes_title")}</h2>
          <ul className="report-notes-list">
            {report.missingPhotos.length > 0 && (
              <li>
                {t(
                  "report.missing_photos",
                  report.missingPhotos.length.toLocaleString(),
                  report.missingPhotos.join(", ")
                )}
              </li>
            )}
            {report.warnings.map((warning, i) => (
              <li key={i}>{warning}</li>
            ))}
          </ul>
        </article>
      )}
    </section>
  );
}

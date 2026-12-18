import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { Kpi } from "../process/process-page";

export function ProjectsPage() {
  const t = useT();
  const cached = useStudio((s) => s.cached);
  const busy = useStudio((s) => s.busy);
  const stats = cached?.stats;

  return (
    <section className="page">
      <div className="history-head">
        <div className="page-header compact-header">
          <div className="eyebrow">{t("history.eyebrow")}</div>
          <h1 className="page-title">{t("history.title")}</h1>
          <p className="page-subtitle">{t("history.subtitle")}</p>
        </div>
        <button className="btn-subtle" type="button" onClick={studio.refreshCache}>
          {t("common.refresh")}
        </button>
      </div>

      <div className="kpi-strip">
        <Kpi value={cached ? "1" : "0"} label={t("history.kpi.sessions")} />
        <Kpi
          className="ok-text"
          value={stats ? `${stats.registered_images}/${stats.total_images}` : "—"}
          label={t("history.kpi.cameras")}
        />
        <Kpi className="teal-text" value={stats?.num_points.toLocaleString() ?? "—"} label={t("history.kpi.points")} />
        <Kpi
          className="accent-text"
          value={stats ? `${stats.mean_reproj_error_px.toFixed(2)} px` : "—"}
          label={t("history.kpi.rmse")}
        />
      </div>

      {cached && stats ? (
        <div className="card session-card">
          <div className="session-thumb" aria-hidden="true">
            <span className="session-thumb-label">SfM · OPFS</span>
          </div>
          <div className="session-body">
            <div className="session-title-row">
              <h2 className="section-title">{cached.label}</h2>
              <span className="pill pill-ok">{t("history.badge.ready")}</span>
              <span className="chip chip-muted">OPFS</span>
            </div>
            <div className="muted small">
              {t(
                "history.meta_line",
                new Date(cached.savedAtIso).toLocaleString(),
                stats.registered_images,
                stats.total_images,
                stats.num_points.toLocaleString(),
                stats.verified_pairs,
                (stats.elapsed_ms / 1000).toFixed(1)
              )}
            </div>
            <div className="session-actions">
              <button className="btn-primary btn-sm" type="button" disabled={busy !== null} onClick={studio.restore}>
                {t(busy === "restore" ? "history.restoring" : "history.restore")}
              </button>
              <button className="btn-subtle btn-sm" type="button" onClick={studio.exportColmap}>
                {t("history.export_colmap")}
              </button>
              <span className="v-sep" aria-hidden="true" />
              <button className="btn-danger-outline btn-sm" type="button" onClick={studio.clearCache}>
                {t("history.clear")}
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="card empty-card">
          <h2 className="section-title">{t("history.empty")}</h2>
          <p className="muted">{t("history.empty.hint")}</p>
          <div className="empty-actions">
            <button className="btn-primary" type="button" onClick={() => studio.navigate("import")}>
              {t("settings.go_import")}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}

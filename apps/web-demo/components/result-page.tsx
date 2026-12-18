import { studio } from "../lib/session";
import { useStudio, useT } from "../lib/use-studio";
import { Viewer } from "./viewer";

export function ResultPage() {
  const t = useT();
  const model = useStudio((s) => s.model);
  const scene = useStudio((s) => s.scene);
  const sfm = useStudio((s) => s.sfm);
  const busy = useStudio((s) => s.busy);
  const canExport = model !== null && busy === null;

  return (
    <section className="page">
      <div className="result-head">
        <div>
          <div className="eyebrow">{t("result.eyebrow")}</div>
          <h1 className="page-title">{model && scene ? scene : t("result.title")}</h1>
        </div>
        <div className="result-head-actions">
          <button className="btn-primary" type="button" disabled={!canExport} onClick={studio.exportPly}>
            {t("result.export_ply")}
          </button>
        </div>
      </div>

      <div className="result-layout">
        <div className="viewer-slot result-viewer-slot">
          <Viewer />
        </div>

        <aside className="result-sidebar">
          <ModelCard />

          <div className="card">
            <h2 className="section-title">{t("result.actions")}</h2>
            <div className="action-stack">
              <button className="btn-primary btn-full" type="button" disabled={!canExport} onClick={studio.exportPly}>
                {t("result.export_ply")}
              </button>
              <button className="btn-subtle btn-full" type="button" disabled={!sfm} onClick={studio.exportColmap}>
                {t("result.export_colmap")}
              </button>
              <button
                className="btn-subtle btn-full"
                type="button"
                disabled={!model || model.step >= model.total}
                onClick={() => studio.navigate("process")}
              >
                {t("result.continue")}
              </button>
              <button className="btn-subtle btn-full" type="button" onClick={() => studio.navigate("import")}>
                {t("result.new_job")}
              </button>
            </div>
          </div>

          <div className="card">
            <h2 className="section-title">{t("result.controls")}</h2>
            <ul className="help-list">
              <li>{t("help.orbit")}</li>
              <li>{t("help.zoom")}</li>
              <li>{t("help.compare")}</li>
              <li>{t("help.keys")}</li>
            </ul>
          </div>
        </aside>
      </div>
    </section>
  );
}

function ModelCard() {
  const t = useT();
  const model = useStudio((s) => s.model);
  const scene = useStudio((s) => s.scene);
  const sfm = useStudio((s) => s.sfm);
  const lifecycle = useStudio((s) => s.lifecycle);

  return (
    <div className="card">
      <h2 className="section-title">{t("result.model")}</h2>
      {model ? (
        <dl className="kv-grid">
          <dt>{t("result.scene")}</dt>
          <dd>{scene || "—"}</dd>
          <dt>{t("result.splats")}</dt>
          <dd>{model.splats.toLocaleString()}</dd>
          <dt>{t("result.views")}</dt>
          <dd>{model.views}</dd>
          <dt>{t("result.steps")}</dt>
          <dd>
            {model.step.toLocaleString()} / {model.total.toLocaleString()}
          </dd>
          <dt>{t("result.state")}</dt>
          <dd>{lifecycle === "idle" ? "—" : t(`state.${lifecycle}`)}</dd>
          {sfm && (
            <>
              <dt>{t("result.cameras")}</dt>
              <dd>
                {sfm.stats.registered_images} / {sfm.stats.total_images}
              </dd>
              <dt>{t("result.points")}</dt>
              <dd>{sfm.stats.num_points.toLocaleString()}</dd>
              <dt>{t("result.rmse")}</dt>
              <dd>{sfm.stats.mean_reproj_error_px.toFixed(2)} px</dd>
            </>
          )}
        </dl>
      ) : (
        <p className="muted small">{t("result.no_model")}</p>
      )}
    </div>
  );
}

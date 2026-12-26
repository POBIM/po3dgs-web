import { gpuKind } from "@po3dgs/web-sdk";
import { studio } from "../lib/session";
import { useStudio, useT } from "../lib/use-studio";

/** How to make the browser use the fast graphics card. No page may change that by itself. */
export function GpuHelp() {
  const t = useT();
  const open = useStudio((s) => s.gpuHelp);
  const page = useStudio((s) => s.page);
  const adapter = useStudio((s) => s.adapter);
  const where = studio.gpuSwitch;
  if (!open || !where || page === "process" || page === "result") return null;
  const kind = gpuKind(adapter?.name ?? "");
  const slow = kind === "integrated" || kind === "software";
  return (
    <section className="card gpu-help" aria-labelledby="gpu-help-title">
      <h2 className="section-title" id="gpu-help-title">
        {adapter ? t(slow ? "gpu_help.title_slow" : "gpu_help.title", adapter.name || adapter.device_type) : t("gpu_help.title_none")}
      </h2>
      <p className="small muted">{t("gpu_help.why")}</p>
      {where.flag && (
        <ol>
          <li>
            {t("gpu_help.copy_step")} <code>{where.flag}</code>
          </li>
          <li>{t("gpu_help.enable_step")}</li>
          <li>{t("gpu_help.relaunch_step")}</li>
        </ol>
      )}
      <p className="small muted">{t(where.flag ? "gpu_help.windows_or" : "gpu_help.windows")}</p>
      <div className="gpu-help-actions">
        {where.flag && (
          <button className="btn-primary btn-sm" type="button" onClick={studio.copyGpuFlag}>
            {t("gpu_help.copy")}
          </button>
        )}
        <a className="btn-subtle btn-sm" href={where.windowsSettings}>
          {t("gpu_help.open_windows")}
        </a>
        <button className="btn-subtle btn-sm" type="button" onClick={studio.hideGpuHelp}>
          {t("gpu_help.hide")}
        </button>
      </div>
    </section>
  );
}

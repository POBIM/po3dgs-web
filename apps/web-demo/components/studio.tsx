import { DEVICE_PROFILES } from "@po3dgs/web-sdk";
import { useEffect, type ComponentType } from "react";
import { studio, type PageId, type StudioState } from "../lib/session";
import { nextTheme } from "../lib/theme";
import { useStudio, useT } from "../lib/use-studio";
import { GpuHelp } from "./gpu-help";
import { ImportPage } from "./import-page";
import { ProcessPage } from "./process/process-page";
import { ProjectsPage } from "./projects/projects-page";
import { ReportPage } from "./report/report-page";
import { ResourceMeters } from "./resources/resource-meters";
import { ResultPage } from "./result/result-page";
import { SettingsPage } from "./settings-page";
import { WelcomePage } from "./welcome-page";

const PAGES: Record<PageId, ComponentType> = {
  import: ImportPage,
  settings: SettingsPage,
  process: ProcessPage,
  result: ResultPage,
  report: ReportPage,
  projects: ProjectsPage,
  welcome: WelcomePage,
};

const STEPS: PageId[] = ["import", "settings", "process", "result"];

export default function Studio() {
  const Page = PAGES[useStudio((s) => s.page)];
  const toast = useStudio((s) => s.toast);

  useEffect(() => {
    void studio.boot();
  }, []);

  return (
    <>
      <div className="app-shell">
        <TitleBar />
        <div className="shell-body">
          <Rail />
          <div className="central-wrap">
            <main className="central">
              <GpuHelp />
              <Page />
            </main>
            <LogDrawer />
          </div>
        </div>
      </div>
      {toast && (
        <div className="toast" role="status" aria-live="polite">
          {toast}
        </div>
      )}
    </>
  );
}

function TitleBar() {
  const t = useT();
  const theme = useStudio((s) => s.theme);
  const lang = useStudio((s) => s.lang);
  const smokeRunning = useStudio((s) => s.smokeRunning);
  return (
    <header className="titlebar">
      <div className="titlebar-left">
        <div className="app-logo" aria-hidden="true">
          P
        </div>
        <span className="app-name">{t("app.title")}</span>
        <span className="app-version">{t("app.subtitle")}</span>
      </div>
      <div className="titlebar-right">
        <GpuChip />
        <button className="btn-subtle btn-sm" type="button" disabled={smokeRunning} onClick={studio.smokeTest}>
          {t(smokeRunning ? "gpu.smoke.running" : "gpu.smoke")}
        </button>
        <button
          className="btn-subtle btn-sm"
          type="button"
          onClick={() => studio.setLang(lang === "th" ? "en" : "th")}
        >
          {t("lang.toggle")}
        </button>
        <button className="btn-subtle btn-sm" type="button" onClick={() => studio.setTheme(nextTheme(theme))}>
          {t(`theme.${theme}`)}
        </button>
      </div>
    </header>
  );
}

function GpuChip() {
  const t = useT();
  const adapter = useStudio((s) => s.adapter);
  const error = useStudio((s) => s.gpuError);
  const recommended = useStudio((s) => s.recommended);
  const name = adapter && (adapter.name || adapter.device_type);
  return (
    <div
      className="gpu-chip"
      title={
        adapter
          ? `WebGPU: ${name} (${adapter.backend}, max buf ${Math.round(adapter.max_buffer_size / 1024 ** 2)} MiB)`
          : (error ?? undefined)
      }
    >
      <span className={`gpu-dot ${adapter ? "ok" : error ? "err" : "warn"}`} />
      <span className="gpu-text">
        {adapter ? `${name} · ${DEVICE_PROFILES[recommended].label}` : t(error ? "gpu.unavailable" : "gpu.initializing")}
      </span>
    </div>
  );
}

/** The steps of the job that are behind the user. */
function isDone(s: StudioState, page: PageId): boolean {
  if (page === "import") return s.staged !== null || s.model !== null || s.lifecycle === "sfm";
  if (page === "settings") return s.model !== null || s.lifecycle === "sfm";
  return page === "process" && s.lifecycle === "complete";
}

function Rail() {
  const t = useT();
  const saved = useStudio((s) => s.latest !== null);
  const logOpen = useStudio((s) => s.logOpen);
  const logCount = useStudio((s) => s.log.length);
  return (
    <aside className="rail" aria-label="Navigation">
      <nav className="rail-nav">
        {STEPS.map((page, i) => (
          <RailItem key={page} page={page} mark={String(i + 1)} />
        ))}
        <hr className="rail-sep" />
        <RailItem page="report" mark="☰" />
        <RailItem page="projects" mark="⟲" dot={saved} />
        <RailItem page="welcome" mark="i" />
      </nav>
      <div className="rail-footer">
        <ResourceMeters />
        <button
          className={`btn-subtle btn-full log-toggle-btn${logOpen ? " active" : ""}`}
          type="button"
          onClick={studio.toggleLog}
        >
          <span>{t("rail.log_toggle")}</span>
          <span className="chip chip-muted">{logCount}</span>
        </button>
        <p className="rail-note">{t("rail.local_note")}</p>
      </div>
    </aside>
  );
}

function RailItem({ page, mark, dot = false }: { page: PageId; mark: string; dot?: boolean }) {
  const t = useT();
  const active = useStudio((s) => s.page === page);
  const done = useStudio((s) => isDone(s, page));
  const busy = useStudio((s) => page === "process" && (s.lifecycle === "sfm" || s.lifecycle === "training"));
  return (
    <button
      className={`rail-item${active ? " active" : ""}${done ? " done" : ""}${busy ? " busy" : ""}`}
      type="button"
      aria-current={active ? "page" : undefined}
      onClick={() => studio.navigate(page)}
    >
      <span className={`rail-mark${STEPS.includes(page) ? "" : " rail-mark-icon"}`}>{done && !active ? "✓" : mark}</span>
      <span className="rail-text">
        <span className="rail-title">
          {t(`rail.${page}`)}
          {dot && <span className="rail-saved-dot" aria-hidden="true" />}
        </span>
        <span className="rail-sub">{t(`rail.${page}.sub`)}</span>
      </span>
    </button>
  );
}

function LogDrawer() {
  const t = useT();
  const open = useStudio((s) => s.logOpen);
  const lines = useStudio((s) => s.log);
  if (!open) return null;
  return (
    <section className="log-drawer" aria-label={t("log.title")}>
      <div className="log-drawer-head">
        <div className="log-drawer-title">
          <span className="semibold">{t("log.title")}</span>
          <span className="chip chip-muted">{lines.length}</span>
        </div>
        <div className="log-drawer-actions">
          <button className="btn-subtle btn-xs" type="button" onClick={studio.clearLog}>
            {t("common.clear")}
          </button>
          <button className="btn-subtle btn-xs" type="button" onClick={studio.toggleLog}>
            {t("common.close")}
          </button>
        </div>
      </div>
      <pre className="log-box">{lines.join("\n") || t("log.empty")}</pre>
    </section>
  );
}

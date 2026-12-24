import { useRef, useState } from "react";
import { formatBytes } from "../lib/format";
import { studio, type StagedInput } from "../lib/session";
import { useStudio, useT } from "../lib/use-studio";

export function ImportPage() {
  const t = useT();
  const staged = useStudio((s) => s.staged);
  const error = useStudio((s) => s.importError);
  const busy = useStudio((s) => s.busy);
  const [dragOver, setDragOver] = useState(false);
  const photos = useRef<HTMLInputElement>(null);
  const video = useRef<HTMLInputElement>(null);
  const colmap = useRef<HTMLInputElement>(null);

  /** Hand over the chosen files, and empty the input so the same ones can be chosen again. */
  const take = (input: HTMLInputElement, stage: (files: File[]) => void) => {
    const files = Array.from(input.files ?? []);
    input.value = "";
    if (files.length > 0) stage(files);
  };

  return (
    <section className="page">
      <div className="page-header">
        <div className="eyebrow">{t("import.eyebrow")}</div>
        <h1 className="page-title">{t("import.title")}</h1>
        <p className="page-subtitle">{t("import.subtitle")}</p>
      </div>

      <input
        ref={photos}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        multiple
        hidden
        onChange={(e) => take(e.currentTarget, studio.stagePhotos)}
      />
      <input
        ref={video}
        type="file"
        accept="video/*,.osv,.insv"
        multiple
        hidden
        onChange={(e) => take(e.currentTarget, studio.stageVideo)}
      />
      <input
        ref={(el) => {
          colmap.current = el;
          el?.setAttribute("webkitdirectory", "");
        }}
        type="file"
        multiple
        hidden
        onChange={(e) => take(e.currentTarget, studio.stageColmap)}
      />

      <div
        className={`drop-zone${staged ? " compact" : ""}${dragOver ? " drag-over" : ""}`}
        role="button"
        tabIndex={0}
        onClick={() => photos.current?.click()}
        onKeyDown={(e) => {
          if (e.key !== "Enter" && e.key !== " ") return;
          e.preventDefault();
          photos.current?.click();
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          studio.stageDropped(Array.from(e.dataTransfer.files));
        }}
      >
        <div className="drop-icon" aria-hidden="true">
          <svg
            viewBox="0 0 24 24"
            width="24"
            height="24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <line x1="12" y1="19" x2="12" y2="5" />
            <polyline points="6 11 12 5 18 11" />
          </svg>
        </div>
        <div className="drop-headline">{t("drop.headline")}</div>
        <div className="drop-formats">{t("drop.formats")}</div>
      </div>

      <div className="action-bar">
        <button className="btn-subtle" type="button" onClick={() => photos.current?.click()}>
          {t("drop.pick_photos")}
        </button>
        <button className="btn-subtle" type="button" onClick={() => video.current?.click()}>
          {t("drop.pick_video")}
        </button>
        <button className="btn-subtle" type="button" onClick={() => colmap.current?.click()}>
          {t("drop.pick_colmap")}
        </button>
        <span className="v-sep" aria-hidden="true" />
        <button className="btn-subtle" type="button" disabled={busy !== null} onClick={studio.buildSynthetic}>
          {t("drop.synthetic")}
        </button>
        <button className="btn-subtle" type="button" onClick={() => studio.navigate("projects")}>
          {t("drop.history")}
        </button>
      </div>

      <LatestProject />

      {error && (
        <div className="card card-error">
          <div className="error-text">{error}</div>
        </div>
      )}
      {staged && <StagedCard staged={staged} />}
    </section>
  );
}

function LatestProject() {
  const t = useT();
  const latest = useStudio((s) => s.latest);
  const busy = useStudio((s) => s.busy);
  if (!latest) return null;
  return (
    <div className="card card-compact latest-card">
      <div className="latest-card-left">
        <span className="pill pill-teal">{t("import.latest")}</span>
        <span className="muted">
          {latest.name} · {t(latest.state === "trained" ? "projects.state_trained" : "projects.state_cameras")}
        </span>
      </div>
      <div className="latest-card-actions">
        <button
          className="btn-primary btn-sm"
          type="button"
          disabled={busy !== null}
          onClick={() => studio.openProject(latest.id)}
        >
          {t("projects.action_open")}
        </button>
        <button className="btn-subtle btn-sm" type="button" onClick={() => studio.navigate("projects")}>
          {t("import.all_projects")}
        </button>
      </div>
    </div>
  );
}

/** What the pictures were taken with: recognised from the file, and open to correction. */
function CameraChoice({ staged: { camera, seen } }: { staged: StagedInput }) {
  const t = useT();
  if (camera === "osv" || camera === "insv") {
    return (
      <div className="staged-camera">
        <span className="pill pill-teal">{camera === "osv" ? t("capture.osv") : t("capture.insv", seen?.model ?? "")}</span>
        <p className="small muted">
          {seen && `${t("input.lenses", seen.width.toLocaleString())} · `}
          {t("capture.osv.hint")}
        </p>
      </div>
    );
  }
  return (
    <div className="staged-camera">
      <div className="segmented" role="group" aria-label={t("capture.title")}>
        {(["normal", "equirect"] as const).map((kind) => (
          <button
            key={kind}
            className={`seg-btn${camera === kind ? " active" : ""}`}
            type="button"
            aria-pressed={camera === kind}
            onClick={() => studio.setCamera(kind)}
          >
            {t(`capture.${kind}`)}
          </button>
        ))}
      </div>
      {camera === "equirect" && seen && !seen.exact360 ? (
        <p className="small error-text" role="status">{t("import.not_erp")}</p>
      ) : (
        <p className="small muted">{t(`capture.${camera}.hint`)}</p>
      )}
    </div>
  );
}

function StagedCard({ staged }: { staged: StagedInput }) {
  const t = useT();
  const size = formatBytes(staged.totalBytes);
  return (
    <div className="card staged-card">
      <div className="staged-top">
        {staged.thumbUrl !== null && (
          <div className={`staged-thumb${staged.camera === "normal" ? "" : " staged-thumb-360"}`}>
            {staged.thumbUrl ? (
              // eslint-disable-next-line @next/next/no-img-element -- a local file, not a served image
              <img src={staged.thumbUrl} alt={t("import.staged.preview")} />
            ) : (
              <span className="small muted">{t("import.staged.preview_loading")}</span>
            )}
          </div>
        )}
        <div className="staged-info">
          <div className="staged-title-row">
            <h2 className="section-title">{staged.label}</h2>
            <span className="pill pill-teal">{t(`import.staged.${staged.kind}`)}</span>
          </div>
          <div className="muted">
            {staged.kind === "video"
              ? t("import.staged.video_meta", size)
              : t("import.staged.count", staged.files.length, size)}
          </div>
          <p className="small muted">{t(`import.staged.hint_${staged.kind}`)}</p>
          {staged.kind !== "colmap" && <CameraChoice staged={staged} />}
        </div>
      </div>
      <div className="staged-footer">
        <button className="btn-subtle" type="button" onClick={studio.clearStaged}>
          {t("common.clear")}
        </button>
        <div className="staged-footer-right">
          <button className="btn-subtle" type="button" onClick={() => studio.navigate("settings")}>
            {t("import.configure")}
          </button>
          <button className="btn-primary" type="button" onClick={studio.build}>
            {t("import.build_now")}
          </button>
        </div>
      </div>
    </div>
  );
}

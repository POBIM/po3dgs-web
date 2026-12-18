import type { ProjectMeta } from "@po3dgs/web-sdk";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useStudio, useT } from "../../lib/use-studio";
import { formatBytes, formatDateTime, formatSplatsCompact } from "../report/format";
import {
  useProjectsAdapter,
  type ProjectsData,
  type ProjectsHandlers,
} from "./projects-adapter";

export interface ProjectsPageProps {
  /** Optional override for saved projects data; defaults to `useProjectsAdapter`. */
  data?: ProjectsData;
  /** Optional override for action handlers; defaults to `useProjectsAdapter`. */
  handlers?: ProjectsHandlers;
}

type StateFilter = "all" | "trained" | "cameras";
type SortBy = "newest" | "name" | "largest";

export function ProjectsPage(props: ProjectsPageProps = {}) {
  const adapted = useProjectsAdapter();
  const data = props.data ?? adapted.data;
  const handlers = props.handlers ?? adapted.handlers;
  return <ProjectsView data={data} handlers={handlers} />;
}

interface ProjectsViewProps {
  data: ProjectsData;
  handlers: ProjectsHandlers;
}

function ProjectsView({ data, handlers }: ProjectsViewProps) {
  const t = useT();
  const lang = useStudio((s) => s.lang);

  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<StateFilter>("all");
  const [sort, setSort] = useState<SortBy>("newest");
  const [renameTarget, setRenameTarget] = useState<ProjectMeta | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ProjectMeta | null>(null);

  // Lazy-loaded object URLs for thumbnails fetched via `handlers.loadThumbnail`.
  const [loadedThumbs, setLoadedThumbs] = useState<Record<string, string>>({});
  const thumbUrlsRef = useRef<Map<string, string>>(new Map());

  useEffect(() => {
    const loader = handlers.loadThumbnail;
    if (!loader) return;
    let cancelled = false;
    const missingIds = data.projects
      .map((p) => p.id)
      .filter((id) => !data.thumbnails?.[id] && !thumbUrlsRef.current.has(id));

    for (const id of missingIds) {
      void loader(id)
        .then((blob) => {
          if (cancelled || !blob) return;
          const url = URL.createObjectURL(blob);
          thumbUrlsRef.current.set(id, url);
          setLoadedThumbs((prev) => ({ ...prev, [id]: url }));
        })
        .catch(() => undefined);
    }

    return () => {
      cancelled = true;
    };
  }, [data.projects, data.thumbnails, handlers.loadThumbnail]);

  // Revoke any object URLs on unmount to keep memory bounded.
  useEffect(() => {
    const map = thumbUrlsRef.current;
    return () => {
      for (const url of map.values()) URL.revokeObjectURL(url);
      map.clear();
    };
  }, []);

  const totalCount = data.projects.length;
  const trainedCount = useMemo(
    () => data.projects.filter((p) => p.state === "trained").length,
    [data.projects]
  );
  const camerasOnlyCount = totalCount - trainedCount;

  const projectsBytes = useMemo(
    () => data.projects.reduce((sum, p) => sum + (p.bytes > 0 ? p.bytes : 0), 0),
    [data.projects]
  );

  const storage = data.storage ?? null;
  const usedBytes = storage ? storage.used : projectsBytes > 0 ? projectsBytes : null;
  const freeBytes = storage && storage.quota > 0 ? Math.max(0, storage.quota - storage.used) : null;
  const usedPct = storage && storage.quota > 0 ? Math.min(100, (storage.used / storage.quota) * 100) : null;

  const visibleProjects = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = data.projects.filter((p) => {
      if (filter === "trained" && p.state !== "trained") return false;
      if (filter === "cameras" && p.state !== "cameras") return false;
      if (q && !p.name.toLowerCase().includes(q)) return false;
      return true;
    });
    const copy = [...list];
    if (sort === "newest") {
      copy.sort((a, b) => Math.max(b.updated, b.created) - Math.max(a.updated, a.created));
    } else if (sort === "name") {
      copy.sort((a, b) => a.name.localeCompare(b.name, lang === "th" ? "th" : "en"));
    } else if (sort === "largest") {
      copy.sort((a, b) => b.bytes - a.bytes);
    }
    return copy;
  }, [data.projects, filter, search, sort, lang]);

  return (
    <section className="page projects-page" id="page-projects">
      <header className="projects-head">
        <div className="page-header compact-header">
          <div className="eyebrow">{t("projects.eyebrow")}</div>
          <h1 className="page-title">{t("projects.title")}</h1>
          <p className="page-subtitle">{t("projects.subtitle")}</p>
        </div>
        <div className="projects-head-actions">
          {handlers.refresh && (
            <button
              className="btn-subtle btn-sm"
              type="button"
              disabled={Boolean(data.loading)}
              onClick={() => void handlers.refresh!()}
            >
              {t("projects.refresh")}
            </button>
          )}
          {handlers.goToImport && (
            <button className="btn-primary btn-sm" type="button" onClick={handlers.goToImport}>
              {t("projects.new_job")}
            </button>
          )}
        </div>
      </header>

      {data.error && (
        <div className="card card-compact card-error" role="alert">
          <span className="error-text small">{data.error}</span>
        </div>
      )}

      <div className="projects-kpi-grid">
        <div className="card kpi-tile">
          <div className="kpi-value">{totalCount.toLocaleString()}</div>
          <div className="kpi-label">{t("projects.kpi_total")}</div>
        </div>
        <div className="card kpi-tile">
          <div className="kpi-value ok-text">{trainedCount.toLocaleString()}</div>
          <div className="kpi-label">{t("projects.kpi_trained")}</div>
        </div>
        {usedBytes !== null && (
          <div className="card kpi-tile">
            <div className="kpi-value accent-text">{formatBytes(usedBytes)}</div>
            <div className="kpi-label">{t("projects.kpi_used")}</div>
          </div>
        )}
        {freeBytes !== null && (
          <div className="card kpi-tile">
            <div className="kpi-value teal-text">{formatBytes(freeBytes)}</div>
            <div className="kpi-label">{t("projects.kpi_free")}</div>
          </div>
        )}
      </div>

      {storage && storage.quota > 0 && usedPct !== null && (
        <div className="card projects-storage-card">
          <div className="projects-storage-row">
            <span>
              {t(
                "projects.storage_bar",
                formatBytes(storage.used),
                formatBytes(storage.quota),
                formatBytes(Math.max(0, storage.quota - storage.used))
              )}
            </span>
            {projectsBytes > 0 && (
              <span>{t("projects.storage_bar_projects_only", formatBytes(projectsBytes))}</span>
            )}
          </div>
          <div
            className="projects-storage-track"
            role="progressbar"
            aria-valuenow={Math.round(usedPct)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label={t("projects.kpi_used")}
          >
            <div
              className={`projects-storage-fill${
                usedPct >= 90 ? " projects-storage-full" : usedPct >= 75 ? " projects-storage-high" : ""
              }`}
              style={{ width: `${Math.max(usedPct > 0 ? 1.5 : 0, usedPct)}%` }}
            />
          </div>
        </div>
      )}

      {data.loading && totalCount === 0 ? (
        <div className="card projects-loading" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>{t("projects.loading")}</span>
        </div>
      ) : totalCount === 0 ? (
        <div className="card projects-empty">
          <h2 className="section-title">{t("projects.empty_title")}</h2>
          <p className="muted">{t("projects.empty_hint")}</p>
          {handlers.goToImport && (
            <div className="empty-actions">
              <button className="btn-primary" type="button" onClick={handlers.goToImport}>
                {t("projects.empty_cta")}
              </button>
            </div>
          )}
        </div>
      ) : (
        <>
          <div className="card projects-toolbar">
            <div className="projects-toolbar-left">
              <div className="projects-search-wrap">
                <input
                  type="search"
                  className="projects-search-input"
                  value={search}
                  placeholder={t("projects.search_placeholder")}
                  aria-label={t("projects.search_placeholder")}
                  onChange={(e) => setSearch(e.target.value)}
                />
                {search && (
                  <button
                    type="button"
                    className="projects-search-clear"
                    aria-label={t("projects.search_clear")}
                    onClick={() => setSearch("")}
                  >
                    ×
                  </button>
                )}
              </div>

              <div className="projects-filters" role="group" aria-label={t("projects.filter_all")}>
                {(
                  [
                    ["all", t("projects.filter_all"), totalCount],
                    ["trained", t("projects.filter_trained"), trainedCount],
                    ["cameras", t("projects.filter_cameras"), camerasOnlyCount],
                  ] as const
                ).map(([id, label, count]) => (
                  <button
                    key={id}
                    type="button"
                    className={`projects-filter-btn${filter === id ? " active" : ""}`}
                    aria-pressed={filter === id}
                    onClick={() => setFilter(id)}
                  >
                    {label} ({count})
                  </button>
                ))}
              </div>
            </div>

            <div className="projects-sort-wrap">
              <label className="projects-sort-label" htmlFor="projects-sort-select">
                {t("projects.sort_label")}
              </label>
              <select
                id="projects-sort-select"
                className="projects-sort-select"
                value={sort}
                onChange={(e) => setSort(e.target.value as SortBy)}
              >
                <option value="newest">{t("projects.sort_newest")}</option>
                <option value="name">{t("projects.sort_name")}</option>
                <option value="largest">{t("projects.sort_largest")}</option>
              </select>
            </div>
          </div>

          {visibleProjects.length === 0 ? (
            <div className="card projects-empty">
              <p className="muted">{t("projects.no_match")}</p>
              <button
                className="btn-subtle btn-sm"
                type="button"
                onClick={() => {
                  setSearch("");
                  setFilter("all");
                }}
              >
                {t("projects.reset_filters")}
              </button>
            </div>
          ) : (
            <div className="projects-list">
              {visibleProjects.map((project) => {
                const thumbUrl = data.thumbnails?.[project.id] ?? loadedThumbs[project.id] ?? null;
                const isBusy = data.busyId === project.id;
                const anyBusy = data.busyId !== null && data.busyId !== undefined;
                return (
                  <ProjectCard
                    key={project.id}
                    project={project}
                    thumbUrl={thumbUrl}
                    isBusy={isBusy}
                    disabled={anyBusy}
                    handlers={handlers}
                    onRequestRename={() => setRenameTarget(project)}
                    onRequestDelete={() => setDeleteTarget(project)}
                  />
                );
              })}
            </div>
          )}
        </>
      )}

      {renameTarget && handlers.rename && (
        <RenameDialog
          project={renameTarget}
          onClose={() => setRenameTarget(null)}
          onSubmit={async (name) => {
            await handlers.rename!(renameTarget.id, name);
            setRenameTarget(null);
          }}
        />
      )}

      {deleteTarget && handlers.remove && (
        <DeleteDialog
          project={deleteTarget}
          onClose={() => setDeleteTarget(null)}
          onConfirm={async () => {
            await handlers.remove!(deleteTarget.id);
            setDeleteTarget(null);
          }}
        />
      )}
    </section>
  );
}

interface ProjectCardProps {
  project: ProjectMeta;
  thumbUrl: string | null;
  isBusy: boolean;
  disabled: boolean;
  handlers: ProjectsHandlers;
  onRequestRename: () => void;
  onRequestDelete: () => void;
}

function ProjectCard({
  project,
  thumbUrl,
  isBusy,
  disabled,
  handlers,
  onRequestRename,
  onRequestDelete,
}: ProjectCardProps) {
  const t = useT();
  const lang = useStudio((s) => s.lang);

  const sourceLabel =
    project.source === "video"
      ? t("projects.source_video")
      : project.source === "colmap"
        ? t("projects.source_colmap")
        : t("projects.source_photos");

  const facts: string[] = [];
  const dateText = formatDateTime(Math.max(project.updated, project.created), lang);
  if (dateText) facts.push(dateText);
  if (project.photos > 0) facts.push(t("projects.fact_photos", project.photos.toLocaleString()));
  if (project.sfm) {
    facts.push(
      t(
        "projects.fact_cameras",
        project.sfm.registered_images.toLocaleString(),
        project.sfm.total_images.toLocaleString()
      )
    );
  }
  if (project.steps !== null && project.steps > 0) {
    facts.push(t("projects.fact_steps", project.steps.toLocaleString()));
  }
  if (project.splats !== null && project.splats > 0) {
    facts.push(t("projects.fact_splats", formatSplatsCompact(project.splats)));
  }
  if (project.psnr !== null && Number.isFinite(project.psnr)) {
    facts.push(t("projects.fact_psnr", project.psnr.toFixed(1)));
  }

  const hasPrimaryGroup = Boolean(handlers.open || handlers.continueTraining);
  const hasManageGroup = Boolean(handlers.rename || handlers.remove);

  return (
    <article className="card projects-card">
      <div className="projects-thumb" aria-hidden={thumbUrl ? undefined : true}>
        {thumbUrl ? (
          <img src={thumbUrl} alt={project.name} loading="lazy" />
        ) : (
          <span className="projects-thumb-placeholder">{sourceLabel}</span>
        )}
      </div>

      <div className="projects-body">
        <div className="projects-title-row">
          <div className="projects-title-left">
            <h2 className="projects-name" title={project.name}>
              {project.name}
            </h2>
            <span className={`pill ${project.state === "trained" ? "pill-ok" : "pill-teal"}`}>
              {t(project.state === "trained" ? "projects.state_trained" : "projects.state_cameras")}
            </span>
            <span className="chip chip-muted">{sourceLabel}</span>
          </div>

          {project.bytes > 0 && <span className="projects-size">{formatBytes(project.bytes)}</span>}
        </div>

        {facts.length > 0 && <div className="projects-meta-line">{facts.join("  ·  ")}</div>}

        {(hasPrimaryGroup || hasManageGroup) && (
          <div className="projects-actions">
            {handlers.open && (
              <button
                className="btn-primary btn-sm"
                type="button"
                disabled={disabled}
                onClick={() => void handlers.open!(project)}
              >
                {t(isBusy ? "projects.action_opening" : "projects.action_open")}
              </button>
            )}

            {handlers.continueTraining && (
              <button
                className="btn-subtle btn-sm"
                type="button"
                disabled={disabled}
                onClick={() => void handlers.continueTraining!(project)}
              >
                {t("projects.action_continue")}
              </button>
            )}

            {hasPrimaryGroup && hasManageGroup && <span className="v-sep" aria-hidden="true" />}

            {handlers.rename && (
              <button
                className="btn-subtle btn-sm"
                type="button"
                disabled={disabled}
                onClick={onRequestRename}
              >
                {t("projects.action_rename")}
              </button>
            )}

            {handlers.remove && (
              <button
                className="btn-danger-outline btn-sm"
                type="button"
                disabled={disabled}
                onClick={onRequestDelete}
              >
                {t("projects.action_delete")}
              </button>
            )}
          </div>
        )}
      </div>
    </article>
  );
}

function RenameDialog({
  project,
  onClose,
  onSubmit,
}: {
  project: ProjectMeta;
  onClose: () => void;
  onSubmit: (name: string) => Promise<void>;
}) {
  const t = useT();
  const [draft, setDraft] = useState(project.name);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    inputRef.current?.select();
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !saving) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, saving]);

  const trimmed = draft.trim();
  const handleFormSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!trimmed || saving) return;
    setSaving(true);
    try {
      await onSubmit(trimmed);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="projects-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !saving) onClose();
      }}
    >
      <form
        className="projects-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="projects-rename-title"
        onSubmit={(e) => void handleFormSubmit(e)}
      >
        <h2 id="projects-rename-title" className="projects-modal-title">
          {t("projects.rename_title")}
        </h2>
        <p className="projects-modal-text">{t("projects.rename_hint")}</p>

        <div className="projects-modal-field">
          <label className="form-label" htmlFor="projects-rename-input">
            {t("projects.rename_label")}
          </label>
          <input
            ref={inputRef}
            id="projects-rename-input"
            type="text"
            className="projects-modal-input"
            value={draft}
            maxLength={120}
            disabled={saving}
            onChange={(e) => setDraft(e.target.value)}
          />
        </div>

        <div className="projects-modal-actions">
          <button className="btn-subtle btn-sm" type="button" disabled={saving} onClick={onClose}>
            {t("common.cancel")}
          </button>
          <button className="btn-primary btn-sm" type="submit" disabled={!trimmed || saving}>
            {t(saving ? "projects.rename_saving" : "projects.rename_save")}
          </button>
        </div>
      </form>
    </div>
  );
}

function DeleteDialog({
  project,
  onClose,
  onConfirm,
}: {
  project: ProjectMeta;
  onClose: () => void;
  onConfirm: () => Promise<void>;
}) {
  const t = useT();
  const [deleting, setDeleting] = useState(false);
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    cancelRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !deleting) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, deleting]);

  const lossItems: string[] = [];
  if (project.photos > 0) {
    lossItems.push(t("projects.delete_loss_photos", project.photos.toLocaleString()));
  } else {
    lossItems.push(t("projects.delete_loss_cameras"));
  }
  if (project.state === "trained") {
    lossItems.push(
      project.splats !== null && project.splats > 0
        ? t("projects.delete_loss_model", formatSplatsCompact(project.splats))
        : t("projects.delete_loss_model_plain")
    );
  }
  lossItems.push(t("projects.delete_loss_report"));

  const handleConfirm = async () => {
    if (deleting) return;
    setDeleting(true);
    try {
      await onConfirm();
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div
      className="projects-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !deleting) onClose();
      }}
    >
      <div
        className="projects-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="projects-delete-title"
      >
        <h2 id="projects-delete-title" className="projects-modal-title">
          {t("projects.delete_title", project.name)}
        </h2>
        <p className="projects-modal-text">{t("projects.delete_intro")}</p>

        <div className="projects-delete-box">
          <div className="projects-delete-box-title">{t("projects.delete_will_lose")}</div>
          <ul className="projects-delete-list">
            {lossItems.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>

        {project.bytes > 0 && (
          <p className="projects-modal-text">{t("projects.delete_free_space", formatBytes(project.bytes))}</p>
        )}

        <div className="projects-modal-actions">
          <button
            ref={cancelRef}
            className="btn-subtle btn-sm"
            type="button"
            disabled={deleting}
            onClick={onClose}
          >
            {t("common.cancel")}
          </button>
          <button
            className="btn-danger btn-sm"
            type="button"
            disabled={deleting}
            onClick={() => void handleConfirm()}
          >
            {t(deleting ? "projects.delete_deleting" : "projects.delete_confirm")}
          </button>
        </div>
      </div>
    </div>
  );
}

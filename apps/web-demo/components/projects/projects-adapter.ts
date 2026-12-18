import type { CachedSessionMeta, ProjectMeta, ProjectStore } from "@po3dgs/web-sdk";
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { studio } from "../../lib/session";
import { useStudio } from "../../lib/use-studio";

export interface StorageUsage {
  used: number;
  quota: number;
}

export interface ProjectsData {
  projects: readonly ProjectMeta[];
  /** Optional map of project id -> object URL or data URL for thumbnails. */
  thumbnails?: Readonly<Record<string, string | null>>;
  /** Browser storage used and total quota in bytes, when available. */
  storage?: StorageUsage | null;
  loading?: boolean;
  busyId?: string | null;
  error?: string | null;
}

export interface ProjectsHandlers {
  refresh?: () => Promise<void> | void;
  open?: (project: ProjectMeta) => Promise<void> | void;
  continueTraining?: (project: ProjectMeta) => Promise<void> | void;
  rename?: (id: string, name: string) => Promise<void> | void;
  remove?: (id: string) => Promise<void> | void;
  /** Lazily fetch a thumbnail Blob when not already present in `thumbnails`. */
  loadThumbnail?: (id: string) => Promise<Blob | null>;
  goToImport?: () => void;
}

export interface ProjectStoreCallbacks {
  open?: (project: ProjectMeta, store: ProjectStore) => Promise<void> | void;
  continueTraining?: (project: ProjectMeta, store: ProjectStore) => Promise<void> | void;
}

interface AdapterSource {
  store: { instance: ProjectStore; callbacks: ProjectStoreCallbacks } | null;
  override: { data: ProjectsData; handlers: ProjectsHandlers } | null;
}

let source: AdapterSource = { store: null, override: null };
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function getSource(): AdapterSource {
  return source;
}

/** Connect team F's `ProjectStore` in one place so the Projects page uses it automatically. */
export function connectProjectStore(store: ProjectStore, callbacks: ProjectStoreCallbacks = {}): void {
  source = { store: { instance: store, callbacks }, override: null };
  emit();
}

/** Disconnect any connected store or override and return to the default browser-cache adapter. */
export function resetProjectsAdapter(): void {
  source = { store: null, override: null };
  emit();
}

/** Override data & handlers directly (used by tests or custom hosts). */
export function setProjectsOverride(data: ProjectsData, handlers: ProjectsHandlers = {}): void {
  source = { store: null, override: { data, handlers } };
  emit();
}

async function estimateBrowserStorage(): Promise<StorageUsage | null> {
  try {
    if (typeof navigator === "undefined" || !navigator.storage?.estimate) return null;
    const est = await navigator.storage.estimate();
    if (typeof est.usage !== "number" || typeof est.quota !== "number" || est.quota <= 0) return null;
    return { used: Math.max(0, est.usage), quota: est.quota };
  } catch {
    return null;
  }
}

function cachedToProjectMeta(cached: CachedSessionMeta): ProjectMeta {
  const savedMs = Date.parse(cached.savedAtIso);
  const ts = Number.isFinite(savedMs) ? savedMs : Date.now();
  return {
    id: "opfs-cached-session",
    name: cached.label,
    created: ts,
    updated: ts,
    source: "photos",
    state: "cameras",
    photos: cached.stats.total_images,
    sfm: cached.stats,
    splats: null,
    steps: null,
    psnr: null,
    bytes: 0,
  };
}

/**
 * Small adapter hook bridging `ProjectStore` (team F), any test/host override, or the
 * current legacy OPFS cached session into props for `ProjectsPage`.
 */
export function useProjectsAdapter(): { data: ProjectsData; handlers: ProjectsHandlers } {
  const active = useSyncExternalStore(subscribe, getSource, getSource);
  const cached = useStudio((s) => s.cached);
  const studioBusy = useStudio((s) => s.busy);

  const [storeProjects, setStoreProjects] = useState<ProjectMeta[]>([]);
  const [storage, setStorage] = useState<StorageUsage | null>(null);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshStore = useCallback(async () => {
    const connected = active.store;
    if (!connected) {
      await studio.refreshCache();
      setStorage(await estimateBrowserStorage());
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [list, usage] = await Promise.all([
        connected.instance.list(),
        connected.instance.usage().catch(() => estimateBrowserStorage()),
      ]);
      setStoreProjects(list);
      setStorage(usage && usage.quota > 0 ? usage : null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [active.store]);

  useEffect(() => {
    if (active.override) return;
    void refreshStore();
  }, [active.override, refreshStore]);

  const fallbackProjects = useMemo(
    () => (cached ? [cachedToProjectMeta(cached)] : []),
    [cached]
  );

  return useMemo(() => {
    const goToImport = () => studio.navigate("import");

    if (active.override) {
      return {
        data: active.override.data,
        handlers: { goToImport, ...active.override.handlers },
      };
    }

    if (active.store) {
      const { instance, callbacks } = active.store;
      const runWithBusy = async (id: string, fn: () => Promise<void> | void) => {
        setBusyId(id);
        setError(null);
        try {
          await fn();
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err));
        } finally {
          setBusyId((prev) => (prev === id ? null : prev));
        }
      };

      const handlers: ProjectsHandlers = {
        refresh: refreshStore,
        open: callbacks.open ? (p) => runWithBusy(p.id, () => callbacks.open!(p, instance)) : undefined,
        continueTraining: callbacks.continueTraining
          ? (p) => runWithBusy(p.id, () => callbacks.continueTraining!(p, instance))
          : undefined,
        rename: async (id, name) => {
          await runWithBusy(id, async () => {
            await instance.rename(id, name);
            await refreshStore();
          });
        },
        remove: async (id) => {
          await runWithBusy(id, async () => {
            await instance.remove(id);
            await refreshStore();
          });
        },
        loadThumbnail: (id) => instance.thumbnail(id),
        goToImport,
      };

      return {
        data: {
          projects: storeProjects,
          storage,
          loading,
          busyId,
          error,
        },
        handlers,
      };
    }

    // Legacy OPFS single-session fallback before team F's ProjectStore is wired.
    const handlers: ProjectsHandlers = {
      refresh: refreshStore,
      open: cached ? () => studio.restore() : undefined,
      remove: cached ? () => studio.clearCache() : undefined,
      goToImport,
    };

    return {
      data: {
        projects: fallbackProjects,
        storage,
        loading: false,
        busyId: studioBusy === "restore" && cached ? "opfs-cached-session" : null,
        error: null,
      },
      handlers,
    };
  }, [active, storeProjects, fallbackProjects, storage, loading, busyId, error, refreshStore, cached, studioBusy]);
}

// Dev-only hook on `window.po3dgs` so tests can feed realistic ProjectMeta fixtures cleanly.
if (process.env.NODE_ENV !== "production" && typeof globalThis !== "undefined") {
  const g = globalThis as Record<string, unknown>;
  const existing = typeof g.po3dgs === "object" && g.po3dgs !== null ? (g.po3dgs as Record<string, unknown>) : {};
  g.po3dgs = {
    ...existing,
    projectsAdapter: {
      connect: connectProjectStore,
      override: setProjectsOverride,
      reset: resetProjectsAdapter,
    },
  };
}

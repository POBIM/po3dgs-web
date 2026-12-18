import type { ProjectMeta } from "@po3dgs/web-sdk";
import { useCallback, useEffect, useMemo, useState } from "react";
import { studio } from "../../lib/session";

export interface ProjectsData {
  projects: readonly ProjectMeta[];
  /** Bytes this site uses in the browser's storage, and may use. */
  storage: { used: number; quota: number } | null;
  loading: boolean;
  busyId: string | null;
  error: string | null;
}

export interface ProjectsHandlers {
  refresh: () => Promise<void>;
  open: (project: ProjectMeta) => Promise<void>;
  train: (project: ProjectMeta) => Promise<void>;
  rename: (id: string, name: string) => Promise<void>;
  remove: (id: string) => Promise<void>;
  loadThumbnail: (id: string) => Promise<Blob | null>;
  goToImport: () => void;
}

/** The saved projects and what can be done with them, for `ProjectsPage`. */
export function useProjects(): { data: ProjectsData; handlers: ProjectsHandlers } {
  const [projects, setProjects] = useState<ProjectMeta[]>([]);
  const [storage, setStorage] = useState<ProjectsData["storage"]>(null);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setProjects(await studio.projects.list());
      const usage = await studio.projects.usage();
      setStorage(usage.quota > 0 ? usage : null);
    } catch (err) {
      setError(studio.reason(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => void refresh(), [refresh]);

  const handlers = useMemo<ProjectsHandlers>(() => {
    const during = async (id: string, work: () => Promise<void>) => {
      setBusyId(id);
      setError(null);
      try {
        await work();
      } catch (err) {
        setError(studio.reason(err));
      } finally {
        setBusyId((busy) => (busy === id ? null : busy));
      }
    };
    const changed = () => Promise.all([refresh(), studio.refreshLatest()]);
    return {
      refresh,
      open: ({ id }) => during(id, () => studio.openProject(id)),
      train: ({ id }) => during(id, () => studio.trainProject(id)),
      rename: (id, name) =>
        during(id, async () => {
          await studio.projects.rename(id, name);
          await changed();
        }),
      remove: (id) =>
        during(id, async () => {
          await studio.removeProject(id);
          await changed();
        }),
      loadThumbnail: (id) => studio.projects.thumbnail(id),
      goToImport: () => studio.navigate("import"),
    };
  }, [refresh]);

  return { data: { projects, storage, loading, busyId, error }, handlers };
}

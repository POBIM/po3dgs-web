import { useSyncExternalStore } from "react";
import { jobLog } from "../../lib/job-log";
import type { Translate } from "../../lib/use-studio";
import { sharedViewer } from "../viewer3d/shared-viewer";

export type ReportViewPreset = "iso" | "front" | "top" | "right";

export interface ReportView {
  id: string;
  /** Validated `data:image/(png|jpeg|webp);base64,...` URL so views render offline and export cleanly. */
  dataUrl: string;
  caption: string;
  preset?: ReportViewPreset;
  capturedAt: number;
}

const VALID_IMAGE_DATA_URL = /^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=\s]+$/;

export function isValidImageDataUrl(url: string): boolean {
  return VALID_IMAGE_DATA_URL.test(url);
}

export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const value = typeof reader.result === "string" ? reader.result : "";
      if (isValidImageDataUrl(value)) resolve(value);
      else reject(new Error("Unsupported image data URL"));
    };
    reader.onerror = () => reject(reader.error ?? new Error("Failed to read image"));
    reader.readAsDataURL(blob);
  });
}

export interface ReportStoreSnapshot {
  views: readonly ReportView[];
}

class ReportStore {
  private snapshot: ReportStoreSnapshot = {
    views: [],
  };
  private listeners = new Set<() => void>();
  private nextId = 1;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): ReportStoreSnapshot => this.snapshot;

  private emit(): void {
    for (const listener of this.listeners) listener();
  }

  addView(input: { dataUrl: string; caption: string; preset?: ReportViewPreset }): ReportView | null {
    if (!isValidImageDataUrl(input.dataUrl)) return null;
    const view: ReportView = {
      id: `view-${this.nextId++}`,
      dataUrl: input.dataUrl,
      caption: input.caption,
      preset: input.preset,
      capturedAt: Date.now(),
    };
    this.snapshot = { ...this.snapshot, views: [...this.snapshot.views, view] };
    this.emit();
    return view;
  }

  removeView(id: string): void {
    const next = this.snapshot.views.filter((v) => v.id !== id);
    if (next.length === this.snapshot.views.length) return;
    this.snapshot = { ...this.snapshot, views: next };
    this.emit();
  }

  clearViews(): void {
    if (this.snapshot.views.length === 0) return;
    this.snapshot = { ...this.snapshot, views: [] };
    this.emit();
  }
}

export const reportStore = new ReportStore();

/** The pictures belong to the job they were taken of. */
let job = jobLog.job;
jobLog.subscribe(() => {
  if (jobLog.job === job) return;
  job = jobLog.job;
  reportStore.clearViews();
});

const STANDARD_VIEWS: readonly ReportViewPreset[] = ["iso", "front", "top", "right"];

/** Add the four standard pictures of the scene. */
export async function addStandardViews(t: Translate): Promise<void> {
  for (const preset of STANDARD_VIEWS) {
    const picture = await sharedViewer.capture({ from: preset, width: 1280, height: 800 });
    reportStore.addView({ dataUrl: await blobToDataUrl(picture), caption: t(`report.view_preset_${preset}`), preset });
  }
}

export function useReportStore(): ReportStoreSnapshot {
  return useSyncExternalStore(reportStore.subscribe, reportStore.getSnapshot, reportStore.getSnapshot);
}

// For tests in the browser, beside `studio` and `jobLog`.
if (process.env.NODE_ENV !== "production") {
  const tools = (globalThis as { po3dgs?: object }).po3dgs;
  Object.assign(globalThis, { po3dgs: { ...tools, reportStore } });
}

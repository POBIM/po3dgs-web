import type { ProjectReport } from "@po3dgs/web-sdk";
import { useSyncExternalStore } from "react";

export type ReportViewPreset = "iso" | "front" | "top" | "right";

export interface ReportView {
  id: string;
  /** Validated `data:image/(png|jpeg|webp);base64,...` URL so views render offline and export cleanly. */
  dataUrl: string;
  caption: string;
  preset?: ReportViewPreset;
  capturedAt: number;
}

export interface ReportHandlers {
  /** Render the 4 standard preset views (iso, front, top, right) and return them. */
  renderStandardViews?: () => Promise<ReportView[]>;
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
  /** Optional saved project report opened from Projects (takes precedence when no live job is active). */
  savedReport: { name: string; source?: "photos" | "video" | "colmap"; created?: number; report: ProjectReport } | null;
  handlers: ReportHandlers;
}

class ReportStore {
  private snapshot: ReportStoreSnapshot = {
    views: [],
    savedReport: null,
    handlers: {},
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

  setViews(views: ReportView[]): void {
    const valid = views.filter((v) => isValidImageDataUrl(v.dataUrl));
    this.snapshot = { ...this.snapshot, views: valid };
    this.emit();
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

  setSavedReport(savedReport: ReportStoreSnapshot["savedReport"]): void {
    this.snapshot = { ...this.snapshot, savedReport };
    this.emit();
  }

  connectHandlers(patch: Partial<ReportHandlers>): void {
    this.snapshot = { ...this.snapshot, handlers: { ...this.snapshot.handlers, ...patch } };
    this.emit();
  }

  resetHandlers(): void {
    this.snapshot = { ...this.snapshot, handlers: {} };
    this.emit();
  }
}

export const reportStore = new ReportStore();

export function useReportStore(): ReportStoreSnapshot {
  return useSyncExternalStore(reportStore.subscribe, reportStore.getSnapshot, reportStore.getSnapshot);
}

// Dev-only hook on `window.po3dgs` so headless verification can feed views/handlers cleanly.
if (process.env.NODE_ENV !== "production" && typeof globalThis !== "undefined") {
  const g = globalThis as Record<string, unknown>;
  const existing = typeof g.po3dgs === "object" && g.po3dgs !== null ? (g.po3dgs as Record<string, unknown>) : {};
  g.po3dgs = { ...existing, reportStore };
}

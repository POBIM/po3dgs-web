import { useSyncExternalStore } from "react";

export interface ResultModelMeta {
  /** File name shown when a model is opened from disk or saved under a specific file name. */
  fileName?: string;
  /** Size in bytes of the model file, when known. */
  bytes?: number;
}

/**
 * Typed handlers for Result page actions whose engine hooks are wired by the lead.
 * Any action left `undefined` is omitted from the UI — no dead buttons.
 */
export interface ResultHandlers {
  /** Drop nearly transparent splats ("reduce dust") and reload the cleaned model. */
  reduceDust?: () => Promise<void> | void;
  /** Export binary .ply (when omitted, falls back to `studio.exportPly` if a trained model exists). */
  exportPly?: () => Promise<void> | void;
  /** Export compressed .sog. */
  exportSog?: () => Promise<void> | void;
  /** Export compressed .spz (opens in Blender). */
  exportSpz?: () => Promise<void> | void;
  /** Continue training from the current model or checkpoint. */
  continueTraining?: () => Promise<void> | void;
  /** Train again from scratch reusing the existing cameras. */
  retrain?: () => Promise<void> | void;
  /** Open the report page (when omitted, defaults to `studio.navigate("report")`). */
  viewReport?: () => void;
  /** Open a local .ply, .sog, or .spz file from disk into the viewer. */
  openFile?: (file: File) => Promise<void> | void;
  /** Capture the current 3D view as a PNG/JPEG Blob or data URL to keep in the report. */
  captureView?: () => Promise<Blob | string | null>;
  /** Extra model metadata not present on `StudioState.model` (e.g. opened file name or file size). */
  modelMeta?: ResultModelMeta | null;
}

let currentHandlers: ResultHandlers = {};
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function getSnapshot(): ResultHandlers {
  return currentHandlers;
}

/** Connect engine handlers for the Result page (called by the lead once engines are ready). */
export function connectResultHandlers(patch: Partial<ResultHandlers>): void {
  currentHandlers = { ...currentHandlers, ...patch };
  emit();
}

/** Replace all Result page handlers (useful when resetting or switching models). */
export function setResultHandlers(next: ResultHandlers): void {
  currentHandlers = { ...next };
  emit();
}

export function useResultHandlers(): ResultHandlers {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

// Dev-only hook on `window.po3dgs` so tests can inspect/wire Result handlers cleanly.
if (process.env.NODE_ENV !== "production" && typeof globalThis !== "undefined") {
  const g = globalThis as Record<string, unknown>;
  const existing = typeof g.po3dgs === "object" && g.po3dgs !== null ? (g.po3dgs as Record<string, unknown>) : {};
  g.po3dgs = { ...existing, resultHandlers: { connect: connectResultHandlers, set: setResultHandlers } };
}

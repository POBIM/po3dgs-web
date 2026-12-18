import type { Lang } from "../../lib/i18n";

/** Format milliseconds as a compact human duration matching desktop (`14m 32s`, `22s`, `1h 05m`). */
export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0s";
  const totalSec = Math.round(ms / 1000);
  if (totalSec < 60) return `${totalSec}s`;
  const hours = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hours > 0) return `${hours}h ${String(mins).padStart(2, "0")}m`;
  return `${mins}m ${String(secs).padStart(2, "0")}s`;
}

/** Format byte counts cleanly using decimal SI units matching desktop (`297 MB`, `1.42 GB`). */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1000) return `${Math.round(bytes)} B`;
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(bytes < 10_000 ? 1 : 0)} KB`;
  if (bytes < 1_000_000_000) return `${(bytes / 1_000_000).toFixed(bytes < 10_000_000 ? 1 : 0)} MB`;
  return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
}

/** Format large splat counts cleanly (`1.20 M`, `48.5 k`, `850`). */
export function formatSplatsCompact(count: number): string {
  if (!Number.isFinite(count) || count < 0) return "0";
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)} M`;
  if (count >= 100_000) return `${(count / 1_000).toFixed(0)} k`;
  if (count >= 10_000) return `${(count / 1_000).toFixed(1)} k`;
  return Math.round(count).toLocaleString();
}

/** Format a Unix millisecond timestamp in the active language. */
export function formatDateTime(unixMs: number, lang: Lang): string {
  if (!Number.isFinite(unixMs) || unixMs <= 0) return "";
  try {
    return new Intl.DateTimeFormat(lang === "th" ? "th-TH" : "en-GB", {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }).format(new Date(unixMs));
  } catch {
    return new Date(unixMs).toLocaleString();
  }
}

/** Escape arbitrary text (especially filenames and project names) for safe HTML interpolation. */
export function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** Sanitize a string for safe use as a download filename stem. */
export function safeFileStem(name: string, fallback = "po3dgs-report"): string {
  const cleaned = name
    .trim()
    .replace(/[<>:"/\\|?*\u0000-\u001f]+/g, "-")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 80);
  return cleaned || fallback;
}

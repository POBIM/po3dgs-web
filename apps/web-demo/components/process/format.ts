
/** `1h 02m`, `12m 05s`, `45s` — matches PO3DGS desktop `format_duration`. */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s >= 3600) {
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    return `${h}h ${String(m).padStart(2, "0")}m`;
  }
  if (s >= 60) {
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return `${m}m ${String(sec).padStart(2, "0")}s`;
  }
  return `${s}s`;
}

/** Filename without folder or extension, or `#id`. */
export function shortName(file: File | undefined, index: number): string {
  if (!file?.name) return `#${index}`;
  const base = file.name.split(/[\\/]/).pop() ?? file.name;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

/** Format scale values matching desktop `fmt_scale`. */
export function fmtScale(v: number): string {
  if (v < 0.01) return v.toFixed(4);
  if (v < 1.0) return v.toFixed(3);
  return v.toFixed(2);
}

/** Compact splat count: `1.20M` for >= 10,000, exact integer below. */
export function fmtSplatsCompact(n: number): string {
  if (n >= 10_000) return `${(n / 1e6).toFixed(2)}M`;
  return n.toLocaleString();
}

/** Convert HSVA (h, s, v, a in [0, 1]) to CSS `rgba(...)`, matching desktop `Hsva`. */
export function hsvaToCss(h: number, s: number, v: number, a: number): string {
  const h6 = (((h % 1) + 1) % 1) * 6;
  const i = Math.floor(h6);
  const f = h6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r = v;
  let g = t;
  let b = p;
  if (i === 1) {
    r = q;
    g = v;
    b = p;
  } else if (i === 2) {
    r = p;
    g = v;
    b = t;
  } else if (i === 3) {
    r = p;
    g = q;
    b = v;
  } else if (i === 4) {
    r = t;
    g = p;
    b = v;
  } else if (i === 5) {
    r = v;
    g = p;
    b = q;
  }
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${a})`;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Fit an image of size `(srcW, srcH)` centred inside `box`. */
export function fitRect(srcW: number, srcH: number, box: Rect): Rect {
  if (srcW <= 0 || srcH <= 0 || box.w <= 0 || box.h <= 0) {
    return { x: box.x, y: box.y, w: 0, h: 0 };
  }
  const scale = Math.min(box.w / srcW, box.h / srcH);
  const w = srcW * scale;
  const h = srcH * scale;
  return {
    x: box.x + (box.w - w) / 2,
    y: box.y + (box.h - h) / 2,
    w,
    h,
  };
}

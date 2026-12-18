import type { RefinePoint, TrainingPoint } from "@po3dgs/web-sdk";
import { readCssVar } from "../../lib/theme";
import { formatSplatsCompact } from "./format";
import type { CameraMapProjection, TimingBar } from "./report-data";

const FONT_FAMILY = '"Sarabun", ui-sans-serif, system-ui, -apple-system, sans-serif';

interface ChartPalette {
  surface: string;
  surface2: string;
  border: string;
  borderStrong: string;
  text: string;
  muted: string;
  faint: string;
  accent: string;
  teal: string;
}

function readPalette(): ChartPalette {
  return {
    surface: readCssVar("--surface", "#FFFFFF"),
    surface2: readCssVar("--surface-2", "#F4ECE1"),
    border: readCssVar("--border", "#E6DCCE"),
    borderStrong: readCssVar("--border-strong", "#D4C6B2"),
    text: readCssVar("--text", "#221D17"),
    muted: readCssVar("--muted", "#6E6355"),
    faint: readCssVar("--faint", "#948779"),
    accent: readCssVar("--accent", "#F26A21"),
    teal: readCssVar("--teal", "#1FA795"),
  };
}

function setupCanvas(canvas: HTMLCanvasElement, defaultH: number): {
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
} | null {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.round(rect.width || canvas.clientWidth || 360));
  const h = Math.max(140, Math.round(rect.height || canvas.clientHeight || defaultH));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.save();
  ctx.scale(dpr, dpr);
  return { ctx, w, h };
}

function niceStep(range: number, targetTicks: number): number {
  if (!Number.isFinite(range) || range <= 0) return 1;
  const rough = range / Math.max(1, targetTicks);
  const mag = 10 ** Math.floor(Math.log10(rough));
  const norm = rough / mag;
  const mult = norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 5.5 ? 5 : 10;
  return mult * mag;
}

/** Horizontal bar chart of time per pipeline step, matching PO3DGS desktop `report.rs`. */
export function drawTimingChart(
  canvas: HTMLCanvasElement,
  bars: readonly TimingBar[],
  unitMinutes: string,
  unitSeconds: string
): void {
  const setup = setupCanvas(canvas, 210);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const p = readPalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.surface2;
  ctx.fillRect(0, 0, w, h);

  if (bars.length === 0) {
    ctx.restore();
    return;
  }

  const maxMs = Math.max(...bars.map((b) => b.ms), 1000);
  const useMinutes = maxMs >= 90_000;
  const divisor = useMinutes ? 60_000 : 1000;
  const maxVal = maxMs / divisor;

  ctx.font = `12px ${FONT_FAMILY}`;
  let maxLabelW = 72;
  for (const b of bars) {
    const measured = ctx.measureText(b.label).width;
    if (measured > maxLabelW) maxLabelW = measured;
  }
  const padL = Math.min(Math.round(maxLabelW + 18), Math.round(w * 0.42));
  const padR = 18;
  const padT = 14;
  const padB = 34;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  const step = niceStep(maxVal, 4);
  const xMax = Math.max(step, Math.ceil(maxVal / step) * step);

  // Vertical gridlines & X axis ticks
  ctx.strokeStyle = p.border;
  ctx.lineWidth = 1;
  ctx.fillStyle = p.muted;
  ctx.font = `11px ${FONT_FAMILY}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";

  for (let v = 0; v <= xMax + step * 0.001; v += step) {
    const x = padL + (v / xMax) * plotW;
    ctx.beginPath();
    ctx.moveTo(Math.round(x) + 0.5, padT);
    ctx.lineTo(Math.round(x) + 0.5, padT + plotH);
    ctx.stroke();

    const label = Number.isInteger(v) ? String(v) : v.toFixed(1);
    ctx.fillText(label, x, padT + plotH + 5);
  }

  // Axis baseline
  ctx.strokeStyle = p.borderStrong;
  ctx.beginPath();
  ctx.moveTo(padL + 0.5, padT);
  ctx.lineTo(padL + 0.5, padT + plotH);
  ctx.stroke();

  // Unit label
  ctx.fillStyle = p.muted;
  ctx.font = `11.5px ${FONT_FAMILY}`;
  ctx.textAlign = "center";
  ctx.fillText(useMinutes ? unitMinutes : unitSeconds, padL + plotW / 2, h - 14);

  // Horizontal bars
  const rowH = plotH / bars.length;
  const barH = Math.max(10, Math.min(24, rowH * 0.62));

  ctx.font = `12px ${FONT_FAMILY}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const cy = padT + rowH * (i + 0.5);
    const val = b.ms / divisor;
    const bw = Math.max(b.ms > 0 ? 3 : 0, (val / xMax) * plotW);

    // Truncate long label gracefully to fit padL
    let label = b.label;
    const avail = padL - 12;
    if (ctx.measureText(label).width > avail) {
      while (label.length > 3 && ctx.measureText(`${label}…`).width > avail) {
        label = label.slice(0, -1);
      }
      label = `${label}…`;
    }
    ctx.fillStyle = p.text;
    ctx.fillText(label, padL - 8, cy);

    if (bw > 0) {
      const bx = padL + 1;
      const by = cy - barH / 2;
      const r = Math.min(4, barH / 2, bw / 2);
      ctx.fillStyle = b.tone === "teal" ? p.teal : p.accent;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + bw - r, by);
      ctx.quadraticCurveTo(bx + bw, by, bx + bw, by + r);
      ctx.lineTo(bx + bw, by + barH - r);
      ctx.quadraticCurveTo(bx + bw, by + barH, bx + bw - r, by + barH);
      ctx.lineTo(bx, by + barH);
      ctx.closePath();
      ctx.fill();
    }
  }

  ctx.restore();
}

/** Top-down camera coverage map with sparse 3D points and trajectory, matching PO3DGS desktop. */
export function drawCameraMap(
  canvas: HTMLCanvasElement,
  projection: CameraMapProjection | null,
  emptyText: string
): void {
  const setup = setupCanvas(canvas, 244);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const p = readPalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.surface2;
  ctx.fillRect(0, 0, w, h);

  if (!projection) {
    ctx.fillStyle = p.muted;
    ctx.font = `12.5px ${FONT_FAMILY}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyText, w / 2, h / 2);
    ctx.restore();
    return;
  }

  const pad = 18;
  const plotW = Math.max(40, w - pad * 2);
  const plotH = Math.max(40, h - pad * 2);

  const dataW = projection.maxX - projection.minX;
  const dataH = projection.maxY - projection.minY;
  const scale = Math.min(plotW / dataW, plotH / dataH) * 0.9;
  const midX = (projection.minX + projection.maxX) / 2;
  const midY = (projection.minY + projection.maxY) / 2;

  const toX = (x: number) => w / 2 + (x - midX) * scale;
  const toY = (y: number) => h / 2 - (y - midY) * scale;

  // Fine square grid matching desktop Plot
  const worldSpan = Math.max(plotW / scale, plotH / scale);
  const gridStep = niceStep(worldSpan, 8);
  const startX = Math.floor((midX - w / (2 * scale)) / gridStep) * gridStep;
  const endX = midX + w / (2 * scale);
  const startY = Math.floor((midY - h / (2 * scale)) / gridStep) * gridStep;
  const endY = midY + h / (2 * scale);

  ctx.strokeStyle = p.border;
  ctx.lineWidth = 1;
  for (let gx = startX; gx <= endX; gx += gridStep) {
    const sx = Math.round(toX(gx)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, h);
    ctx.stroke();
  }
  for (let gy = startY; gy <= endY; gy += gridStep) {
    const sy = Math.round(toY(gy)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, sy);
    ctx.lineTo(w, sy);
    ctx.stroke();
  }

  // Origin crosshairs when visible inside frame
  const ox = toX(0);
  const oy = toY(0);
  ctx.strokeStyle = p.borderStrong;
  ctx.lineWidth = 1.25;
  if (ox >= 0 && ox <= w) {
    ctx.beginPath();
    ctx.moveTo(Math.round(ox) + 0.5, 0);
    ctx.lineTo(Math.round(ox) + 0.5, h);
    ctx.stroke();
  }
  if (oy >= 0 && oy <= h) {
    ctx.beginPath();
    ctx.moveTo(0, Math.round(oy) + 0.5);
    ctx.lineTo(w, Math.round(oy) + 0.5);
    ctx.stroke();
  }

  // Sparse 3D points (scene footprint)
  if (projection.points.length > 0) {
    ctx.globalAlpha = 0.55;
    for (const pt of projection.points) {
      const sx = toX(pt.x);
      const sy = toY(pt.y);
      if (sx < -2 || sx > w + 2 || sy < -2 || sy > h + 2) continue;
      ctx.fillStyle = `rgb(${pt.r},${pt.g},${pt.b})`;
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }
    ctx.globalAlpha = 1;
  }

  // Subtle trajectory connecting cameras in order
  if (projection.cameras.length > 1) {
    ctx.strokeStyle = p.accent;
    ctx.globalAlpha = 0.32;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(toX(projection.cameras[0].x), toY(projection.cameras[0].y));
    for (let i = 1; i < projection.cameras.length; i++) {
      ctx.lineTo(toX(projection.cameras[i].x), toY(projection.cameras[i].y));
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // Camera positions + viewing direction ticks
  const radius = projection.cameras.length > 120 ? 2.6 : 3.2;
  for (const cam of projection.cameras) {
    const sx = toX(cam.x);
    const sy = toY(cam.y);

    if (cam.dx !== undefined && cam.dy !== undefined && projection.cameras.length <= 160) {
      ctx.strokeStyle = p.accent;
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + cam.dx * 7, sy - cam.dy * 7);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    ctx.fillStyle = p.accent;
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

export interface QualityChartLabels {
  stepAxis: string;
  psnrLegend: string;
  lossLegend: string;
  splatsLegend: (peakText: string) => string;
}

/** Dual-series quality during training chart (PSNR or Loss in teal + Splats in accent). */
export function drawQualityChart(
  canvas: HTMLCanvasElement,
  training: readonly TrainingPoint[],
  refines: readonly RefinePoint[],
  labels: QualityChartLabels
): void {
  const setup = setupCanvas(canvas, 230);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const p = readPalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.surface2;
  ctx.fillRect(0, 0, w, h);

  if (training.length < 2) {
    ctx.restore();
    return;
  }

  const psnrPoints = training.filter((pt): pt is TrainingPoint & { psnr: number } => pt.psnr !== null && Number.isFinite(pt.psnr));
  const usePsnr = psnrPoints.length >= 2;
  const primaryPoints = usePsnr
    ? psnrPoints.map((pt) => ({ step: pt.step, val: pt.psnr }))
    : training
        .filter((pt): pt is TrainingPoint & { loss: number } => pt.loss !== null && Number.isFinite(pt.loss))
        .map((pt) => ({ step: pt.step, val: pt.loss }));

  const maxSplats = training.reduce((acc, pt) => Math.max(acc, pt.splats), 0);
  const showSplats = maxSplats > 0;

  const padL = 48;
  const padR = showSplats ? 54 : 18;
  const padT = 16;
  const padB = 34;
  const plotW = Math.max(60, w - padL - padR);
  const plotH = Math.max(50, h - padT - padB);

  const xMin = training[0].step;
  const xMax = Math.max(training[training.length - 1].step, xMin + 1);
  const xSpan = xMax - xMin;
  const toX = (step: number) => padL + ((step - xMin) / xSpan) * plotW;

  let yMin = usePsnr ? 10 : 0;
  let yMax = usePsnr ? 35 : 0.1;
  if (primaryPoints.length > 0) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const pt of primaryPoints) {
      if (pt.val < lo) lo = pt.val;
      if (pt.val > hi) hi = pt.val;
    }
    const margin = Math.max((hi - lo) * 0.1, usePsnr ? 1 : 1e-4);
    if (usePsnr) {
      yMin = Math.floor(Math.min(18, lo - margin) / 5) * 5;
      yMax = Math.ceil(Math.max(32, hi + margin) / 5) * 5;
    } else {
      yMin = Math.max(0, lo - margin * 0.5);
      yMax = hi + margin;
    }
  }
  const ySpan = Math.max(yMax - yMin, 1e-4);
  const toY = (val: number) => padT + plotH - ((val - yMin) / ySpan) * plotH;
  const toSplatY = (splats: number) => padT + plotH - (splats / Math.max(1, maxSplats)) * plotH * 0.92;

  // Gridlines
  ctx.strokeStyle = p.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${FONT_FAMILY}`;

  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const y = padT + frac * plotH;
    const val = yMax - frac * ySpan;
    ctx.beginPath();
    ctx.moveTo(padL, Math.round(y) + 0.5);
    ctx.lineTo(w - padR, Math.round(y) + 0.5);
    ctx.stroke();

    ctx.fillStyle = p.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(usePsnr ? `${val.toFixed(0)}` : val < 0.01 ? val.toFixed(4) : val.toFixed(3), padL - 7, y);

    if (showSplats) {
      const spVal = ((1 - frac) / 0.92) * maxSplats;
      if (spVal <= maxSplats * 1.05) {
        ctx.fillStyle = p.faint;
        ctx.textAlign = "left";
        ctx.fillText(formatSplatsCompact(Math.max(0, spVal)), w - padR + 7, y);
      }
    }
  }

  // Vertical X gridlines
  const xStep = niceStep(xSpan, 5);
  const firstTick = Math.ceil(xMin / xStep) * xStep;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let xv = firstTick; xv <= xMax; xv += xStep) {
    const sx = toX(xv);
    ctx.strokeStyle = p.border;
    ctx.beginPath();
    ctx.moveTo(Math.round(sx) + 0.5, padT);
    ctx.lineTo(Math.round(sx) + 0.5, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = p.muted;
    ctx.fillText(xv.toLocaleString(), sx, padT + plotH + 5);
  }

  // X axis label
  ctx.fillStyle = p.muted;
  ctx.font = `11.5px ${FONT_FAMILY}`;
  ctx.fillText(labels.stepAxis, padL + plotW / 2, h - 14);

  // Subtle refinement ticks along bottom edge
  if (refines.length > 0) {
    ctx.strokeStyle = p.borderStrong;
    ctx.lineWidth = 1;
    for (const r of refines) {
      const sx = toX(r.step);
      if (sx < padL || sx > w - padR) continue;
      ctx.beginPath();
      ctx.moveTo(sx, padT + plotH - 5);
      ctx.lineTo(sx, padT + plotH);
      ctx.stroke();
    }
  }

  // Splats line (accent orange, matching desktop)
  if (showSplats) {
    ctx.strokeStyle = p.accent;
    ctx.lineWidth = 1.75;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let started = false;
    for (const pt of training) {
      if (pt.splats <= 0) continue;
      const sx = toX(pt.step);
      const sy = toSplatY(pt.splats);
      if (!started) {
        ctx.moveTo(sx, sy);
        started = true;
      } else {
        ctx.lineTo(sx, sy);
      }
    }
    ctx.stroke();
  }

  // Primary line: PSNR or Loss (teal, matching desktop)
  if (primaryPoints.length >= 2) {
    ctx.strokeStyle = p.teal;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(toX(primaryPoints[0].step), toY(primaryPoints[0].val));
    for (let i = 1; i < primaryPoints.length; i++) {
      ctx.lineTo(toX(primaryPoints[i].step), toY(primaryPoints[i].val));
    }
    ctx.stroke();
  }

  // Bottom-right legend pill (matching desktop egui_plot::Corner::RightBottom)
  const legendItems: Array<{ color: string; text: string }> = [];
  if (primaryPoints.length >= 2) {
    legendItems.push({ color: p.teal, text: usePsnr ? labels.psnrLegend : labels.lossLegend });
  }
  if (showSplats) {
    legendItems.push({ color: p.accent, text: labels.splatsLegend(formatSplatsCompact(maxSplats)) });
  }

  if (legendItems.length > 0) {
    ctx.font = `11.5px ${FONT_FAMILY}`;
    const lineH = 17;
    let boxW = 0;
    for (const item of legendItems) {
      boxW = Math.max(boxW, ctx.measureText(item.text).width + 26);
    }
    const boxH = legendItems.length * lineH + 10;
    const clampedW = Math.min(boxW, Math.max(110, plotW - 12));
    const bx = Math.max(padL + 6, w - padR - clampedW - 8);
    const by = padT + plotH - boxH - 8;

    ctx.fillStyle = p.surface;
    ctx.globalAlpha = 0.92;
    ctx.strokeStyle = p.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, clampedW, boxH, 7);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (let i = 0; i < legendItems.length; i++) {
      const item = legendItems[i];
      const ly = by + 13 + i * lineH;
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(bx + 8, ly);
      ctx.lineTo(bx + 20, ly);
      ctx.stroke();

      ctx.fillStyle = p.text;
      let text = item.text;
      const maxTextW = clampedW - 31;
      if (ctx.measureText(text).width > maxTextW) {
        while (text.length > 3 && ctx.measureText(`${text}…`).width > maxTextW) {
          text = text.slice(0, -1);
        }
        text = `${text}…`;
      }
      ctx.fillText(text, bx + 25, ly);
    }
  }

  ctx.restore();
}

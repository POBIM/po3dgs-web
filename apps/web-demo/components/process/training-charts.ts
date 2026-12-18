import type { RefinePoint, TrainingPoint } from "@po3dgs/web-sdk";
import { readCssVar } from "../../lib/theme";

const FONT_FAMILY = '"Sarabun", ui-sans-serif, system-ui, sans-serif';

interface ThemeColors {
  surface: string;
  surface2: string;
  border: string;
  text: string;
  muted: string;
  faint: string;
  accent: string;
  teal: string;
  warn: string;
}

function readTheme(): ThemeColors {
  return {
    surface: readCssVar("--surface", "#FFFFFF"),
    surface2: readCssVar("--surface-2", "#F4ECE1"),
    border: readCssVar("--border", "#E6DCCE"),
    text: readCssVar("--text", "#221D17"),
    muted: readCssVar("--muted", "#6E6355"),
    faint: readCssVar("--faint", "#948779"),
    accent: readCssVar("--accent", "#F26A21"),
    teal: readCssVar("--teal", "#1FA795"),
    warn: readCssVar("--warn", "#C7860A"),
  };
}

function setupCanvas(canvas: HTMLCanvasElement, minH: number): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(180, Math.round(rect.width || canvas.clientWidth || 320));
  const h = Math.max(minH, Math.round(rect.height || canvas.clientHeight || minH));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxW = Math.round(w * dpr);
  const pxH = Math.round(h * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function niceStep(span: number, targetTicks: number): number {
  if (span <= 0) return 1;
  const rough = span / Math.max(1, targetTicks);
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const norm = rough / mag;
  if (norm <= 1.5) return mag;
  if (norm <= 3) return 2 * mag;
  if (norm <= 7) return 5 * mag;
  return 10 * mag;
}

export interface TrainingChartOptions {
  points: readonly TrainingPoint[];
  totalSteps: number;
  maxSplats: number;
  plateauStep: number | null;
  labels: {
    xAxis: string;
    psnr: string;
    splats: string;
    saturated: string;
    empty: string;
  };
}

/**
 * Dual-series HiDPI canvas chart matching PO3DGS desktop `training_chart`:
 * PSNR (dB) in teal + normalized splat count in orange + dashed amber saturation line.
 */
export function drawTrainingChart(canvas: HTMLCanvasElement, opts: TrainingChartOptions): void {
  const setup = setupCanvas(canvas, 128);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const c = readTheme();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = c.surface;
  ctx.fillRect(0, 0, w, h);

  if (opts.points.length === 0) {
    ctx.fillStyle = c.muted;
    ctx.font = `12.5px ${FONT_FAMILY}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(opts.labels.empty, w / 2, h / 2);
    return;
  }

  const padL = 34;
  const padR = 10;
  const padT = 8;
  const padB = 34;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  const lastStep = opts.points[opts.points.length - 1].step;
  const xMin = 0;
  const xMax = Math.max(opts.totalSteps, lastStep, 100);

  let yMin = 10;
  let yMax = 35;
  for (const p of opts.points) {
    if (p.psnr !== null && Number.isFinite(p.psnr)) {
      if (p.psnr < yMin) yMin = Math.floor(p.psnr / 5) * 5;
      if (p.psnr > yMax) yMax = Math.ceil(p.psnr / 5) * 5;
    }
  }
  const ySpan = Math.max(5, yMax - yMin);
  const maxSplats = Math.max(1, opts.maxSplats);

  const toX = (step: number) => padL + ((step - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const toY = (val: number) => padT + plotH - ((val - yMin) / ySpan) * plotH;

  // Grid & axes
  ctx.strokeStyle = c.border;
  ctx.lineWidth = 1;
  ctx.fillStyle = c.faint;
  ctx.font = `11px ${FONT_FAMILY}`;

  // Horizontal grid lines (every 10 dB or 5 dB)
  const yTickStep = ySpan > 30 ? 10 : ySpan > 15 ? 10 : 5;
  const yStart = Math.ceil(yMin / yTickStep) * yTickStep;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let v = yStart; v <= yMax; v += yTickStep) {
    const y = Math.round(toY(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(String(v), padL - 6, y);
  }

  // Vertical grid lines
  const xTickStep = niceStep(xMax, Math.max(2, Math.floor(plotW / 120)));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let s = 0; s <= xMax; s += xTickStep) {
    const x = Math.round(toX(s)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.textAlign = s === 0 ? "left" : x > w - padR - 22 ? "right" : "center";
    ctx.fillText(String(s), x, padT + plotH + 4);
  }

  // Plot frame border
  ctx.strokeStyle = c.border;
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

  // X-axis label
  ctx.fillStyle = c.muted;
  ctx.font = `11.5px ${FONT_FAMILY}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(opts.labels.xAxis, padL + plotW / 2, h - 2);

  // Clip plot area
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  // Saturation dashed vertical line (amber)
  if (opts.plateauStep !== null) {
    const sx = Math.round(toX(opts.plateauStep)) + 0.5;
    ctx.save();
    ctx.strokeStyle = c.warn;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Splat count line (mapped: 0 at 10 dB, maxSplats at 35 dB — matches desktop process.rs:699)
  ctx.beginPath();
  let startedSplats = false;
  for (const p of opts.points) {
    const yVal = 10 + 25 * (p.splats / maxSplats);
    const x = toX(p.step);
    const y = toY(yVal);
    if (!startedSplats) {
      ctx.moveTo(x, y);
      startedSplats = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  if (startedSplats) {
    ctx.strokeStyle = c.accent;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  // PSNR line (teal)
  ctx.beginPath();
  let startedPsnr = false;
  for (const p of opts.points) {
    if (p.psnr === null || !Number.isFinite(p.psnr)) continue;
    const x = toX(p.step);
    const y = toY(p.psnr);
    if (!startedPsnr) {
      ctx.moveTo(x, y);
      startedPsnr = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  if (startedPsnr) {
    ctx.strokeStyle = c.teal;
    ctx.lineWidth = 1.9;
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  ctx.restore();

  // Right-bottom legend card (matching 04-Process-En.png)
  const items: Array<{ label: string; color: string }> = [
    { label: opts.labels.splats, color: c.accent },
  ];
  if (opts.plateauStep !== null) {
    items.push({ label: opts.labels.saturated, color: c.warn });
  }
  if (startedPsnr) {
    items.push({ label: opts.labels.psnr, color: c.teal });
  }

  ctx.font = `11px ${FONT_FAMILY}`;
  let legW = 0;
  for (const item of items) {
    legW = Math.max(legW, ctx.measureText(item.label).width);
  }
  const boxW = Math.min(plotW - 12, legW + 28);
  const lineH = 16;
  const boxH = items.length * lineH + 10;
  const bx = padL + plotW - boxW - 6;
  const by = padT + plotH - boxH - 6;

  ctx.save();
  ctx.globalAlpha = 0.88;
  ctx.fillStyle = c.surface;
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 6);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = c.border;
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  items.forEach((item, idx) => {
    const cy = by + 5 + idx * lineH + lineH / 2;
    ctx.fillStyle = c.text;
    ctx.fillText(item.label, bx + boxW - 18, cy, boxW - 24);
    ctx.fillStyle = item.color;
    ctx.beginPath();
    ctx.arc(bx + boxW - 9, cy, 3.5, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}

export interface RefineChartOptions {
  refines: readonly RefinePoint[];
  totalSteps: number;
  plateauStep: number | null;
  labels: {
    yAxis: string;
    added: string;
    pruned: string;
    empty: string;
  };
}

/**
 * Diverging bar chart matching PO3DGS desktop `refine_chart`:
 * positive orange bars (split/added, thousands) above 0, negative teal bars (pruned, thousands) below 0.
 */
export function drawRefineChart(canvas: HTMLCanvasElement, opts: RefineChartOptions): void {
  const setup = setupCanvas(canvas, 114);
  if (!setup) return;
  const { ctx, w, h } = setup;
  const c = readTheme();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = c.surface;
  ctx.fillRect(0, 0, w, h);

  if (opts.refines.length === 0) {
    ctx.fillStyle = c.muted;
    ctx.font = `12.5px ${FONT_FAMILY}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(opts.labels.empty, w / 2, h / 2);
    return;
  }

  const padL = 44;
  const padR = 10;
  const padT = 8;
  const padB = 20;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  const lastStep = opts.refines[opts.refines.length - 1].step;
  const xMin = 0;
  const xMax = Math.max(opts.totalSteps, lastStep, 100);

  let maxUp = 1;
  let maxDown = 1;
  for (const r of opts.refines) {
    const up = r.added / 1000;
    const down = r.pruned / 1000;
    if (up > maxUp) maxUp = up;
    if (down > maxDown) maxDown = down;
  }
  const yTop = maxUp * 1.15;
  const yBot = -maxDown * 1.15;
  const ySpan = Math.max(0.5, yTop - yBot);

  const toX = (step: number) => padL + ((step - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const toY = (val: number) => padT + plotH - ((val - yBot) / ySpan) * plotH;
  const zeroY = Math.round(toY(0)) + 0.5;

  // Grid lines
  ctx.strokeStyle = c.border;
  ctx.lineWidth = 1;
  ctx.fillStyle = c.faint;
  ctx.font = `10.5px ${FONT_FAMILY}`;

  const yTickStep = niceStep(ySpan, 3);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const minTick = Math.ceil(yBot / yTickStep) * yTickStep;
  for (let v = minTick; v <= yTop; v += yTickStep) {
    const val = Math.abs(v) < 1e-6 ? 0 : v;
    const y = Math.round(toY(val)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(Math.abs(val) < 1 && val !== 0 ? val.toFixed(1) : String(Math.round(val)), padL - 5, y);
  }

  const xTickStep = niceStep(xMax, Math.max(2, Math.floor(plotW / 140)));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let s = 0; s <= xMax; s += xTickStep) {
    const x = Math.round(toX(s)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.textAlign = s === 0 ? "left" : x > w - padR - 22 ? "right" : "center";
    ctx.fillText(String(s), x, padT + plotH + 4);
  }

  // Rotated Y-axis label
  ctx.save();
  ctx.fillStyle = c.muted;
  ctx.font = `10.5px ${FONT_FAMILY}`;
  ctx.translate(11, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(opts.labels.yAxis, 0, 0);
  ctx.restore();

  // Clip plot area
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  // Zero axis line
  ctx.strokeStyle = c.muted;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(padL + plotW, zeroY);
  ctx.stroke();

  // Saturation vertical line
  if (opts.plateauStep !== null) {
    const sx = Math.round(toX(opts.plateauStep)) + 0.5;
    ctx.save();
    ctx.strokeStyle = c.warn;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Compute bar width cleanly so bars never merge or disappear
  let minDx = plotW / Math.max(12, opts.refines.length * 1.4);
  if (opts.refines.length >= 2) {
    const avgDx = (toX(opts.refines[opts.refines.length - 1].step) - toX(opts.refines[0].step)) / (opts.refines.length - 1);
    if (avgDx > 0) minDx = Math.min(minDx, avgDx * 0.72);
  }
  const barW = Math.max(2, Math.min(10, minDx));

  // Draw bars
  for (const r of opts.refines) {
    const cx = toX(r.step);
    const x = cx - barW / 2;
    if (r.added > 0) {
      const topY = toY(r.added / 1000);
      const bh = Math.max(1, zeroY - topY);
      ctx.fillStyle = c.accent;
      ctx.fillRect(x, topY, barW, bh);
    }
    if (r.pruned > 0) {
      const botY = toY(-r.pruned / 1000);
      const bh = Math.max(1, botY - zeroY);
      ctx.fillStyle = c.teal;
      ctx.fillRect(x, zeroY, barW, bh);
    }
  }

  ctx.restore();

  // Plot border
  ctx.strokeStyle = c.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);
}

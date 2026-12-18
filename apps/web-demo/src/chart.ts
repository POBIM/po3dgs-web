import { readCssVar } from "./theme.js";

export interface LossPoint {
  step: number;
  loss: number;
}

/**
 * Hand-drawn HiDPI canvas line chart in PO3DGS teal (#1FA795) for live training loss.
 */
export function drawLossChart(
  canvas: HTMLCanvasElement,
  points: readonly LossPoint[],
  emptyText: string
): void {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(200, Math.round(rect.width || canvas.clientWidth || 320));
  const cssH = Math.max(120, Math.round(rect.height || canvas.clientHeight || 156));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);

  const surface2 = readCssVar("--surface-2", "#F4ECE1");
  const border = readCssVar("--border", "#E6DCCE");
  const muted = readCssVar("--muted", "#6E6355");
  const faint = readCssVar("--faint", "#948779");
  const teal = readCssVar("--teal", "#1FA795");

  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = surface2;
  ctx.fillRect(0, 0, cssW, cssH);

  if (points.length < 2) {
    ctx.fillStyle = muted;
    ctx.font = '12.5px "Sarabun", ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyText, cssW / 2, cssH / 2);
    ctx.restore();
    return;
  }

  const padL = 46;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  const plotW = Math.max(20, cssW - padL - padR);
  const plotH = Math.max(20, cssH - padT - padB);

  let minL = Infinity;
  let maxL = -Infinity;
  for (const p of points) {
    if (p.loss < minL) minL = p.loss;
    if (p.loss > maxL) maxL = p.loss;
  }
  const margin = Math.max((maxL - minL) * 0.1, 1e-4);
  const yMin = Math.max(0, minL - margin * 0.5);
  const yMax = maxL + margin;
  const ySpan = Math.max(yMax - yMin, 1e-4);

  const xMin = points[0].step;
  const xMax = Math.max(points[points.length - 1].step, xMin + 1);
  const xSpan = xMax - xMin;

  const toX = (step: number) => padL + ((step - xMin) / xSpan) * plotW;
  const toY = (loss: number) => padT + plotH - ((loss - yMin) / ySpan) * plotH;

  // Horizontal gridlines & Y ticks
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.fillStyle = faint;
  ctx.font = '11px "Sarabun", ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  const yTicks = 3;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const val = yMin + (1 - frac) * ySpan;
    const y = padT + frac * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, Math.round(y) + 0.5);
    ctx.lineTo(cssW - padR, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.fillText(val < 0.01 ? val.toFixed(4) : val.toFixed(3), padL - 6, y);
  }

  // X ticks (start, mid, end)
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const xLabels = [
    { step: xMin, align: "left" as CanvasTextAlign, x: padL },
    { step: Math.round((xMin + xMax) / 2), align: "center" as CanvasTextAlign, x: padL + plotW / 2 },
    { step: xMax, align: "right" as CanvasTextAlign, x: cssW - padR },
  ];
  for (const tick of xLabels) {
    ctx.textAlign = tick.align;
    ctx.fillText(String(tick.step), tick.x, padT + plotH + 6);
  }

  // Subtle teal gradient area fill under curve
  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, "rgba(31, 167, 149, 0.24)");
  grad.addColorStop(1, "rgba(31, 167, 149, 0.01)");

  ctx.beginPath();
  ctx.moveTo(toX(points[0].step), toY(points[0].loss));
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(toX(points[i].step), toY(points[i].loss));
  }
  ctx.lineTo(toX(points[points.length - 1].step), padT + plotH);
  ctx.lineTo(toX(points[0].step), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Crisp teal stroke
  ctx.beginPath();
  ctx.moveTo(toX(points[0].step), toY(points[0].loss));
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(toX(points[i].step), toY(points[i].loss));
  }
  ctx.strokeStyle = teal;
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.stroke();

  // Latest point indicator dot
  const last = points[points.length - 1];
  const lx = toX(last.step);
  const ly = toY(last.loss);
  ctx.beginPath();
  ctx.arc(lx, ly, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = teal;
  ctx.fill();

  ctx.restore();
}

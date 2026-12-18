import type { Lang } from "../../lib/i18n";
import type { Translate } from "../../lib/use-studio";
import { escapeHtml, formatDateTime, formatDuration, formatSplatsCompact, safeFileStem } from "./format";
import type { CameraMapProjection, PreparedReport, TimingBar } from "./report-data";
import { isValidImageDataUrl, type ReportView } from "./report-views";

function buildTimingSvg(bars: readonly TimingBar[], unitMinutes: string, unitSeconds: string): string {
  if (bars.length === 0) return "";
  const width = 560;
  const rowH = 30;
  const padL = 148;
  const padR = 24;
  const padT = 14;
  const padB = 34;
  const plotH = Math.max(90, bars.length * rowH);
  const height = padT + plotH + padB;
  const plotW = width - padL - padR;

  const maxMs = Math.max(...bars.map((b) => b.ms), 1000);
  const useMinutes = maxMs >= 90_000;
  const divisor = useMinutes ? 60_000 : 1000;
  const maxVal = maxMs / divisor;
  const ticks = 4;
  const rough = maxVal / ticks;
  const mag = 10 ** Math.floor(Math.log10(Math.max(rough, 1e-6)));
  const norm = rough / mag;
  const step = (norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 5.5 ? 5 : 10) * mag;
  const xMax = Math.max(step, Math.ceil(maxVal / step) * step);

  const lines: string[] = [];
  for (let v = 0; v <= xMax + step * 0.001; v += step) {
    const x = padL + (v / xMax) * plotW;
    const lbl = Number.isInteger(v) ? String(v) : v.toFixed(1);
    lines.push(
      `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#E6DCCE" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle" fill="#6E6355" font-size="11">${escapeHtml(lbl)}</text>`
    );
  }

  const barEls: string[] = [];
  const slotH = plotH / bars.length;
  const barH = Math.max(12, Math.min(22, slotH * 0.62));
  bars.forEach((b, i) => {
    const cy = padT + slotH * (i + 0.5);
    const bw = Math.max(b.ms > 0 ? 3 : 0, (b.ms / divisor / xMax) * plotW);
    const fill = b.tone === "teal" ? "#1FA795" : "#F26A21";
    barEls.push(
      `<text x="${padL - 8}" y="${(cy + 4).toFixed(1)}" text-anchor="end" fill="#221D17" font-size="12">${escapeHtml(b.label)}</text>`
    );
    if (bw > 0) {
      barEls.push(
        `<rect x="${padL}" y="${(cy - barH / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}" rx="3" fill="${fill}"/>`
      );
    }
  });

  return `<svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="${escapeHtml(useMinutes ? unitMinutes : unitSeconds)}" xmlns="http://www.w3.org/2000/svg" style="display:block;background:#F4ECE1;border:1px solid #E6DCCE;border-radius:10px">
    ${lines.join("")}
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#D4C6B2" stroke-width="1.2"/>
    ${barEls.join("")}
    <text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 6}" text-anchor="middle" fill="#6E6355" font-size="11.5">${escapeHtml(useMinutes ? unitMinutes : unitSeconds)}</text>
  </svg>`;
}

function buildCameraMapSvg(projection: CameraMapProjection, ariaLabel: string): string {
  const width = 560;
  const height = 260;
  const pad = 20;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;
  const dataW = projection.maxX - projection.minX;
  const dataH = projection.maxY - projection.minY;
  const scale = Math.min(plotW / dataW, plotH / dataH) * 0.9;
  const midX = (projection.minX + projection.maxX) / 2;
  const midY = (projection.minY + projection.maxY) / 2;
  const toX = (x: number) => width / 2 + (x - midX) * scale;
  const toY = (y: number) => height / 2 - (y - midY) * scale;

  const gridLines: string[] = [];
  const stepPx = 32;
  for (let x = stepPx; x < width; x += stepPx) {
    gridLines.push(`<line x1="${x}" y1="0" x2="${x}" y2="${height}" stroke="#E6DCCE" stroke-width="1"/>`);
  }
  for (let y = stepPx; y < height; y += stepPx) {
    gridLines.push(`<line x1="0" y1="${y}" x2="${width}" y2="${y}" stroke="#E6DCCE" stroke-width="1"/>`);
  }

  const ox = toX(0);
  const oy = toY(0);
  const axes: string[] = [];
  if (ox >= 0 && ox <= width) {
    axes.push(`<line x1="${ox.toFixed(1)}" y1="0" x2="${ox.toFixed(1)}" y2="${height}" stroke="#D4C6B2" stroke-width="1.2"/>`);
  }
  if (oy >= 0 && oy <= height) {
    axes.push(`<line x1="0" y1="${oy.toFixed(1)}" x2="${width}" y2="${oy.toFixed(1)}" stroke="#D4C6B2" stroke-width="1.2"/>`);
  }

  // Subsample points for compact SVG file size (max ~2,000 points).
  const ptStride = Math.max(1, Math.ceil(projection.points.length / 2000));
  const ptEls: string[] = [];
  for (let i = 0; i < projection.points.length; i += ptStride) {
    const pt = projection.points[i];
    const sx = toX(pt.x);
    const sy = toY(pt.y);
    if (sx < 0 || sx > width || sy < 0 || sy > height) continue;
    ptEls.push(
      `<rect x="${(sx - 1).toFixed(1)}" y="${(sy - 1).toFixed(1)}" width="2" height="2" fill="rgb(${pt.r},${pt.g},${pt.b})" fill-opacity="0.5"/>`
    );
  }

  const pathCoords = projection.cameras.map((c) => `${toX(c.x).toFixed(1)},${toY(c.y).toFixed(1)}`).join(" ");
  const poly =
    projection.cameras.length > 1
      ? `<polyline fill="none" stroke="#F26A21" stroke-opacity="0.35" stroke-width="1.2" points="${pathCoords}"/>`
      : "";

  const r = projection.cameras.length > 120 ? 2.6 : 3.2;
  const camEls = projection.cameras
    .map((c) => `<circle cx="${toX(c.x).toFixed(1)}" cy="${toY(c.y).toFixed(1)}" r="${r}" fill="#F26A21"/>`)
    .join("");

  return `<svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="${escapeHtml(ariaLabel)}" xmlns="http://www.w3.org/2000/svg" style="display:block;background:#F4ECE1;border:1px solid #E6DCCE;border-radius:10px">
    ${gridLines.join("")}
    ${axes.join("")}
    ${ptEls.join("")}
    ${poly}
    ${camEls}
  </svg>`;
}

function buildQualitySvg(report: PreparedReport, t: Translate): string {
  const training = report.training;
  if (training.length < 2) return "";

  const width = 920;
  const height = 240;
  const padL = 50;
  const padR = 58;
  const padT = 16;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const psnrPts = training.filter((p): p is (typeof training)[number] & { psnr: number } => p.psnr !== null && Number.isFinite(p.psnr));
  const usePsnr = psnrPts.length >= 2;
  const primary = usePsnr
    ? psnrPts.map((p) => ({ step: p.step, val: p.psnr }))
    : training
        .filter((p): p is (typeof training)[number] & { loss: number } => p.loss !== null && Number.isFinite(p.loss))
        .map((p) => ({ step: p.step, val: p.loss }));

  const maxSplats = training.reduce((m, p) => Math.max(m, p.splats), 0);
  const xMin = training[0].step;
  const xMax = Math.max(training[training.length - 1].step, xMin + 1);
  const toX = (s: number) => padL + ((s - xMin) / (xMax - xMin)) * plotW;

  let yMin = usePsnr ? 15 : 0;
  let yMax = usePsnr ? 35 : 0.1;
  if (primary.length > 0) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const pt of primary) {
      if (pt.val < lo) lo = pt.val;
      if (pt.val > hi) hi = pt.val;
    }
    const margin = Math.max((hi - lo) * 0.1, usePsnr ? 1 : 1e-4);
    yMin = usePsnr ? Math.floor(Math.min(18, lo - margin) / 5) * 5 : Math.max(0, lo - margin * 0.5);
    yMax = usePsnr ? Math.ceil(Math.max(32, hi + margin) / 5) * 5 : hi + margin;
  }
  const ySpan = Math.max(yMax - yMin, 1e-4);
  const toY = (v: number) => padT + plotH - ((v - yMin) / ySpan) * plotH;
  const toSplatY = (s: number) => padT + plotH - (s / Math.max(1, maxSplats)) * plotH * 0.92;

  const grid: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + frac * plotH;
    const val = yMax - frac * ySpan;
    grid.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#E6DCCE" stroke-width="1"/>`);
    const leftText = usePsnr ? val.toFixed(0) : val < 0.01 ? val.toFixed(4) : val.toFixed(3);
    grid.push(`<text x="${padL - 7}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#6E6355" font-size="11">${escapeHtml(leftText)}</text>`);
    if (maxSplats > 0) {
      const spVal = ((1 - frac) / 0.92) * maxSplats;
      if (spVal <= maxSplats * 1.05) {
        grid.push(
          `<text x="${width - padR + 7}" y="${(y + 4).toFixed(1)}" text-anchor="start" fill="#948779" font-size="11">${escapeHtml(formatSplatsCompact(Math.max(0, spVal)))}</text>`
        );
      }
    }
  }

  for (let i = 0; i <= 4; i++) {
    const stepVal = Math.round(xMin + ((xMax - xMin) * i) / 4);
    const x = toX(stepVal);
    grid.push(`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#E6DCCE" stroke-width="1"/>`);
    grid.push(
      `<text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle" fill="#6E6355" font-size="11">${escapeHtml(stepVal.toLocaleString())}</text>`
    );
  }

  const primaryLine =
    primary.length >= 2
      ? `<polyline fill="none" stroke="#1FA795" stroke-width="2" stroke-linejoin="round" points="${primary
          .map((p) => `${toX(p.step).toFixed(1)},${toY(p.val).toFixed(1)}`)
          .join(" ")}"/>`
      : "";

  const splatPts = training.filter((p) => p.splats > 0);
  const splatLine =
    maxSplats > 0 && splatPts.length >= 2
      ? `<polyline fill="none" stroke="#F26A21" stroke-width="1.75" stroke-linejoin="round" points="${splatPts
          .map((p) => `${toX(p.step).toFixed(1)},${toSplatY(p.splats).toFixed(1)}`)
          .join(" ")}"/>`
      : "";

  const primaryLegend = usePsnr ? t("report.chart_psnr") : t("report.chart_loss");
  const splatsLegend = maxSplats > 0 ? t("report.chart_splats", formatSplatsCompact(maxSplats)) : "";

  return `<svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="${escapeHtml(t("report.quality"))}" xmlns="http://www.w3.org/2000/svg" style="display:block;background:#F4ECE1;border:1px solid #E6DCCE;border-radius:10px">
    ${grid.join("")}
    ${splatLine}
    ${primaryLine}
    <text x="${(padL + plotW / 2).toFixed(1)}" y="${height - 5}" text-anchor="middle" fill="#6E6355" font-size="11.5">${escapeHtml(t("report.chart_step"))}</text>
    <g transform="translate(${width - padR - 262}, ${padT + plotH - (maxSplats > 0 ? 48 : 30)})">
      <rect x="0" y="0" width="254" height="${maxSplats > 0 ? 42 : 24}" rx="7" fill="#FFFFFF" fill-opacity="0.92" stroke="#E6DCCE"/>
      <line x1="8" y1="12" x2="20" y2="12" stroke="#1FA795" stroke-width="2.5"/>
      <text x="26" y="16" fill="#221D17" font-size="11">${escapeHtml(primaryLegend)}</text>
      ${
        maxSplats > 0
          ? `<line x1="8" y1="30" x2="20" y2="30" stroke="#F26A21" stroke-width="2.5"/>
             <text x="26" y="34" fill="#221D17" font-size="11">${escapeHtml(splatsLegend)}</text>`
          : ""
      }
    </g>
  </svg>`;
}

/**
 * Build one completely self-contained HTML report (zero external requests, zero scripts).
 * Every dynamic text value — especially filenames and project names — is HTML-escaped.
 */
export function buildSelfContainedReportHtml(
  report: PreparedReport,
  views: readonly ReportView[],
  t: Translate,
  lang: Lang
): string {
  const kpis: Array<{ value: string; label: string; tone?: string }> = [];
  if (report.registeredCameras !== null) {
    const camVal =
      report.totalPhotos !== null
        ? `${report.registeredCameras.toLocaleString()}/${report.totalPhotos.toLocaleString()}`
        : report.registeredCameras.toLocaleString();
    kpis.push({ value: camVal, label: t("report.kpi_cameras"), tone: "accent" });
  }
  if (report.registrationPct !== null) {
    kpis.push({
      value: `${report.registrationPct.toFixed(1)}%`,
      label: t("report.kpi_registration"),
      tone: report.registrationPct >= 95 ? "ok" : "warn",
    });
  }
  if (report.pointsCount !== null) {
    kpis.push({ value: report.pointsCount.toLocaleString(), label: t("report.kpi_points") });
  }
  if (report.splatsCount !== null) {
    kpis.push({ value: formatSplatsCompact(report.splatsCount), label: t("report.kpi_splats") });
  }
  if (report.latestPsnr !== null) {
    kpis.push({ value: `${report.latestPsnr.toFixed(1)} dB`, label: t("report.kpi_psnr"), tone: "teal" });
  }
  if (report.totalTimeMs !== null) {
    kpis.push({ value: formatDuration(report.totalTimeMs), label: t("report.kpi_total_time") });
  }

  const kpiHtml =
    kpis.length > 0
      ? `<section class="kpis">${kpis
          .map(
            (k) =>
              `<div class="card kpi"><div class="kpi-v ${k.tone ? `tone-${k.tone}` : ""}">${escapeHtml(k.value)}</div><div class="kpi-l">${escapeHtml(k.label)}</div></div>`
          )
          .join("")}</section>`
      : "";

  const timingCard =
    report.timingBars.length > 0
      ? `<div class="card">
          <h2>${escapeHtml(t("report.timing"))}</h2>
          ${buildTimingSvg(report.timingBars, t("report.unit_minutes"), t("report.unit_seconds"))}
          <ul class="timing-list">${report.timingBars
            .map(
              (b) =>
                `<li><span><i class="sw sw-${b.tone}"></i>${escapeHtml(b.label)}</span><span>${escapeHtml(formatDuration(b.ms))}</span></li>`
            )
            .join("")}</ul>
        </div>`
      : "";

  const mapFooterText = report.cameraMap
    ? report.cameraMap.totalPointCount > 0
      ? t(
          "report.coverage_points",
          report.cameraMap.cameras.length.toLocaleString(),
          report.cameraMap.totalPointCount.toLocaleString()
        )
      : t("report.coverage_positions", report.cameraMap.cameras.length.toLocaleString())
    : "";

  const mapCard = report.cameraMap
    ? `<div class="card">
        <h2>${escapeHtml(t("report.coverage"))}</h2>
        ${buildCameraMapSvg(report.cameraMap, t("report.coverage"))}
        <p class="muted small">${escapeHtml(mapFooterText)}</p>
      </div>`
    : "";

  const twoColHtml =
    timingCard || mapCard
      ? `<section class="two-col ${timingCard && mapCard ? "" : "single"}">${timingCard}${mapCard}</section>`
      : "";

  const qualityHtml =
    report.training.length >= 2
      ? `<section class="card">
          <h2>${escapeHtml(t("report.quality"))}</h2>
          ${buildQualitySvg(report, t)}
        </section>`
      : "";

  const safeViews = views.filter((v) => isValidImageDataUrl(v.dataUrl));
  const viewsHtml =
    safeViews.length > 0
      ? `<section class="card">
          <h2>${escapeHtml(t("report.views"))}</h2>
          <div class="views-grid">${safeViews
            .map(
              (v) =>
                `<figure class="view-fig"><img src="${v.dataUrl}" alt="${escapeHtml(v.caption)}"/><figcaption>${escapeHtml(v.caption)}</figcaption></figure>`
            )
            .join("")}</div>
        </section>`
      : "";

  const photosHtml =
    report.photoRows.length > 0
      ? `<section class="card">
          <h2>${escapeHtml(t("report.photos_title"))}</h2>
          <p class="muted small">${escapeHtml(t("report.photos_subtitle"))}</p>
          <div class="table-wrap"><table>
            <thead><tr>
              <th>${escapeHtml(t("report.photos_col_name"))}</th>
              <th>${escapeHtml(t("report.photos_col_status"))}</th>
              ${report.hasFeatures ? `<th class="num">${escapeHtml(t("report.photos_col_features"))}</th>` : ""}
              ${report.hasPairs ? `<th class="num">${escapeHtml(t("report.photos_col_pairs"))}</th>` : ""}
              ${report.hasPairs ? `<th class="num">${escapeHtml(t("report.photos_col_inliers"))}</th>` : ""}
              <th>${escapeHtml(t("report.photos_col_share"))}</th>
            </tr></thead>
            <tbody>${report.photoRows
              .map((row) => {
                const statusBadge =
                  row.placed === true
                    ? `<span class="pill pill-ok">${escapeHtml(t("report.photos_placed"))}</span>`
                    : row.placed === false
                      ? `<span class="pill pill-warn">${escapeHtml(t("report.photos_unplaced"))}</span>`
                      : "—";
                const featText =
                  row.featuresKept !== null && row.featuresTotal !== null
                    ? `${row.featuresKept.toLocaleString()} / ${row.featuresTotal.toLocaleString()}`
                    : "—";
                const pct = Math.round(row.share * 100);
                return `<tr>
                  <td class="fname">${escapeHtml(row.name)}</td>
                  <td>${statusBadge}</td>
                  ${report.hasFeatures ? `<td class="num">${escapeHtml(featText)}</td>` : ""}
                  ${report.hasPairs ? `<td class="num">${escapeHtml(row.validPairs.toLocaleString())}</td>` : ""}
                  ${report.hasPairs ? `<td class="num">${escapeHtml(row.inliers.toLocaleString())}</td>` : ""}
                  <td><div class="bar"><div class="track"><div class="fill" style="width:${pct}%"></div></div><span>${pct}%</span></div></td>
                </tr>`;
              })
              .join("")}</tbody>
          </table></div>
        </section>`
      : "";

  const noteItems: string[] = [];
  if (report.missingPhotos.length > 0) {
    noteItems.push(
      t("report.missing_photos", report.missingPhotos.length.toLocaleString(), report.missingPhotos.join(", "))
    );
  }
  for (const w of report.warnings) noteItems.push(w);

  const notesHtml =
    noteItems.length > 0
      ? `<section class="card warn-card">
          <h2>${escapeHtml(t("report.notes_title"))}</h2>
          <ul class="notes">${noteItems.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>
        </section>`
      : "";

  const generatedAt = formatDateTime(Date.now(), lang);

  return `<!doctype html>
<html lang="${lang === "th" ? "th" : "en"}">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>${escapeHtml(report.title)} — ${escapeHtml(t("report.eyebrow"))}</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;padding:28px 20px 44px;background:#FBF6EF;color:#221D17;font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI","Sarabun",sans-serif;font-size:14px;line-height:1.5}
  .wrap{max-width:1080px;margin:0 auto;display:flex;flex-direction:column;gap:14px}
  header{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;padding-bottom:6px;border-bottom:1px solid #E6DCCE}
  .eyebrow{font-size:11.5px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#F26A21}
  h1{margin:2px 0 0;font-size:24px;line-height:1.25}
  h2{margin:0 0 10px;font-size:15.5px;line-height:1.3}
  .muted{color:#6E6355}
  .small{font-size:12.5px}
  .card{background:#FFFFFF;border:1px solid #E6DCCE;border-radius:16px;padding:18px;break-inside:avoid}
  .warn-card{border-color:#C7860A}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
  .kpi{padding:13px 15px}
  .kpi-v{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.2}
  .kpi-l{font-size:12px;color:#6E6355;margin-top:2px}
  .tone-accent{color:#F26A21}.tone-teal{color:#1FA795}.tone-ok{color:#2E9E6B}.tone-warn{color:#C7860A}
  .two-col{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
  .two-col.single{grid-template-columns:1fr}
  .timing-list{list-style:none;margin:10px 0 0;padding:0;display:flex;flex-direction:column;gap:3px;font-size:12.5px;color:#6E6355;font-variant-numeric:tabular-nums}
  .timing-list li{display:flex;justify-content:space-between;gap:8px}
  .sw{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:7px;vertical-align:middle}
  .sw-accent{background:#F26A21}.sw-teal{background:#1FA795}
  .views-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
  .view-fig{margin:0;break-inside:avoid}
  .view-fig img{width:100%;aspect-ratio:16/10;object-fit:cover;border-radius:10px;border:1px solid #E6DCCE;display:block}
  .view-fig figcaption{margin-top:5px;font-size:12.5px;color:#6E6355}
  .table-wrap{overflow-x:auto}
  table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
  th,td{padding:7px 9px;border-top:1px solid #E6DCCE;text-align:left}
  thead th{border-top:none;font-size:12px;color:#6E6355}
  .num{text-align:right;white-space:nowrap}
  .fname{font-weight:600;word-break:break-word}
  .pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600}
  .pill-ok{background:#2E9E6B;color:#fff}.pill-warn{background:#C7860A;color:#fff}
  .bar{display:flex;align-items:center;gap:8px;min-width:110px}
  .track{flex:1;height:7px;border-radius:999px;background:#EDE2D3;overflow:hidden}
  .fill{height:100%;border-radius:999px;background:#1FA795}
  .notes{margin:0;padding-left:18px;color:#6E6355}
  footer{margin-top:6px;font-size:12px;color:#948779;text-align:center}
  @media (max-width:740px){.two-col,.views-grid{grid-template-columns:1fr}}
  @media print{body{background:#fff;padding:0}.card{border-color:#D4C6B2}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">${escapeHtml(t("report.eyebrow"))}</div>
      <h1>${escapeHtml(report.title)}</h1>
      ${report.subtitle ? `<div class="muted small">${escapeHtml(report.subtitle)}</div>` : ""}
    </div>
    <div class="muted small">${escapeHtml(t("report.html_generated", generatedAt))}</div>
  </header>
  ${kpiHtml}
  ${twoColHtml}
  ${qualityHtml}
  ${viewsHtml}
  ${photosHtml}
  ${notesHtml}
  <footer>${escapeHtml(t("report.html_footer"))}</footer>
</div>
</body>
</html>`;
}

export function downloadSelfContainedHtml(html: string, title: string): string {
  const filename = `${safeFileStem(title)}-report.html`;
  const blob = new Blob([html], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
  return filename;
}

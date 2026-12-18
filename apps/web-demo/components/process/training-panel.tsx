import type { CloudStats, GridBalanceSummary } from "@po3dgs/web-sdk";
import { useEffect, useRef, useState } from "react";
import { useJobLog } from "../../lib/job-log";
import { useStudio, useT } from "../../lib/use-studio";
import { fmtScale, fmtSplatsCompact } from "./format";
import { drawRefineChart, drawTrainingChart } from "./training-charts";

type Arrow = { glyph: "↓" | "↑" | "→"; tone: "ok" | "warn" | "faint" };

function scaleTrend(cur: number, prev: number): Arrow {
  const rel = (cur - prev) / Math.max(Math.abs(prev), 1e-6);
  if (rel <= -0.02) return { glyph: "↓", tone: "ok" };
  if (rel >= 0.03) return { glyph: "↑", tone: "warn" };
  return { glyph: "→", tone: "faint" };
}

function solidTrend(cur: number, prev: number): Arrow {
  const d = cur - prev;
  if (d >= 1.5) return { glyph: "↑", tone: "ok" };
  if (d <= -1.5) return { glyph: "↓", tone: "warn" };
  return { glyph: "→", tone: "faint" };
}

function needleTrend(cur: number, prev: number): Arrow {
  const d = cur - prev;
  if (d <= -0.8) return { glyph: "↓", tone: "ok" };
  if (d >= 0.8) return { glyph: "↑", tone: "warn" };
  return { glyph: "→", tone: "faint" };
}

function gridTrend(cur: number, prev: number): Arrow {
  const d = cur - prev;
  if (d >= 1.0) return { glyph: "↑", tone: "ok" };
  if (d <= -1.0) return { glyph: "↓", tone: "warn" };
  return { glyph: "→", tone: "faint" };
}

/**
 * Right-aligned ribbon quality strip matching PO3DGS desktop `ribbon_quality_group`:
 * [Hazy/Refining/Crisp/Needles] P50 · P90 · Solid · Needle · Grid
 */
export function QualityStrip() {
  const t = useT();
  const log = useJobLog();
  const cloud = log.cloud;
  const grid = log.grid;
  const [open, setOpen] = useState(false);

  // Track recent distinct snapshots in-session so trend arrows reflect real change.
  const cloudHistRef = useRef<CloudStats[]>([]);
  const gridHistRef = useRef<GridBalanceSummary[]>([]);

  if (cloud) {
    const h = cloudHistRef.current;
    const last = h[h.length - 1];
    if (!last || last.step !== cloud.step || last.splats !== cloud.splats) {
      if (last && cloud.step < last.step) h.length = 0;
      h.push(cloud);
      if (h.length > 8) h.shift();
    }
  } else {
    cloudHistRef.current.length = 0;
  }

  if (grid) {
    const h = gridHistRef.current;
    const last = h[h.length - 1];
    if (!last || last.progress !== grid.progress || last.solved_pct !== grid.solved_pct) {
      if (last && grid.progress < last.progress) h.length = 0;
      h.push(grid);
      if (h.length > 8) h.shift();
    }
  } else {
    gridHistRef.current.length = 0;
  }

  if (!cloud) return null;

  const ch = cloudHistRef.current;
  const prevCloud = ch.length >= 2 ? ch[Math.max(0, ch.length - 4)] : null;
  const gh = gridHistRef.current;
  const prevGrid = gh.length >= 2 ? gh[Math.max(0, gh.length - 4)] : null;

  let statusKey: "proc.qual.needles" | "proc.qual.hazy" | "proc.qual.sharp" | "proc.qual.refining";
  let statusTone: "err" | "warn" | "ok" | "teal";
  if (cloud.needle_pct >= 10) {
    statusKey = "proc.qual.needles";
    statusTone = "err";
  } else if (cloud.solid_pct < 55) {
    statusKey = "proc.qual.hazy";
    statusTone = "warn";
  } else if (cloud.solid_pct >= 75 && cloud.needle_pct < 7) {
    statusKey = "proc.qual.sharp";
    statusTone = "ok";
  } else {
    statusKey = "proc.qual.refining";
    statusTone = "teal";
  }

  const solidTone = cloud.solid_pct >= 75 ? "ok" : cloud.solid_pct >= 55 ? "teal" : "warn";
  const needleTone = cloud.needle_pct >= 10 ? "err" : cloud.needle_pct >= 6 ? "warn" : "muted";
  const gridTone = grid ? (grid.solved_pct >= 50 ? "ok" : grid.solved_pct >= 20 ? "teal" : "muted") : "muted";

  const p50Arr = prevCloud ? scaleTrend(cloud.scale_p50, prevCloud.scale_p50) : null;
  const p90Arr = prevCloud ? scaleTrend(cloud.scale_p90, prevCloud.scale_p90) : null;
  const solidArr = prevCloud ? solidTrend(cloud.solid_pct, prevCloud.solid_pct) : null;
  const needleArr = prevCloud ? needleTrend(cloud.needle_pct, prevCloud.needle_pct) : null;
  const gridArr = grid && prevGrid ? gridTrend(grid.solved_pct, prevGrid.solved_pct) : null;

  return (
    <div
      className="process-qual-wrap"
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="process-qual-pill"
        aria-expanded={open}
        aria-label={t("proc.qual.tip.title")}
        onClick={() => setOpen((v) => !v)}
      >
        <span className={`process-qual-status process-tone-${statusTone}`}>{t(statusKey)}</span>
        <span className="process-qual-item">
          <span className="process-qual-label">P50</span>
          <span className="process-qual-val">{fmtScale(cloud.scale_p50)}</span>
          {p50Arr && <span className={`process-qual-arrow process-tone-${p50Arr.tone}`}>{p50Arr.glyph}</span>}
        </span>
        <span className="process-qual-dot" aria-hidden="true">·</span>
        <span className="process-qual-item">
          <span className="process-qual-label">P90</span>
          <span className="process-qual-val">{fmtScale(cloud.scale_p90)}</span>
          {p90Arr && <span className={`process-qual-arrow process-tone-${p90Arr.tone}`}>{p90Arr.glyph}</span>}
        </span>
        <span className="process-qual-dot" aria-hidden="true">·</span>
        <span className="process-qual-item">
          <span className="process-qual-label">{t("proc.qual.solid")}</span>
          <span className={`process-qual-val process-tone-${solidTone}`}>{Math.round(cloud.solid_pct)}%</span>
          {solidArr && <span className={`process-qual-arrow process-tone-${solidArr.tone}`}>{solidArr.glyph}</span>}
        </span>
        <span className="process-qual-dot" aria-hidden="true">·</span>
        <span className="process-qual-item">
          <span className="process-qual-label">{t("proc.qual.needle")}</span>
          <span className={`process-qual-val process-tone-${needleTone}`}>{cloud.needle_pct.toFixed(1)}%</span>
          {needleArr && <span className={`process-qual-arrow process-tone-${needleArr.tone}`}>{needleArr.glyph}</span>}
        </span>
        {grid && (
          <>
            <span className="process-qual-dot" aria-hidden="true">·</span>
            <span className="process-qual-item">
              <span className="process-qual-label">{t("proc.qual.grid")}</span>
              <span className={`process-qual-val process-tone-${gridTone}`}>{Math.round(grid.solved_pct)}%</span>
              {gridArr && <span className={`process-qual-arrow process-tone-${gridArr.tone}`}>{gridArr.glyph}</span>}
            </span>
          </>
        )}
      </button>

      {open && (
        <div className="process-qual-popover" role="region" aria-label={t("proc.qual.tip.title")}>
          <div className="process-qual-popover-title">{t("proc.qual.tip.title")}</div>
          {(cloud.step > 0 || cloud.splats > 0) && (
            <div className="process-qual-popover-meta">
              {cloud.step > 0 ? `Step ${cloud.step.toLocaleString()} · ` : ""}
              {cloud.splats.toLocaleString()} {t("proc.stat.splats")}
            </div>
          )}
          <dl className="process-qual-grid">
            <dt>{t("proc.qual.tip.p50")}</dt>
            <dd>{fmtScale(cloud.scale_p50)}</dd>
            <dt>{t("proc.qual.tip.p90")}</dt>
            <dd>{fmtScale(cloud.scale_p90)}</dd>
            {cloud.scale_p99 > 0 && (
              <>
                <dt>{t("proc.qual.tip.p99")}</dt>
                <dd>{fmtScale(cloud.scale_p99)}</dd>
              </>
            )}
            <dt>{t("proc.qual.tip.solid")}</dt>
            <dd>{cloud.solid_pct.toFixed(1)}%</dd>
            <dt>{t("proc.qual.tip.opac50")}</dt>
            <dd>{cloud.opac_p50.toFixed(1)}%</dd>
            <dt>{t("proc.qual.tip.needle")}</dt>
            <dd>{cloud.needle_pct.toFixed(1)}%</dd>
            {grid && (
              <>
                <dt>{t("proc.qual.tip.grid_solved")}</dt>
                <dd>{grid.solved_pct.toFixed(1)}%</dd>
                <dt>{t("proc.qual.tip.grid_stagnant")}</dt>
                <dd>{grid.stagnant_pct.toFixed(1)}%</dd>
                <dt>{t("proc.qual.tip.grid_err")}</dt>
                <dd>
                  {grid.center_err.toFixed(2)} / {grid.edge_err.toFixed(2)}
                </dd>
              </>
            )}
          </dl>
          <div className="process-qual-guide">{t("proc.qual.tip.guide")}</div>
        </div>
      )}
    </div>
  );
}

/**
 * Bottom 2-column training charts row:
 * 1) PSNR + Splat count curve with saturation plateau vertical mark
 * 2) Live splat refinement split (+) / prune (−) bar chart
 */
export function TrainingCharts() {
  const t = useT();
  const log = useJobLog();
  const theme = useStudio((s) => s.theme);
  const lang = useStudio((s) => s.lang);
  const model = useStudio((s) => s.model);
  const settingsMaxSplats = useStudio((s) => s.settings.maxSplats);

  const trainCanvasRef = useRef<HTMLCanvasElement>(null);
  const refineCanvasRef = useRef<HTMLCanvasElement>(null);

  const plateauStep = log.saturatedAt;

  const lastPoint = log.training.at(-1);
  const lastRefine = log.refines.at(-1);

  // Full-scale cap for splats axis (configured cap or observed max * 1.15).
  let maxObservedSplats = 0;
  for (let i = 0; i < log.training.length; i++) {
    if (log.training[i].splats > maxObservedSplats) maxObservedSplats = log.training[i].splats;
  }
  const parsedCap = Number(settingsMaxSplats);
  const maxSplats =
    Number.isFinite(parsedCap) && parsedCap > 0
      ? Math.max(parsedCap, maxObservedSplats)
      : Math.max(maxObservedSplats * 1.15, 100_000);

  const totalSteps = Math.max(model?.total ?? 0, lastPoint?.step ?? 0, lastRefine?.step ?? 0, 100);

  const splatsLegend =
    maxSplats >= 1_000_000
      ? t("proc.chart.splats", (maxSplats / 1e6).toFixed(1))
      : t("proc.chart.splats_k", fmtSplatsCompact(maxSplats));

  useEffect(() => {
    const drawAll = () => {
      if (typeof document !== "undefined" && document.hidden) return;
      if (trainCanvasRef.current) {
        drawTrainingChart(trainCanvasRef.current, {
          points: log.training,
          totalSteps,
          maxSplats,
          plateauStep,
          labels: {
            xAxis: t("proc.chart.step"),
            psnr: t("proc.chart.psnr"),
            splats: splatsLegend,
            saturated: t("proc.chart.saturated"),
            empty: t("proc.chart.waiting"),
          },
        });
      }
      if (refineCanvasRef.current) {
        drawRefineChart(refineCanvasRef.current, {
          refines: log.refines,
          totalSteps,
          plateauStep,
          labels: {
            yAxis: t("proc.refine.axis"),
            added: t("proc.refine.added"),
            pruned: t("proc.refine.pruned"),
            empty: t("proc.refine.waiting"),
          },
        });
      }
    };

    drawAll();

    const ro = new ResizeObserver(drawAll);
    if (trainCanvasRef.current) ro.observe(trainCanvasRef.current);
    if (refineCanvasRef.current) ro.observe(refineCanvasRef.current);
    const onVis = () => {
      if (!document.hidden) drawAll();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      ro.disconnect();
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [log, log.version, totalSteps, maxSplats, plateauStep, theme, lang, t, splatsLegend]);

  return (
    <div className="process-charts-row">
      <div className="card process-chart-card">
        <canvas
          ref={trainCanvasRef}
          className="process-chart-canvas process-chart-canvas-tall"
          role="img"
          aria-label={t("proc.chart.psnr")}
        />
      </div>

      <div className="card process-chart-card">
        <div className="process-chart-head">
          <h2 className="process-chart-title">{t("proc.refine.title")}</h2>
          {lastRefine && (
            <span className="process-chart-meta">
              {t(
                "proc.refine.last",
                lastRefine.step.toLocaleString(),
                lastRefine.added.toLocaleString(),
                lastRefine.pruned.toLocaleString(),
                fmtSplatsCompact(lastRefine.total)
              )}
            </span>
          )}
        </div>
        <canvas
          ref={refineCanvasRef}
          className="process-chart-canvas"
          role="img"
          aria-label={t("proc.refine.title")}
        />
      </div>
    </div>
  );
}

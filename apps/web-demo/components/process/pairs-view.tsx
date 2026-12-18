import type { PairPass, PairRecord } from "@po3dgs/web-sdk";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useJobLog, type PairSample } from "../../lib/job-log";
import { useT } from "../../lib/use-studio";
import { fitRect, hsvaToCss, shortName } from "./format";
import { syncPhotoCache, ThumbCanvas, useDecodedPhoto } from "./photo-cache";

/** While following, a pair stays on screen at least this long before the next replaces it. */
const HOLD_MS = 1200;
const ROW_H = 124;
const OVERSCAN = 3;
const MAX_LINES = 48;

function passKey(pass: PairPass) {
  if (pass === "coarse") return "proc.pass.coarse" as const;
  if (pass === "radius") return "proc.pass.radius" as const;
  return "proc.pass.completion" as const;
}

export interface PairsViewProps {
  follow: boolean;
  pairPick: number | null;
  onPickPair: (index: number) => void;
  onResumeFollow: () => void;
}

export function PairsView({ follow, pairPick, onPickPair, onResumeFollow }: PairsViewProps) {
  const t = useT();
  const log = useJobLog();
  const pairs = log.pairs;
  const photos = log.photos;
  const samples = log.samples;

  syncPhotoCache(photos);

  // Map pair index -> sample (samples is bounded to MAX_SAMPLES=240).
  const sampleByIndex = useMemo(() => {
    const map = new Map<number, PairSample>();
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      map.set(s.index, s);
    }
    return map;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [log.version]);

  // Preferred newest pair when following: newest valid sampled pair -> newest sampled -> newest pair.
  const latestCandidate = useMemo(() => {
    const n = pairs.length;
    if (n === 0) return null;
    for (let i = samples.length - 1; i >= 0; i--) {
      const idx = samples[i].index;
      if (idx >= 0 && idx < n && pairs[idx].valid) return idx;
    }
    for (let i = samples.length - 1; i >= 0; i--) {
      const idx = samples[i].index;
      if (idx >= 0 && idx < n) return idx;
    }
    return n - 1;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [log.version]);

  // 1.2s minimum dwell timer while following (no polling when idle or hidden).
  const heldRef = useRef<{ index: number; at: number } | null>(null);
  const [holdTick, setHoldTick] = useState(0);

  let followedIndex: number | null = latestCandidate;
  let waitRemainingMs: number | null = null;

  if (pairPick === null && follow) {
    const now = performance.now();
    const held = heldRef.current;
    if (latestCandidate === null) {
      heldRef.current = null;
      followedIndex = null;
    } else if (!held || held.index >= pairs.length) {
      heldRef.current = { index: latestCandidate, at: now };
      followedIndex = latestCandidate;
    } else if (held.index === latestCandidate) {
      followedIndex = held.index;
    } else {
      const elapsed = now - held.at;
      if (elapsed >= HOLD_MS) {
        heldRef.current = { index: latestCandidate, at: now };
        followedIndex = latestCandidate;
      } else {
        followedIndex = held.index;
        waitRemainingMs = Math.ceil(HOLD_MS - elapsed);
      }
    }
  } else if (pairPick !== null) {
    heldRef.current = null;
  }

  useEffect(() => {
    if (waitRemainingMs === null) return;
    if (typeof document !== "undefined" && document.hidden) {
      const onVis = () => {
        if (!document.hidden) setHoldTick((n) => n + 1);
      };
      document.addEventListener("visibilitychange", onVis);
      return () => document.removeEventListener("visibilitychange", onVis);
    }
    const id = window.setTimeout(() => setHoldTick((n) => n + 1), waitRemainingMs);
    return () => window.clearTimeout(id);
  }, [waitRemainingMs, holdTick, latestCandidate]);

  const selectedIndex =
    pairPick !== null && pairPick >= 0 && pairPick < pairs.length ? pairPick : followedIndex;

  // Virtualized scroll window state.
  const listRef = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState({ scrollTop: 0, height: 500 });
  const rafRef = useRef(0);

  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const measure = () => {
      const h = el.clientHeight || 500;
      setViewport((prev) => (prev.height === h ? prev : { ...prev, height: h }));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => {
      ro.disconnect();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [pairs.length > 0]);

  const handleScroll = useCallback(() => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      const el = listRef.current;
      if (!el) return;
      const top = el.scrollTop;
      setViewport((prev) => {
        const prevStart = Math.floor(prev.scrollTop / ROW_H);
        const nextStart = Math.floor(top / ROW_H);
        if (prevStart === nextStart) return prev;
        return { ...prev, scrollTop: top };
      });
    });
  }, []);

  if (pairs.length === 0) {
    return (
      <div className="process-waiting-box" role="status">
        <span className="spinner" aria-hidden="true" />
        <span>{t("proc.pairs.waiting")}</span>
      </div>
    );
  }

  const totalRows = pairs.length;
  const startRow = Math.max(0, Math.floor(viewport.scrollTop / ROW_H) - OVERSCAN);
  const visibleCount = Math.ceil(viewport.height / ROW_H) + OVERSCAN * 2 + 1;
  const endRow = Math.min(totalRows - 1, startRow + visibleCount);

  const visibleIndices: number[] = [];
  for (let row = startRow; row <= endRow; row++) {
    visibleIndices.push(row);
  }

  const selectedPair: PairRecord | null = selectedIndex !== null ? pairs[selectedIndex] ?? null : null;
  const selectedSample: PairSample | null =
    selectedIndex !== null ? sampleByIndex.get(selectedIndex) ?? null : null;

  return (
    <div className="process-split">
      <div className="process-list-col">
        <div className="process-list-count">
          {t("proc.pairs.count", totalRows.toLocaleString(), log.valid.toLocaleString())}
        </div>
        <div
          ref={listRef}
          className="process-vlist"
          role="listbox"
          aria-label={t("proc.tab.pairs.hint")}
          onScroll={handleScroll}
        >
          <div className="process-vlist-inner" style={{ height: `${totalRows * ROW_H}px` }}>
            {visibleIndices.map((row) => {
              const pairIndex = totalRows - 1 - row;
              const pair = pairs[pairIndex];
              if (!pair) return null;
              return (
                <PairRow
                  key={pairIndex}
                  top={row * ROW_H}
                  pairIndex={pairIndex}
                  pair={pair}
                  photoA={photos[pair.a]}
                  photoB={photos[pair.b]}
                  hasSample={sampleByIndex.has(pairIndex)}
                  selected={pairIndex === selectedIndex}
                  passLabel={t(passKey(pair.pass))}
                  onPick={onPickPair}
                />
              );
            })}
          </div>
        </div>
      </div>

      <div className="process-detail-col">
        {selectedPair ? (
          <>
            <PairMatchCanvas
              photoA={photos[selectedPair.a]}
              photoB={photos[selectedPair.b]}
              sample={selectedSample}
              label={`${shortName(photos[selectedPair.a], selectedPair.a)} ↔ ${shortName(photos[selectedPair.b], selectedPair.b)}`}
            />
            <div className="process-info-box">
              <div className="process-info-head">
                <div className="process-info-title">
                  <span>
                    {photos[selectedPair.a]?.name ?? `#${selectedPair.a}`} ↔{" "}
                    {photos[selectedPair.b]?.name ?? `#${selectedPair.b}`}
                  </span>
                </div>
                {pairPick !== null && (
                  <button className="btn-subtle btn-xs" type="button" onClick={onResumeFollow}>
                    {t("proc.pairs.follow")}
                  </button>
                )}
              </div>
              <dl className="process-info-grid">
                <dt>{t("proc.pairs.inliers")}</dt>
                <dd>
                  {selectedPair.inliers.toLocaleString()} / {selectedPair.matches.toLocaleString()} (
                  {selectedPair.matches > 0
                    ? Math.round((selectedPair.inliers / selectedPair.matches) * 100)
                    : 0}
                  %)
                </dd>
                <dt>{t("proc.pairs.geometry")}</dt>
                <dd className={selectedPair.valid ? "process-valid" : "process-weak"}>
                  {t(selectedPair.valid ? "proc.pairs.valid" : "proc.pairs.weak")}
                </dd>
                <dt>{t("proc.pairs.pass")}</dt>
                <dd>{t(passKey(selectedPair.pass))}</dd>
                <dt>{t("proc.pairs.lines")}</dt>
                <dd>
                  {selectedSample
                    ? t("proc.pairs.lines_n", Math.min(MAX_LINES, Math.floor(selectedSample.points.length / 4)))
                    : t("proc.pairs.no_sample")}
                </dd>
              </dl>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}

interface PairRowProps {
  top: number;
  pairIndex: number;
  pair: PairRecord;
  photoA: File | undefined;
  photoB: File | undefined;
  hasSample: boolean;
  selected: boolean;
  passLabel: string;
  onPick: (index: number) => void;
}

const PairRow = memo(function PairRow({
  top,
  pairIndex,
  pair,
  photoA,
  photoB,
  hasSample,
  selected,
  passLabel,
  onPick,
}: PairRowProps) {
  const nameA = shortName(photoA, pair.a);
  const nameB = shortName(photoB, pair.b);
  const tone = pair.valid ? "process-valid" : "process-weak";

  return (
    <div className="process-vlist-row" style={{ top: `${top}px`, height: `${ROW_H}px` }}>
      <button
        type="button"
        role="option"
        aria-selected={selected}
        className={`process-row-btn${selected ? " process-selected" : ""}`}
        onClick={() => onPick(pairIndex)}
      >
        <div className="process-pair-thumbs">
          <div className="process-pair-thumb-box">
            <ThumbCanvas file={photoA} alt={nameA} />
          </div>
          <div className="process-pair-thumb-box">
            <ThumbCanvas file={photoB} alt={nameB} />
          </div>
          {hasSample && <span className={`process-pair-link ${tone}`} aria-hidden="true" />}
        </div>
        <div className="process-row-caption">
          #{pairIndex + 1} {nameA} ↔ {nameB}
        </div>
        <div className={`process-pair-stats ${tone}`}>
          {pair.inliers.toLocaleString()} / {pair.matches.toLocaleString()} · {passLabel}
        </div>
      </button>
    </div>
  );
});

function PairMatchCanvas({
  photoA,
  photoB,
  sample,
  label,
}: {
  photoA: File | undefined;
  photoB: File | undefined;
  sample: PairSample | null;
  label: string;
}) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 640, h: 400 });

  const fullA = useDecodedPhoto(photoA, "full");
  const thumbA = useDecodedPhoto(photoA, "thumb");
  const fullB = useDecodedPhoto(photoB, "full");
  const thumbB = useDecodedPhoto(photoB, "thumb");

  const imgA = fullA ?? thumbA;
  const imgB = fullB ?? thumbB;

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const w = Math.max(200, Math.round(el.clientWidth || 640));
      const h = Math.max(160, Math.round(el.clientHeight || 400));
      setSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { w, h } = size;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxW = Math.round(w * dpr);
    const pxH = Math.round(h * dpr);
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e0e0e";
    ctx.fillRect(0, 0, w, h);

    const gap = 10;
    const pad = 4;
    const halfW = (w - gap) / 2;
    const leftBox = { x: pad, y: pad, w: Math.max(10, halfW - pad * 2), h: Math.max(10, h - pad * 2) };
    const rightBox = {
      x: halfW + gap + pad,
      y: pad,
      w: Math.max(10, halfW - pad * 2),
      h: Math.max(10, h - pad * 2),
    };

    let ra = null;
    let rb = null;

    if (imgA) {
      try {
        ra = fitRect(imgA.width, imgA.height, leftBox);
        ctx.drawImage(imgA.bitmap, ra.x, ra.y, ra.w, ra.h);
      } catch {
        ra = null;
      }
    }
    if (imgB) {
      try {
        rb = fitRect(imgB.width, imgB.height, rightBox);
        ctx.drawImage(imgB.bitmap, rb.x, rb.y, rb.w, rb.h);
      } catch {
        rb = null;
      }
    }

    if (sample && ra && rb && ra.w > 0 && rb.w > 0) {
      const pts = sample.points;
      const count = Math.min(MAX_LINES, Math.floor(pts.length / 4));
      ctx.lineWidth = 1.25;
      for (let i = 0; i < count; i++) {
        const base = i * 4;
        const ax = ra.x + pts[base] * ra.w;
        const ay = ra.y + pts[base + 1] * ra.h;
        const bx = rb.x + pts[base + 2] * rb.w;
        const by = rb.y + pts[base + 3] * rb.h;
        const color = hsvaToCss((i * 0.618034) % 1, 0.85, 1.0, 0.85);
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(ax, ay, 2.6, 0, Math.PI * 2);
        ctx.arc(bx, by, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [imgA, imgB, sample, size]);

  return (
    <div ref={stageRef} className="process-media-stage">
      <canvas ref={canvasRef} className="process-media-canvas" role="img" aria-label={label} />
    </div>
  );
}

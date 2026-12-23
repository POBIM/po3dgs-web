import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useJobLog } from "../../lib/job-log";
import { readCssVar } from "../../lib/theme";
import { useStudio, useT } from "../../lib/use-studio";
import { activityOf, runningStep } from "./activity";
import { fitRect } from "./format";
import { syncPhotoCache, ThumbCanvas, useDecodedPhoto } from "./photo-cache";

const ROW_H = 148;
const OVERSCAN = 3;

export interface FramesViewProps {
  follow: boolean;
  framePick: number | null;
  onPickFrame: (index: number) => void;
  onResumeFollow: () => void;
}

export function FramesView({ follow, framePick, onPickFrame, onResumeFollow }: FramesViewProps) {
  const t = useT();
  const log = useJobLog();
  const photos = log.photos;
  const features = log.features;

  syncPhotoCache(photos);

  // Follow the latest photo that has extracted features, or 0.
  const latestExtracted = useMemo(() => {
    let best = -1;
    for (const idx of features.keys()) {
      if (idx > best && idx < photos.length) best = idx;
    }
    return best >= 0 ? best : 0;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [log.version, photos.length]);

  const selected =
    framePick !== null && framePick >= 0 && framePick < photos.length
      ? framePick
      : Math.min(latestExtracted, Math.max(0, photos.length - 1));

  // Virtualized scroll list state.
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
  }, [photos.length > 0]);

  const handleScroll = useCallback(() => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      const el = listRef.current;
      if (!el) return;
      const top = el.scrollTop;
      setViewport((prev) => {
        if (Math.floor(prev.scrollTop / ROW_H) === Math.floor(top / ROW_H)) return prev;
        return { ...prev, scrollTop: top };
      });
    });
  }, []);

  // Scroll to the followed/default frame on mount and whenever it advances while following.
  const lastScrolledRef = useRef(-1);
  useEffect(() => {
    if (framePick !== null || photos.length === 0) return;
    if (!follow && lastScrolledRef.current !== -1) return;
    if (lastScrolledRef.current === selected) return;
    lastScrolledRef.current = selected;
    const el = listRef.current;
    if (!el) return;
    const rowTop = selected * ROW_H;
    const rowBot = rowTop + ROW_H;
    if (rowTop < el.scrollTop || rowBot > el.scrollTop + el.clientHeight) {
      el.scrollTop = Math.max(0, rowTop - el.clientHeight / 2 + ROW_H / 2);
    }
  }, [follow, framePick, selected, photos.length]);

  // Compute pair count and camera-placed status for the ONE selected frame.
  const pairSummary = useMemo(() => {
    let total = 0;
    let valid = 0;
    const list = log.pairs;
    for (let i = 0; i < list.length; i++) {
      const p = list[i];
      if (p.a === selected || p.b === selected) {
        total++;
        if (p.valid) valid++;
      }
    }
    return { total, valid };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, log.pairs.length]);

  const cameraPlaced = useMemo(() => {
    const camPhotos = log.map?.photos;
    if (!camPhotos) return false;
    for (let i = 0; i < camPhotos.length; i++) {
      if (camPhotos[i] === selected) return true;
    }
    return false;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, log.map]);

  const selectedFile = photos[selected];
  const fullPhoto = useDecodedPhoto(selectedFile, "full");
  const thumbPhoto = useDecodedPhoto(selectedFile, "thumb");
  const selectedFeat = features.get(selected);
  const selectedMask = log.masks.get(selected);
  const maskTint = useMaskTint(selectedMask?.mask ?? null);

  if (photos.length === 0) return <TakingPhotos />;

  const totalRows = photos.length;
  const startRow = Math.max(0, Math.floor(viewport.scrollTop / ROW_H) - OVERSCAN);
  const visibleCount = Math.ceil(viewport.height / ROW_H) + OVERSCAN * 2 + 1;
  const endRow = Math.min(totalRows - 1, startRow + visibleCount);
  const rows: number[] = [];
  for (let i = startRow; i <= endRow; i++) rows.push(i);

  const featLabel = selectedFeat
    ? selectedFeat.kept > 0 && selectedFeat.kept !== selectedFeat.count
      ? t("proc.frames.points_kept", selectedFeat.count.toLocaleString(), selectedFeat.kept.toLocaleString())
      : t("proc.frames.points", selectedFeat.count.toLocaleString())
    : null;

  const stampText = featLabel ? `${t("proc.frames.stamped")} · ${featLabel}` : null;

  const percent = (share: number) => (share < 0.001 ? "<0.1" : (share * 100).toFixed(share < 0.1 ? 1 : 0));
  const leftOut: string[] = [];
  if (selectedMask?.removed) leftOut.push(t("proc.frames.left_out_objects", percent(selectedMask.removed)));
  if (selectedMask?.sky) leftOut.push(t("proc.frames.left_out_sky", percent(selectedMask.sky)));

  const sizeParts: string[] = [];
  if (fullPhoto?.naturalWidth && fullPhoto?.naturalHeight) {
    sizeParts.push(`${fullPhoto.naturalWidth} × ${fullPhoto.naturalHeight}`);
  }
  if (selectedFile && selectedFile.size > 0) {
    sizeParts.push(`${(selectedFile.size / 1e6).toFixed(1)} MB`);
  }

  return (
    <div className="process-split">
      <div className="process-list-col">
        <div className="process-list-count">
          {t("proc.frames.count", photos.length.toLocaleString(), features.size.toLocaleString())}
        </div>
        <div
          ref={listRef}
          className="process-vlist"
          role="listbox"
          aria-label={t("proc.tab.frames")}
          onScroll={handleScroll}
        >
          <div className="process-vlist-inner" style={{ height: `${totalRows * ROW_H}px` }}>
            {rows.map((idx) => {
              const file = photos[idx];
              const f = features.get(idx);
              return (
                <FrameRow
                  key={idx}
                  top={idx * ROW_H}
                  index={idx}
                  file={file}
                  featureCount={f?.count ?? null}
                  selected={idx === selected}
                  onPick={onPickFrame}
                />
              );
            })}
          </div>
        </div>
      </div>

      <div className="process-detail-col">
        <FrameDetailCanvas
          photo={fullPhoto ?? thumbPhoto}
          tint={maskTint}
          stampText={stampText}
          alt={selectedFile?.name ?? `#${selected + 1}`}
        />
        <div className="process-info-box">
          <div className="process-info-head">
            <div className="process-info-title">
              <span>{selectedFile?.name ?? `#${selected + 1}`}</span>
              <span className="process-info-sub">
                {selected + 1} / {photos.length}
              </span>
            </div>
            {framePick !== null && (
              <button className="btn-subtle btn-xs" type="button" onClick={onResumeFollow}>
                {t("proc.frames.follow")}
              </button>
            )}
          </div>
          <dl className="process-info-grid">
            <dt>{t("proc.frames.size")}</dt>
            <dd>{sizeParts.length > 0 ? sizeParts.join(" · ") : "—"}</dd>
            <dt>{t("proc.frames.features")}</dt>
            <dd>{featLabel ?? t("proc.frames.not_yet")}</dd>
            {selectedMask && (
              <>
                <dt>{t("proc.frames.left_out")}</dt>
                <dd>{leftOut.length > 0 ? leftOut.join(" · ") : t("proc.frames.left_out_none")}</dd>
              </>
            )}
            <dt>{t("proc.frames.pairs")}</dt>
            <dd>
              {pairSummary.total > 0
                ? t("proc.frames.pairs_n", pairSummary.total.toLocaleString(), pairSummary.valid.toLocaleString())
                : "—"}
            </dd>
            <dt>{t("proc.frames.camera")}</dt>
            <dd className={cameraPlaced ? "process-valid" : ""}>
              {t(cameraPlaced ? "proc.frames.placed" : "proc.frames.not_placed")}
            </dd>
          </dl>
        </div>
      </div>
    </div>
  );
}

/** Before all photos are there: how many a video has given so far, and the newest of them. */
function TakingPhotos() {
  const t = useT();
  const log = useJobLog();
  const lifecycle = useStudio((s) => s.lifecycle);
  const url = useObjectUrl(log.frame);
  const running = runningStep(log.steps);
  const taking = lifecycle === "sfm" && running?.step === "frames" ? running : null;
  const share = taking && taking.total > 0 ? Math.min(1, taking.done / taking.total) : 0;
  const activity = (lifecycle === "sfm" && activityOf(log, t)) || t("proc.frames.waiting");
  return (
    <div className="process-taking">
      <div className="process-media-stage">
        {url && <img className="process-taking-picture" src={url} alt={t("proc.frames.newest")} decoding="async" />}
      </div>
      <div className="process-taking-info">
        <strong>{activity}</strong>
        <div
          className="process-progress-track"
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(share * 100)}
          aria-label={activity}
        >
          <div className="process-progress-fill" style={{ width: `${share * 100}%` }} />
        </div>
        {taking && <p>{t("proc.frames.taking")}</p>}
      </div>
    </div>
  );
}

function useObjectUrl(blob: Blob | null): string | null {
  const [shown, setShown] = useState<{ blob: Blob; url: string } | null>(null);
  useEffect(() => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    setShown({ blob, url });
    return () => URL.revokeObjectURL(url);
  }, [blob]);
  return blob && shown ? shown.url : null;
}

interface FrameRowProps {
  top: number;
  index: number;
  file: File | undefined;
  featureCount: number | null;
  selected: boolean;
  onPick: (index: number) => void;
}

const FrameRow = memo(function FrameRow({
  top,
  index,
  file,
  featureCount,
  selected,
  onPick,
}: FrameRowProps) {
  const label = file?.name ?? `#${index + 1}`;
  return (
    <div className="process-vlist-row" style={{ top: `${top}px`, height: `${ROW_H}px` }}>
      <button
        type="button"
        role="option"
        aria-selected={selected}
        className={`process-row-btn${selected ? " process-selected" : ""}`}
        onClick={() => onPick(index)}
      >
        <div className="process-frame-thumb-box">
          <ThumbCanvas file={file} alt={label} />
          {featureCount !== null && (
            <span className="process-frame-badge">
              <span aria-hidden="true">✓</span>
              <span>{featureCount.toLocaleString()}</span>
            </span>
          )}
        </div>
        <div className="process-row-caption">
          {index + 1} {label}
        </div>
      </button>
    </div>
  );
});

/** A mask as colours to lay over its photo: red for what is taken out, blue for the sky. */
function useMaskTint(mask: Blob | null): OffscreenCanvas | null {
  const [tint, setTint] = useState<{ mask: Blob; canvas: OffscreenCanvas } | null>(null);
  useEffect(() => {
    if (!mask) return;
    let current = true;
    void createImageBitmap(mask).then((bitmap) => {
      const scale = Math.min(1, 960 / Math.max(bitmap.width, bitmap.height));
      const canvas = new OffscreenCanvas(Math.max(1, Math.round(bitmap.width * scale)), Math.max(1, Math.round(bitmap.height * scale)));
      const ctx = canvas.getContext("2d")!;
      // Values in between would mean something else.
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      bitmap.close();
      const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const { data } = image;
      for (let i = 0; i < data.length; i += 4) {
        const value = data[i];
        const colour = value === 0 ? [230, 50, 50, 130] : value < 254 ? [60, 110, 240, 110] : [0, 0, 0, 0];
        data.set(colour, i);
      }
      ctx.putImageData(image, 0, 0);
      if (current) setTint({ mask, canvas });
    });
    return () => {
      current = false;
    };
  }, [mask]);
  return tint && tint.mask === mask ? tint.canvas : null;
}

function FrameDetailCanvas({
  photo,
  tint,
  stampText,
  alt,
}: {
  photo: ReturnType<typeof useDecodedPhoto>;
  tint: OffscreenCanvas | null;
  stampText: string | null;
  alt: string;
}) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 640, h: 420 });

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const w = Math.max(200, Math.round(el.clientWidth || 640));
      const h = Math.max(160, Math.round(el.clientHeight || 420));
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

    if (!photo) return;
    let r = { x: 4, y: 4, w: w - 8, h: h - 8 };
    try {
      r = fitRect(photo.width, photo.height, r);
      ctx.drawImage(photo.bitmap, r.x, r.y, r.w, r.h);
      if (tint) ctx.drawImage(tint, r.x, r.y, r.w, r.h);
    } catch {
      return;
    }

    // Draw "Features extracted · N points" teal stamp on the photo's top-left corner (matching run-001.png).
    if (stampText && r.w > 40) {
      const teal = readCssVar("--teal", "#1FA795");
      ctx.font = '600 12px "Sarabun", ui-sans-serif, system-ui, sans-serif';
      const label = `✓ ${stampText}`;
      const textW = ctx.measureText(label).width;
      const desiredW = textW + 18;
      // Anchor to image corner when it fits comfortably, otherwise shift left so text never squishes.
      const sx = desiredW <= r.w - 16 ? r.x + 10 : Math.max(10, Math.min(r.x + 10, w - desiredW - 10));
      const pillW = Math.min(w - sx - 10, desiredW);
      const pillH = 24;
      const sy = r.y + 10;

      ctx.fillStyle = teal;
      ctx.beginPath();
      ctx.roundRect(sx, sy, pillW, pillH, 6);
      ctx.fill();

      ctx.fillStyle = "#FFFFFF";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, sx + 9, sy + pillH / 2 + 0.5, pillW - 16);
    }
  }, [photo, tint, stampText, size]);

  return (
    <div ref={stageRef} className="process-media-stage">
      <canvas ref={canvasRef} className="process-media-canvas" role="img" aria-label={alt} />
    </div>
  );
}

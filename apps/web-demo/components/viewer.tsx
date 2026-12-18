import { useEffect, useRef, useState, type PointerEvent } from "react";
import type { I18nKey } from "../lib/i18n";
import { studio, type Backdrop, type OrbitPreset } from "../lib/session";
import { useStudio, useT } from "../lib/use-studio";

const PRESETS: Array<[OrbitPreset, I18nKey]> = [
  ["iso", "viewer.iso"],
  ["front", "viewer.front"],
  ["top", "viewer.top"],
  ["side", "viewer.side"],
];

const BACKDROPS: Array<[Backdrop, I18nKey]> = [
  ["studio", "bg.studio"],
  ["daylight", "bg.daylight"],
  ["paper", "bg.paper"],
];

const on = (active: boolean) => `ribbon-btn${active ? " active" : ""}`;

/** Live view of the model, beside its photos or from any side. */
export function Viewer() {
  const t = useT();
  const mode = useStudio((s) => s.mode);
  const views = useStudio((s) => s.model?.views ?? 0);
  const backdrop = useStudio((s) => s.backdrop);
  const photo = useRef<HTMLCanvasElement>(null);
  const render = useRef<HTMLCanvasElement>(null);
  const orbit = useRef<HTMLCanvasElement>(null);

  useEffect(
    () => studio.mountViewer({ photo: photo.current!, render: render.current!, orbit: orbit.current! }),
    []
  );

  useEffect(() => {
    if (mode !== "compare") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      studio.stepView(e.key === "ArrowLeft" ? -1 : 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode]);

  return (
    <div className="viewer-stage">
      <div className="ribbon-bar">
        <div className="ribbon-group">
          <button className={on(mode === "compare")} type="button" onClick={() => studio.setMode("compare")}>
            {t("viewer.mode.compare")}
          </button>
          <button className={on(mode === "orbit")} type="button" onClick={() => studio.setMode("orbit")}>
            {t("viewer.mode.orbit")}
          </button>
        </div>
        {mode === "compare" ? <CompareTools views={views} /> : <OrbitTools />}
        <div className="ribbon-group ribbon-right">
          <span className="ribbon-label">{t("viewer.backdrop")}</span>
          {BACKDROPS.map(([id, key]) => (
            <button key={id} className={on(backdrop === id)} type="button" onClick={() => studio.setBackdrop(id)}>
              {t(key)}
            </button>
          ))}
        </div>
      </div>

      <div className={`viewport-frame backdrop-${backdrop}`}>
        {views === 0 && (
          <div className="viewer-empty-overlay">
            <span>{t("viewer.empty")}</span>
          </div>
        )}
        <Compare shown={views > 0 && mode === "compare"} photo={photo} render={render} />
        <Orbit shown={views > 0 && mode === "orbit"} canvas={orbit} />
      </div>
    </div>
  );
}

function CompareTools({ views }: { views: number }) {
  const t = useT();
  const view = useStudio((s) => s.view);
  const layout = useStudio((s) => s.layout);
  return (
    <div className="ribbon-group">
      <button
        className="ribbon-btn"
        type="button"
        disabled={views === 0}
        title={t("viewer.prev_cam")}
        onClick={() => studio.stepView(-1)}
      >
        ◀
      </button>
      <label className="ribbon-slider-wrap">
        <span className="ribbon-label">{views === 0 ? "—" : t("viewer.view_n", view + 1, views)}</span>
        <input
          type="range"
          min={0}
          max={Math.max(0, views - 1)}
          value={view}
          disabled={views === 0}
          onChange={(e) => studio.setView(Number(e.target.value))}
        />
      </label>
      <button
        className="ribbon-btn"
        type="button"
        disabled={views === 0}
        title={t("viewer.next_cam")}
        onClick={() => studio.stepView(1)}
      >
        ▶
      </button>
      <span className="ribbon-sep" aria-hidden="true" />
      <button className={on(layout === "wipe")} type="button" onClick={() => studio.setLayout("wipe")}>
        {t("viewer.layout.wipe")}
      </button>
      <button className={on(layout === "split")} type="button" onClick={() => studio.setLayout("split")}>
        {t("viewer.layout.split")}
      </button>
    </div>
  );
}

function OrbitTools() {
  const t = useT();
  const autoRotate = useStudio((s) => s.autoRotate);
  return (
    <div className="ribbon-group">
      <button className="ribbon-btn" type="button" onClick={() => studio.setOrbit("iso")}>
        {t("viewer.reset")}
      </button>
      <span className="ribbon-sep" aria-hidden="true" />
      {PRESETS.map(([id, key]) => (
        <button key={id} className="ribbon-btn" type="button" onClick={() => studio.setOrbit(id)}>
          {t(key)}
        </button>
      ))}
      <span className="ribbon-sep" aria-hidden="true" />
      <button className={on(autoRotate)} type="button" onClick={studio.toggleAutoRotate}>
        {t("viewer.rotate")}
      </button>
    </div>
  );
}

type CanvasRef = React.RefObject<HTMLCanvasElement | null>;

function Compare({ shown, photo, render }: { shown: boolean; photo: CanvasRef; render: CanvasRef }) {
  const t = useT();
  const layout = useStudio((s) => s.layout);
  const view = useStudio((s) => s.view);
  const [split, setSplit] = useState(50);
  const size = shown ? studio.viewSize(view) : null;

  const drag = (e: PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width > 0) setSplit(Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)));
  };

  return (
    <div
      className={`compare-container compare-${layout}${shown ? "" : " hidden"}`}
      style={{
        ["--split" as string]: `${split.toFixed(1)}%`,
        aspectRatio: size ? `${size.width} / ${size.height}` : undefined,
      }}
      onPointerDown={(e) => {
        if (layout !== "wipe") return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag(e);
      }}
      onPointerMove={(e) => {
        if (layout === "wipe" && e.currentTarget.hasPointerCapture(e.pointerId)) drag(e);
      }}
    >
      <figure className="compare-layer compare-layer-render">
        <figcaption className="split-caption">{t("compare.render_caption")}</figcaption>
        <canvas ref={render} width={256} height={256} />
      </figure>
      <figure className="compare-layer compare-layer-gt">
        <figcaption className="split-caption">{t("compare.gt_caption")}</figcaption>
        <canvas ref={photo} width={256} height={256} />
      </figure>
      <div className="wipe-divider" aria-hidden="true">
        <div className="wipe-knob">
          <span className="wipe-arrow left">◀</span>
          <span className="wipe-arrow right">▶</span>
        </div>
        <span className="wipe-tag wipe-tag-left">{t("compare.photo")}</span>
        <span className="wipe-tag wipe-tag-right">{t("compare.model")}</span>
      </div>
      <div className="viewport-hud-bottom">{t("compare.hint")}</div>
    </div>
  );
}

function Orbit({ shown, canvas }: { shown: boolean; canvas: CanvasRef }) {
  const t = useT();

  // React's own wheel listener is passive, so it cannot keep the page from scrolling.
  useEffect(() => {
    const el = canvas.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      studio.zoomOrbit(Math.sign(e.deltaY));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [canvas]);

  return (
    <div className={`orbit-wrap${shown ? "" : " hidden"}`}>
      <canvas
        ref={canvas}
        id="orbitCanvas"
        width={400}
        height={400}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          studio.setOrbitDragging(true);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) studio.dragOrbit(e.movementX, e.movementY);
        }}
        onLostPointerCapture={() => studio.setOrbitDragging(false)}
      />
      <div className="viewport-hud-bottom">{t("orbit.hint")}</div>
    </div>
  );
}

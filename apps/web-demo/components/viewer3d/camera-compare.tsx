import { useLayoutEffect, useRef, type KeyboardEvent } from "react";
import { useT } from "../../lib/use-studio";
import { sharedViewer, type ShownCamera } from "./shared-viewer";

/** Closer to an edge than this there is no room for the label on that side. */
const LABEL_ROOM = 0.08;

/** What lies over the picture of the camera looked through: the divider, its labels and the hint. */
export function CameraCompare({ camera }: { camera: ShownCamera }) {
  const t = useT();
  const frame = useRef<HTMLDivElement>(null);
  const divider = useRef<HTMLDivElement>(null);

  // The divider follows the pointer without a render of the page.
  useLayoutEffect(() => {
    const place = () => {
      const { view } = sharedViewer;
      if (!view || !frame.current || !divider.current) return;
      const { style, dataset } = frame.current;
      for (const side of ["left", "top", "width", "height"] as const) style[side] = `${view.picture[side]}px`;
      style.setProperty("--split", String(view.split));
      dataset.room = view.split <= LABEL_ROOM ? "right" : view.split >= 1 - LABEL_ROOM ? "left" : "both";
      const percent = Math.round(view.split * 100);
      divider.current.setAttribute("aria-valuenow", String(percent));
      divider.current.setAttribute("aria-valuetext", `${t("viewer.compare.photo")} ${percent}%`);
    };
    place();
    return sharedViewer.subscribeView(place);
  }, [t]);

  /** On the divider itself the arrows move it; on the picture they change the camera. */
  const onKeyDown = (e: KeyboardEvent) => {
    const split = sharedViewer.view?.split ?? 0.5;
    const fine = e.shiftKey ? 0.1 : 0.02;
    const moves: Record<string, number> = {
      ArrowLeft: split - fine,
      ArrowDown: split - fine,
      ArrowRight: split + fine,
      ArrowUp: split + fine,
      PageDown: split - 0.1,
      PageUp: split + 0.1,
      Home: 0,
      End: 1,
    };
    if (e.key === "Escape") {
      sharedViewer.leaveCamera();
      sharedViewer.focus();
    } else if (e.key in moves) sharedViewer.setSplit(moves[e.key]);
    else return;
    e.preventDefault();
  };

  if (camera.status === "round") {
    return (
      <span className="viewer-compare-label viewer-compare-missing" role="status">
        {t("viewer.compare.round")}
      </span>
    );
  }
  return (
    <div ref={frame} className="viewer-compare" hidden={!camera.arrived}>
      <div
        ref={divider}
        className="viewer-divider"
        role="slider"
        tabIndex={0}
        aria-label={t("viewer.compare")}
        aria-valuemin={0}
        aria-valuemax={100}
        onKeyDown={onKeyDown}
      >
        <span className="viewer-compare-label viewer-compare-photo">{t("viewer.compare.photo")}</span>
        <svg className="viewer-divider-knob" viewBox="-14 -14 28 28" aria-hidden="true">
          <circle r="13" />
          <path d="M-8 0l5-4.5v9zM8 0l-5-4.5v9z" />
        </svg>
        <span className="viewer-compare-label viewer-compare-model">{t("viewer.compare.model")}</span>
      </div>
      {camera.status === "loading" && <span className="viewer-compare-label viewer-compare-loading">…</span>}
      {camera.status === "missing" && (
        <span className="viewer-compare-label viewer-compare-missing" role="status">
          {t("viewer.compare.missing")}
          {camera.name && `: ${camera.name}`}
        </span>
      )}
      <span className="viewer-compare-label viewer-compare-hint">{t("viewer.compare.hint")}</span>
    </div>
  );
}

interface CameraCardProps {
  camera: ShownCamera;
  /** Show the photo by itself, with what was found in it. */
  onOpenPhoto?: (photo: number) => void;
}

/** The name of the camera looked through, and the ways on from it. */
export function CameraCard({ camera, onOpenPhoto }: CameraCardProps) {
  const t = useT();
  return (
    <div className="viewer-camera-card" role="group" aria-label={t("viewer.camera")}>
      <div className="viewer-camera-name" aria-live="polite" title={camera.name ?? undefined}>
        {camera.name ?? `#${camera.photo + 1}`}
      </div>
      <div className="viewer-camera-actions">
        {([[-1, "viewer.camera.prev", "◀"], [1, "viewer.camera.next", "▶"]] as const).map(([by, key, sign]) => (
          <button key={by} className="btn-subtle btn-xs" type="button" title={t(key)} aria-label={t(key)} onClick={() => sharedViewer.step(by)}>
            {sign}
          </button>
        ))}
        {onOpenPhoto && camera.name && (
          <button className="btn-subtle btn-xs" type="button" onClick={() => onOpenPhoto(camera.photo)}>
            {t("viewer.camera.open")}
          </button>
        )}
        <button
          className="btn-subtle btn-xs"
          type="button"
          onClick={() => {
            sharedViewer.leaveCamera();
            // This button goes away.
            sharedViewer.focus();
          }}
        >
          {t("viewer.camera.free")}
        </button>
      </div>
    </div>
  );
}

import { useEffect, useRef, type ReactNode } from "react";
import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { CameraCard, CameraCompare } from "./camera-compare";
import { sharedViewer, useSharedViewer } from "./shared-viewer";
import { ViewerToolbar } from "./viewer-toolbar";

export interface SceneViewProps {
  /** Show the toolbar: tools, views, layers, display. */
  toolbar?: boolean;
  /** Adds a button to the card of the camera looked through; gets an index into `jobLog.photos`. */
  onOpenPhoto?: (photo: number) => void;
  /** Shown over the picture, below the toolbar: labels, cards, messages. */
  children?: ReactNode;
}

/**
 * The 3D view of the running job: cameras and points while they are placed, then the splats as they
 * train. A click on a camera looks through it and compares the model with its photo. The view fills
 * its parent and reads `jobLog` itself.
 */
export function SceneView({ toolbar = false, onOpenPhoto, children }: SceneViewProps) {
  const t = useT();
  const { options, failed, device, camera } = useSharedViewer();
  const backdrop = useStudio((s) => s.backdrop);
  const picture = useRef<HTMLDivElement>(null);
  const through = camera !== null;

  useEffect(() => sharedViewer.show(picture.current!), []);
  // Training hands out its splats only while somebody looks.
  useEffect(() => studio.watchScene(), []);
  useEffect(() => sharedViewer.setOptions({ backdrop }), [backdrop]);
  useEffect(() => {
    const hint = through ? t("viewer.compare.hint") : `${t(`viewer.${options.tool}.hint`)} · ${t("viewer.keys")}`;
    sharedViewer.describe(`${t("viewer.canvas")}. ${hint}`);
  }, [t, options.tool, through]);

  return (
    <div className="viewer-scene">
      {toolbar && <ViewerToolbar />}
      <div className="viewer-picture">
        <div className="viewer-canvas-place" ref={picture} />
        {children}
        {camera && <CameraCompare camera={camera} />}
        {camera && <CameraCard camera={camera} onOpenPhoto={onOpenPhoto} />}
        {failed && <Problem text={t("viewer.failed")} />}
        {device === "lost" && <p className="viewer-message viewer-message-cover" role="status">{t("viewer.device.lost")}</p>}
        {device === "stopped" && <Problem text={t("viewer.device.stopped")} />}
      </div>
    </div>
  );
}

function Problem({ text }: { text: string }) {
  const t = useT();
  return (
    <div className="viewer-message viewer-message-cover" role="alert">
      <p>{text}</p>
      <button className="btn-primary btn-sm" type="button" onClick={() => sharedViewer.retry()}>
        {t("viewer.retry")}
      </button>
    </div>
  );
}

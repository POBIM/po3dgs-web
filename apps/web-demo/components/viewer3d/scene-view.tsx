import { useEffect, useRef, type ReactNode } from "react";
import { studio } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { sharedViewer, useSharedViewer } from "./shared-viewer";
import { ViewerToolbar } from "./viewer-toolbar";

export interface SceneViewProps {
  /** Show the toolbar: tools, views, layers, display. */
  toolbar?: boolean;
  /** A camera was clicked. */
  onPick?: (camera: number | null) => void;
  /** Shown over the picture, below the toolbar: labels, cards, messages. */
  children?: ReactNode;
}

/**
 * The 3D view of the running job: cameras and points while they are placed, then the splats as they
 * train. It fills its parent and reads `jobLog` itself.
 */
export function SceneView({ toolbar = false, onPick, children }: SceneViewProps) {
  const t = useT();
  const { options, failed } = useSharedViewer();
  const backdrop = useStudio((s) => s.backdrop);
  const picture = useRef<HTMLDivElement>(null);
  const pick = useRef(onPick);

  useEffect(() => {
    pick.current = onPick;
  }, [onPick]);
  useEffect(() => sharedViewer.show(picture.current!, (camera) => pick.current?.(camera)), []);
  // Training hands out its splats only while somebody looks.
  useEffect(() => studio.watchScene(), []);
  useEffect(() => sharedViewer.setOptions({ backdrop }), [backdrop]);
  useEffect(
    () => sharedViewer.describe(`${t("viewer.canvas")}. ${t(`viewer.${options.tool}.hint`)} · ${t("viewer.keys")}`),
    [t, options.tool]
  );

  return (
    <div className="viewer-scene">
      {toolbar && <ViewerToolbar />}
      <div className="viewer-picture">
        <div className="viewer-canvas-place" ref={picture} />
        {failed && (
          <p className="viewer-message" role="alert">
            {t("viewer.failed")}
          </p>
        )}
        {children}
      </div>
    </div>
  );
}

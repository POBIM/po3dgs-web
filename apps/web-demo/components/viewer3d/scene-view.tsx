export interface SceneViewProps {
  /** Show the toolbar: tools, views, layers, display. */
  toolbar?: boolean;
  /** A camera was clicked. */
  onPick?: (camera: number | null) => void;
}

/**
 * The 3D view of the running job: cameras and points while they are placed, then the splats as they
 * train. It fills its parent and reads `jobLog` itself.
 */
export function SceneView(_props: SceneViewProps) {
  return <div className="viewer-scene" />;
}

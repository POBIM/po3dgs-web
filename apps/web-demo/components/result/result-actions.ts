import type { SplatFormat } from "@po3dgs/web-sdk";
import { useJobLog } from "../../lib/job-log";
import { studio } from "../../lib/session";
import { useStudio } from "../../lib/use-studio";
import { sharedViewer } from "../viewer3d/shared-viewer";

/** What can be done with the model on show. An action that is left out gets no button. */
export interface ResultActions {
  /** Leave out nearly transparent splats. */
  reduceDust?: () => Promise<void>;
  exportModel?: (format: SplatFormat) => Promise<void>;
  exportColmap?: () => void;
  /** Go on with training that has not reached its end. */
  continueTraining?: () => void;
  /** Train again from the saved cameras. */
  retrain?: () => Promise<void>;
  /** The current 3D view as a picture, to keep in the report. */
  captureView?: () => Promise<Blob>;
}

export function useResultActions(): ResultActions {
  const model = useStudio((s) => s.model !== null);
  const unfinished = useStudio((s) => s.model !== null && s.model.step < s.model.total);
  const opened = useStudio((s) => s.opened !== null);
  const running = useStudio((s) => s.lifecycle === "sfm" || s.lifecycle === "training" || s.lifecycle === "paused");
  const dustFree = useStudio((s) => s.dustFree);
  const saved = useStudio((s) => s.project !== null);
  const cameras = useStudio((s) => s.sfm !== null);
  const { map, splats } = useJobLog();
  const exportable = model || opened;
  return {
    reduceDust: exportable && !running && !dustFree ? studio.reduceDust : undefined,
    exportModel: exportable ? studio.exportModel : undefined,
    exportColmap: cameras ? studio.exportColmap : undefined,
    continueTraining: unfinished ? () => studio.navigate("process") : undefined,
    retrain: saved && !running ? studio.retrain : undefined,
    captureView: map || splats ? () => sharedViewer.capture() : undefined,
  };
}

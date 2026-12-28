import type { jobLog, LoadingEvent, StepTiming } from "../../lib/job-log";
import type { Translate } from "../../lib/use-studio";

const megabytes = (bytes: number) => Math.round(bytes / 1e6).toLocaleString();

/** The step at work. */
export const runningStep = (steps: readonly StepTiming[]): StepTiming | undefined => steps.find((s) => s.ended === null);

/**
 * What a job without a model does right now, where the strip of steps does not tell: while photos are
 * taken from a video, and while a step waits for something to load. Null while the strip tells it.
 */
export function activityOf(log: typeof jobLog, t: Translate): string | null {
  const running = runningStep(log.steps);
  const awaited = (what: LoadingEvent["what"]) => {
    const it = log.loading.get(what);
    return it && it.done < it.total ? it : null;
  };
  if (running?.step === "frames") {
    return running.total > 0
      ? t("proc.now.frames", running.done.toLocaleString(), running.total.toLocaleString())
      : t("proc.now.reading");
  }
  if (running?.step === "masks") {
    const model = awaited("masks");
    return model && t("proc.now.masks", megabytes(model.done), megabytes(model.total));
  }
  if (running?.step === "depth") {
    const model = awaited("depth");
    return model && t("proc.now.depth", megabytes(model.done), megabytes(model.total));
  }
  if (running) return null;

  const photos = log.loading.get("photos");
  if (photos) return t("proc.now.photos", photos.done.toLocaleString(), photos.total.toLocaleString());
  if (log.steps.some((s) => s.step === "export")) return t("proc.now.training");
  const model = awaited("matcher");
  if (model) return t("proc.now.matcher", megabytes(model.done), megabytes(model.total));
  return log.steps.some((s) => s.step === "features") ? null : t("proc.now.preparing");
}

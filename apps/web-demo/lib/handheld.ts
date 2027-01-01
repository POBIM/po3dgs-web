/**
 * What a job needs on a phone or tablet: a screen that stays on, because the browser stops a page
 * behind a dark one, and a note of how far it came, because the browser may end the page for its
 * memory and start it anew without telling it why.
 */
import { HANDHELD } from "@po3dgs/web-sdk";

const JOB_KEY = "po3dgs.web.job.v1";

interface WakeLock {
  released: boolean;
  release(): Promise<void>;
}

let working = false;
let lock: WakeLock | null = null;

async function stayOn(): Promise<void> {
  if (!working || document.hidden || (lock && !lock.released)) return;
  try {
    const { wakeLock } = navigator as unknown as { wakeLock?: { request(type: "screen"): Promise<WakeLock> } };
    lock = (await wakeLock?.request("screen")) ?? null;
    if (!working) await lock?.release();
  } catch {
    // The browser may refuse, e.g. when the battery is low.
  }
}

/** Tell of every step of a job, and of its end with null. */
export function noteJob(step: string | null): void {
  if (!HANDHELD) return;
  const began = step !== null && !working;
  working = step !== null;
  try {
    if (step === null) localStorage.removeItem(JOB_KEY);
    else localStorage.setItem(JOB_KEY, step);
  } catch {
    // Without storage there is no note.
  }
  if (began) void stayOn();
  if (!working) void lock?.release().catch(() => undefined);
}

/** The step at which the browser ended the page the last time, once; null when it did not. */
export function endedAt(): string | null {
  if (!HANDHELD) return null;
  // The browser lets go of the lock whenever the page is hidden.
  document.addEventListener("visibilitychange", () => void stayOn());
  // Who leaves the page ends the job, too, and knows it.
  addEventListener("pagehide", () => noteJob(null));
  try {
    const step = localStorage.getItem(JOB_KEY);
    localStorage.removeItem(JOB_KEY);
    return step;
  } catch {
    return null;
  }
}

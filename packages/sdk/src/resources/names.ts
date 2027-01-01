// SPDX-License-Identifier: MIT
/** How the page and its workers find each other to measure what they use. */
import { HANDHELD, HANDHELD_MARK } from "./device";
import type { ThreadUsage } from "./usage";

/** The page asks here, and every worker of the app answers. */
export const ASK_CHANNEL = "po3dgs-usage-ask";
export const ANSWER_CHANNEL = "po3dgs-usage-answer";

export interface UsageAsk {
  page: string;
}

export interface UsageAnswer {
  page: string;
  worker: string;
  usage: ThreadUsage;
}

/** The name to start a worker with, so that its use counts for this page only and it knows the kind of device. */
export const workerName = (kind: string) => `po3dgs-${kind}@${PAGE_ID}${HANDHELD ? HANDHELD_MARK : ""}`;

/** The page that started a worker; null for a worker without a `workerName`. */
export const pageOf = (name: string) => /^po3dgs-.*@(\w+)(?:-handheld)?$/.exec(name)?.[1] ?? null;

/** This page, as opposed to the same app in another tab. The workers of a worker belong to its page. */
export const PAGE_ID = pageOf((globalThis as { name?: string }).name ?? "") ?? Math.random().toString(36).slice(2);

/** A lock each worker holds for as long as it lives, because a busy worker cannot answer. */
export const lifeLock = (worker: string) => `po3dgs-worker-${worker}`;

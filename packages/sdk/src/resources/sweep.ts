// SPDX-License-Identifier: MIT
/**
 * Every command for the graphics card leaves small objects behind. Safari keeps some kilobytes of
 * graphics memory for each until it looks for what is no longer used, which it does by the size of the
 * objects alone: too late by gigabytes when a model is trained.
 */

/** Every browser on an iPhone or iPad is Safari inside, and says so without the name of Chrome. */
export const isWebKit = (userAgent: string): boolean => /AppleWebKit/.test(userAgent) && !/Chrome|Chromium/.test(userAgent);

const WEBKIT = typeof navigator !== "undefined" && isWebKit(navigator.userAgent ?? "");
/** Memory that is asked for and let go again. It is never written to, so it takes no room. */
const PIECE = 32 * 2 ** 20;

/**
 * To call now and then in long work on the graphics card: has Safari look sooner. `pieces` should grow
 * with what the work before left behind. Other browsers need no reminder.
 */
export function sweep(pieces = 1): void {
  if (!WEBKIT) return;
  try {
    for (let i = 0; i < pieces; i++) void new ArrayBuffer(PIECE);
  } catch {
    // No room even to ask: then Safari looks by itself.
  }
}

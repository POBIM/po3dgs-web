// SPDX-License-Identifier: MIT
/**
 * Whether this is a phone or tablet. Browsers end a page there that takes much memory, without a
 * word to it, and the page starts anew. So models are loaded one after the other there, and fewer
 * photos are open at once. None of that changes a result.
 */

interface Device {
  userAgent: string;
  maxTouchPoints?: number;
  userAgentData?: { mobile: boolean };
}

/** An iPad says that it is a Mac, but Macs have no touch screen. */
export const isHandheld = ({ userAgent, maxTouchPoints = 0, userAgentData }: Device): boolean =>
  userAgentData?.mobile === true || /iPhone|iPad|iPod|Android/.test(userAgent) || (/Macintosh/.test(userAgent) && maxTouchPoints > 1);

/** At the end of the name of a worker, which cannot find out on an iPad. */
export const HANDHELD_MARK = "-handheld";

export const HANDHELD: boolean = "DedicatedWorkerGlobalScope" in globalThis
  ? (globalThis as unknown as { name: string }).name.endsWith(HANDHELD_MARK)
  : typeof navigator !== "undefined" && isHandheld(navigator as Device);

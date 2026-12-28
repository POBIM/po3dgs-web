/** How often the 3D view gets new splats while they train. */

/** At most this often, */
const LEAST_MS = 2000;
/** and copying them out takes at most this share of the time. */
const SHARE = 0.03;
/**
 * A copy also waits for what the graphics card had to do before it, and the first one for the shaders
 * of the training to be built. That is no work of its own, so it must not keep the view back: past
 * this long the number of splats alone tells what a copy costs.
 */
const MOST_MS = 4000;
const MOST_MS_PER_SPLAT = 0.003;

/** Milliseconds from a copy of `splats` splats that took `took` to the next one. */
export const restAfterCopy = (took: number, splats: number): number =>
  Math.min(Math.max(LEAST_MS, took / SHARE), Math.max(MOST_MS, splats * MOST_MS_PER_SPLAT));

// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app, src/viewer/sort.rs (f4d9086); see NOTICE.
/**
 * Puts points in order from far to near, for blending one over the other.
 *
 * An exact radix sort of the depths as 32-bit floats, as in the desktop viewer: with depths cut to
 * a few steps, one far outlier would push all near surfaces into the same step.
 */
export class DepthSorter {
  private keys = new Uint32Array(0);
  private keys2 = new Uint32Array(0);
  private order2 = new Uint32Array(0);
  private counts = [new Uint32Array(2048), new Uint32Array(2048), new Uint32Array(1024)] as const;

  /** `positions` holds x, y and z of each point. Where the eye stands does not change the order. */
  sort(positions: Float32Array, [x, y, z]: readonly [number, number, number], order: Uint32Array): void {
    const n = order.length;
    if (this.keys.length < n) {
      this.keys = new Uint32Array(n);
      this.keys2 = new Uint32Array(n);
      this.order2 = new Uint32Array(n);
    }
    const { keys, keys2, order2 } = this;
    const [low, middle, high] = this.counts;
    low.fill(0);
    middle.fill(0);
    high.fill(0);

    const depths = new Float32Array(keys.buffer, 0, n);
    for (let i = 0, p = 0; i < n; i++, p += 3) {
      depths[i] = positions[p] * x + positions[p + 1] * y + positions[p + 2] * z;
    }
    for (let i = 0; i < n; i++) {
      const bits = keys[i];
      // Unsigned order of the keys = depths from large to small.
      const key = bits >>> 31 ? bits : bits ^ 0x7fffffff;
      keys[i] = key;
      low[key & 2047]++;
      middle[(key >>> 11) & 2047]++;
      high[key >>> 22]++;
    }
    for (const counts of this.counts) {
      let sum = 0;
      for (let i = 0; i < counts.length; i++) {
        const here = counts[i];
        counts[i] = sum;
        sum += here;
      }
    }
    // The keys travel with the indices: looking them up would jump around in memory.
    for (let i = 0; i < n; i++) {
      const key = keys[i];
      const to = low[key & 2047]++;
      keys2[to] = key;
      order2[to] = i;
    }
    for (let i = 0; i < n; i++) {
      const key = keys2[i];
      const to = middle[(key >>> 11) & 2047]++;
      keys[to] = key;
      order[to] = order2[i];
    }
    order2.set(order);
    for (let i = 0; i < n; i++) order[high[keys[i] >>> 22]++] = order2[i];
  }
}

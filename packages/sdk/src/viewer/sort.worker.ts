// SPDX-License-Identifier: MIT
import "../resources/probe";
import { DepthSorter } from "./sort";

type Forward = readonly [number, number, number];
export type SortRequest =
  | { type: "cloud"; cloud: number; positions: Float32Array }
  | { type: "drop"; cloud: number }
  /** `order` is the array of an earlier answer, to use again. */
  | { type: "sort"; ticket: number; cloud: number; forward: Forward; order: Uint32Array<ArrayBuffer> | null };
/** The order from far to near, or null when the cloud is no longer there. */
export interface SortResponse {
  ticket: number;
  order: Uint32Array<ArrayBuffer> | null;
}

const scope = self as unknown as {
  onmessage: (event: MessageEvent<SortRequest>) => void;
  postMessage(message: SortResponse, transfer: Transferable[]): void;
};

const clouds = new Map<number, Float32Array>();
const sorter = new DepthSorter();

scope.onmessage = ({ data }) => {
  if (data.type === "cloud") clouds.set(data.cloud, data.positions);
  else if (data.type === "drop") clouds.delete(data.cloud);
  else {
    const positions = clouds.get(data.cloud);
    if (!positions) return scope.postMessage({ ticket: data.ticket, order: null }, []);
    const count = positions.length / 3;
    const order = data.order?.length === count ? data.order : new Uint32Array(count);
    sorter.sort(positions, data.forward, order);
    scope.postMessage({ ticket: data.ticket, order }, [order.buffer]);
  }
};

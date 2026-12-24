// SPDX-License-Identifier: MIT
/** Straightens all photos of a model in a few threads. */
import type { undistort } from "../../pkg-pomap/pomap_wasm.js";
import { workerName } from "../resources/names";
import { WorkerPool, photoWorkers } from "../resources/pool";
import { Straightener, type StraightPhoto, type StraightenAnswer, type StraightenRequest } from "./straighten";

/**
 * All of them in their order, in threads of their own because the caller's is busy with the last
 * points. Where these do not start it does the work itself, with `bend`.
 */
export async function straightenAll(requests: StraightenRequest[], bend: typeof undistort, onPhoto: () => void): Promise<StraightPhoto[]> {
  const count = photoWorkers(requests.length);
  const make = () => new Worker(new URL("./straighten.worker.ts", import.meta.url), { type: "module", name: workerName("photos") });
  const workers = new WorkerPool<StraightenRequest, StraightenAnswer>(requests.length ? count : 0, make);
  const here = new Straightener(bend);
  const out: StraightPhoto[] = [];
  let asked = 0;
  const some = async () => {
    while (asked < requests.length) {
      const i = asked++;
      const answer = (await workers.ask(requests[i])) ?? { photo: await here.straighten(requests[i]) };
      if ("error" in answer) throw answer.error;
      out[i] = answer.photo;
      onPhoto();
    }
  };
  try {
    await Promise.all(Array.from({ length: count }, some));
  } finally {
    workers.dispose();
  }
  return out;
}

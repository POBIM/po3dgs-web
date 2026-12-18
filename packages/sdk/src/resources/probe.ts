// SPDX-License-Identifier: MIT
/** Imported first by every worker of the SDK, to measure what it uses for the `ResourceMonitor`. */
import { ANSWER_CHANNEL, ASK_CHANNEL, lifeLock, pageOf, type UsageAnswer, type UsageAsk } from "./names";
import { usage } from "./usage";

if ("DedicatedWorkerGlobalScope" in globalThis && typeof BroadcastChannel !== "undefined") {
  const worker = Math.random().toString(36).slice(2);
  const page = pageOf(self.name);
  void navigator.locks?.request(lifeLock(worker), () => new Promise(() => {}));

  const answers = new BroadcastChannel(ANSWER_CHANNEL);
  new BroadcastChannel(ASK_CHANNEL).onmessage = ({ data }: MessageEvent<UsageAsk>) => {
    if (page && page !== data.page) return;
    usage.watch();
    answers.postMessage({ page: data.page, worker, usage: usage.read() } satisfies UsageAnswer);
  };
  usage.watch();
}

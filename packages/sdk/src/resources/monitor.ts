// SPDX-License-Identifier: MIT
import { ANSWER_CHANNEL, ASK_CHANNEL, PAGE_ID, lifeLock, type UsageAnswer, type UsageAsk } from "./names";
import { Thread, makeSample } from "./sample";
import type { ResourceMonitor, ResourceSample } from "./types";
import { usage } from "./usage";

const PERIOD_MS = 1000;
/** Workers that are not at work answer within a few milliseconds. */
const ANSWER_MS = 100;

/** Not in TypeScript's library yet. */
interface PressureObserverLike {
  observe(source: "cpu", options: { sampleInterval: number }): Promise<void>;
  disconnect(): void;
}
type PressureState = NonNullable<ResourceSample["cpu"]["pressure"]>;
type PressureObserverClass = new (onChange: (records: Array<{ state: PressureState }>) => void) => PressureObserverLike;

const time = () => performance.timeOrigin + performance.now();

class Monitor implements ResourceMonitor {
  latest: ResourceSample | null = null;
  private listeners = new Set<() => void>();
  /** Set while samples are taken; a new object for every start. */
  private run: { stop(): void } | null = null;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    if (this.listeners.size === 1) document.addEventListener("visibilitychange", this.toggle);
    this.toggle();
    return () => {
      this.listeners.delete(listener);
      if (this.listeners.size === 0) document.removeEventListener("visibilitychange", this.toggle);
      this.toggle();
    };
  };

  private toggle = (): void => {
    const wanted = this.listeners.size > 0 && !document.hidden;
    if (wanted) this.run ??= this.start();
    else {
      this.run?.stop();
      this.run = null;
    }
  };

  private start(): { stop(): void } {
    usage.watch();
    const page = new Thread(usage.read());
    const workers = new Map<string, Thread>();
    const answered = new Set<string>();
    let stopped = false;
    let timer = 0;
    let last: number | null = null;
    let pressure: PressureState | null = null;

    const asks = new BroadcastChannel(ASK_CHANNEL);
    const answers = new BroadcastChannel(ANSWER_CHANNEL);
    answers.onmessage = ({ data }: MessageEvent<UsageAnswer>) => {
      if (data.page !== PAGE_ID) return;
      answered.add(data.worker);
      const known = workers.get(data.worker);
      if (known) known.usage = data.usage;
      else workers.set(data.worker, new Thread(data.usage));
    };

    const Pressure = (globalThis as { PressureObserver?: PressureObserverClass }).PressureObserver;
    const observer = Pressure && new Pressure((records) => (pressure = records[records.length - 1].state));
    observer?.observe("cpu", { sampleInterval: PERIOD_MS }).catch(() => undefined);

    const ask = () => {
      usage.watch();
      answered.clear();
      const asked = time();
      asks.postMessage({ page: PAGE_ID } satisfies UsageAsk);
      timer = window.setTimeout(() => void publish(asked), ANSWER_MS);
    };

    const publish = async (asked: number) => {
      for (const [id, thread] of workers) thread.silent = answered.has(id) ? 0 : thread.silent + 1;
      const silent = [...workers].filter(([, thread]) => thread.silent > 0);
      if (silent.length > 0) {
        // Those at work cannot answer; those that have ended never will.
        const held = (await navigator.locks?.query())?.held?.map((lock) => lock.name);
        if (stopped) return;
        for (const [id, { silent }] of [...workers]) {
          if (held ? silent > 0 && !held.includes(lifeLock(id)) : silent > 2) workers.delete(id);
        }
      }
      page.usage = usage.read();
      const threads = [page, ...workers.values()];
      for (const thread of threads) thread.update();
      const gib = (navigator as { deviceMemory?: number }).deviceMemory;
      this.latest = {
        at: performance.now(),
        ...makeSample(threads, last === null ? null : [last, asked], {
          cores: navigator.hardwareConcurrency || null,
          memory: gib ? gib * 1024 ** 3 : null,
          pressure,
        }),
      };
      last = asked;
      timer = window.setTimeout(ask, PERIOD_MS - ANSWER_MS);
      for (const listener of this.listeners) listener();
    };

    ask();
    return {
      stop() {
        stopped = true;
        window.clearTimeout(timer);
        asks.close();
        answers.close();
        observer?.disconnect();
      },
    };
  }
}

/** What this app uses of the computer, in all its threads. */
export const resourceMonitor: ResourceMonitor = new Monitor();

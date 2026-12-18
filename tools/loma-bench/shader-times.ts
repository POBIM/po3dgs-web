// SPDX-License-Identifier: Apache-2.0
// Times every compute shader by putting each dispatch in its own pass with GPU timestamps.
// onnxruntime-web's WebGPU provider keeps its own profile in a file that a page cannot read.

/* eslint-disable @typescript-eslint/no-explicit-any */
const g = globalThis as any;
const CAPACITY = 1024; // timestamps per query set

/** Patches WebGPU before any device is opened; `report` lists the shaders by total time. */
export function timeShaders() {
  const totals = new Map<string, { ms: number; calls: number }>();
  const names = new WeakMap<object, string>();
  const pending: Promise<void>[] = [];
  const free: any[] = []; // Metal allows few query sets at a time: make them when needed, reuse them

  const requestDevice = g.GPUAdapter.prototype.requestDevice;
  g.GPUAdapter.prototype.requestDevice = function (d: any) {
    return requestDevice.call(this, { ...d, requiredFeatures: [...(d.requiredFeatures ?? []), "timestamp-query"] });
  };
  const device = g.GPUDevice.prototype;
  for (const method of ["createComputePipeline", "createComputePipelineAsync"]) {
    const original = device[method];
    device[method] = function (d: any) {
      const made = original.call(this, d);
      const name = (pipeline: object) => (names.set(pipeline, d.label || d.compute.module.label || "unnamed"), pipeline);
      return made instanceof Promise ? made.then(name) : name(made);
    };
  }
  const createCommandEncoder = device.createCommandEncoder;
  device.createCommandEncoder = function (d: any) {
    const encoder = createCommandEncoder.call(this, d);
    let querySet: any;
    const labels: string[] = [];
    const begin = encoder.beginComputePass.bind(encoder);
    const finish = encoder.finish.bind(encoder);
    encoder.beginComputePass = () => {
      let pipeline: any;
      const groups = new Map<number, any[]>();
      const dispatch = (method: string) => (...args: any[]) => {
        const k = labels.length * 2;
        const timed = k + 1 < CAPACITY;
        querySet ??= free.pop() ?? this.createQuerySet({ type: "timestamp", count: CAPACITY });
        const pass = begin(timed ? { timestampWrites: { querySet, beginningOfPassWriteIndex: k, endOfPassWriteIndex: k + 1 } } : undefined);
        if (timed) labels.push(names.get(pipeline) ?? "unnamed");
        pass.setPipeline(pipeline);
        for (const group of groups.values()) pass.setBindGroup(...group);
        pass[method](...args);
        pass.end();
      };
      return {
        setPipeline: (p: any) => (pipeline = p),
        setBindGroup: (...args: any[]) => groups.set(args[0], args),
        dispatchWorkgroups: dispatch("dispatchWorkgroups"),
        dispatchWorkgroupsIndirect: dispatch("dispatchWorkgroupsIndirect"),
        end: () => undefined,
      };
    };
    encoder.finish = (...args: any[]) => {
      if (labels.length === 0) return finish(...args);
      const size = labels.length * 16;
      const resolved = this.createBuffer({ size, usage: 0x200 | 0x4 }); // QUERY_RESOLVE | COPY_SRC
      const readable = this.createBuffer({ size, usage: 0x1 | 0x8 }); // MAP_READ | COPY_DST
      encoder.resolveQuerySet(querySet, 0, labels.length * 2, resolved, 0);
      encoder.copyBufferToBuffer(resolved, 0, readable, 0, size);
      const read = async () => {
        await this.queue.onSubmittedWorkDone();
        await readable.mapAsync(1);
        const stamps = new BigUint64Array(readable.getMappedRange());
        labels.forEach((label, k) => {
          const total = totals.get(label) ?? { ms: 0, calls: 0 };
          totals.set(label, { ms: total.ms + Number(stamps[2 * k + 1] - stamps[2 * k]) / 1e6, calls: total.calls + 1 });
        });
        for (const buffer of [readable, resolved]) buffer.destroy();
        free.push(querySet);
      };
      // After the caller has submitted the command buffer.
      pending.push(new Promise((ok) => setTimeout(ok)).then(read));
      return finish(...args);
    };
    return encoder;
  };

  /** Totals since the last call. */
  return async function report(): Promise<string[]> {
    await Promise.all(pending.splice(0));
    const rows = [...totals].sort((a, b) => b[1].ms - a[1].ms);
    totals.clear();
    const sum = rows.reduce((s, [, v]) => s + v.ms, 0);
    return [`${sum.toFixed(1)} ms in all`, ...rows.slice(0, 25).map(([k, v]) => `${v.ms.toFixed(1)} ms ${v.calls}x ${k}`)];
  };
}

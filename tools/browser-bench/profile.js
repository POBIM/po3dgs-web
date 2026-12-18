// Times every compute dispatch by splitting CubeCL's shared compute passes into one
// timestamped pass per dispatch, and counts the CPU-side WebGPU traffic. Splitting
// passes adds some GPU overhead, so compare kernels with each other, not with an
// unprofiled run.
export function installProfiler() {
  const names = new WeakMap();
  let kernels = new Map(), count = {}, device, free = [], current, inFlight = [];
  const bump = (k, n = 1) => { count[k] = (count[k] ?? 0) + n; };
  const CAP = 512;
  const wrap = (proto, name, make) => { const f = proto[name]; proto[name] = make(f); };

  wrap(GPUAdapter.prototype, "requestDevice", (f) => async function (desc = {}) {
    const features = new Set(desc.requiredFeatures ?? []);
    features.add("timestamp-query");
    device = await f.call(this, { ...desc, requiredFeatures: [...features] });
    return device;
  });
  const label = (d) => d.label || d.compute.entryPoint || "unnamed";
  wrap(GPUDevice.prototype, "createComputePipeline", (f) => function (d) {
    const t = performance.now(), p = f.call(this, d);
    names.set(p, label(d)); bump("pipelines"); bump("pipelineMs", performance.now() - t);
    return p;
  });
  wrap(GPUDevice.prototype, "createShaderModule", (f) => function (d) {
    bump("shaders"); bump("shaderKB", d.code.length / 1024);
    if (globalThis.__wgsl) globalThis.__wgsl.push(d.code);
    return f.call(this, d);
  });
  wrap(GPUDevice.prototype, "createBuffer", (f) => function (d) { bump("buffers"); bump("bufferMB", d.size / 1048576); return f.call(this, d); });
  wrap(GPUDevice.prototype, "createBindGroup", (f) => function (d) { bump("bindGroups"); return f.call(this, d); });

  const begin = GPUCommandEncoder.prototype.beginComputePass;
  const slot = () => {
    if (!current || current.used === CAP) {
      current = free.pop() ?? {
        set: device.createQuerySet({ type: "timestamp", count: CAP * 2 }),
        resolve: device.createBuffer({ size: CAP * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        read: device.createBuffer({ size: CAP * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
      current.used = 0; current.labels = [];
      inFlight.push(current);
    }
    return current;
  };
  GPUCommandEncoder.prototype.beginComputePass = function (desc) {
    const encoder = this, groups = [];
    let pipeline;
    const run = (method, args) => {
      const s = slot(), i = s.used++;
      s.labels.push(names.get(pipeline));
      bump("dispatches");
      const pass = begin.call(encoder, { timestampWrites: { querySet: s.set, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } });
      pass.setPipeline(pipeline);
      groups.forEach((g, k) => pass.setBindGroup(k, ...g));
      pass[method](...args);
      pass.end();
    };
    return {
      setPipeline: (p) => { pipeline = p; },
      setBindGroup: (k, ...g) => { groups[k] = g; },
      dispatchWorkgroups: (...a) => run("dispatchWorkgroups", a),
      dispatchWorkgroupsIndirect: (...a) => run("dispatchWorkgroupsIndirect", a),
      end() {}, pushDebugGroup() {}, popDebugGroup() {}, insertDebugMarker() {},
    };
  };

  const pending = new Set();
  wrap(GPUQueue.prototype, "submit", (f) => function (buffers) {
    bump("submits");
    const done = inFlight; inFlight = []; current = undefined;
    const list = [...buffers];
    if (done.length) {
      const e = device.createCommandEncoder();
      for (const s of done) {
        e.resolveQuerySet(s.set, 0, s.used * 2, s.resolve, 0);
        e.copyBufferToBuffer(s.resolve, 0, s.read, 0, s.used * 16);
      }
      list.push(e.finish());
    }
    f.call(this, list);
    for (const s of done) {
      const p = map.call(s.read, GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(s.read.getMappedRange());
        s.labels.forEach((name, i) => {
          const k = kernels.get(name) ?? { ms: 0, n: 0 };
          k.ms += Number(t[i * 2 + 1] - t[i * 2]) / 1e6; k.n++;
          kernels.set(name, k);
        });
        s.read.unmap(); free.push(s); pending.delete(p);
      });
      pending.add(p);
    }
  });
  wrap(GPUQueue.prototype, "writeBuffer", (f) => function (b, o, d, ...r) { bump("writes"); bump("writeMB", (r[1] ?? d.byteLength) / 1048576); return f.call(this, b, o, d, ...r); });
  const map = GPUBuffer.prototype.mapAsync;
  GPUBuffer.prototype.mapAsync = function (...a) {
    const t = performance.now(); bump("readbacks"); bump("readbackMB", this.size / 1048576);
    return map.apply(this, a).then((r) => { bump("readbackWaitMs", performance.now() - t); return r; });
  };

  return {
    reset() { kernels = new Map(); count = {}; },
    async report(steps) {
      await Promise.all(pending);
      const rows = [...kernels].map(([name, k]) => ({ name, ms: +(k.ms / steps).toFixed(3), n: +(k.n / steps).toFixed(2) })).sort((a, b) => b.ms - a.ms);
      const per = Object.fromEntries(Object.entries(count).map(([k, v]) => [k, +(v / steps).toFixed(2)]));
      return { gpuMs: +rows.reduce((s, r) => s + r.ms, 0).toFixed(1), per, kernels: rows };
    },
  };
}

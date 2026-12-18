// SPDX-License-Identifier: Apache-2.0
// Runs the SDK's LoMa frontend in headless Chrome on WebGPU and compares it with desktop POMap.
//
//   node tools/loma-bench/run.mjs --models <folder from convert.py> --job <desktop job folder>
//                                 [--frames all | 12,11,6] [--no-matcher-only] [--batch 1] [--repeat 1] [--json out.json] [--timeout s]
//                                 [--provider '{"preferredLayout":"NHWC"}'] [--profile] [--save <folder for the raw results>]
//
// The job folder is only read: source_images, masks, pomap/coarse/features and pomap/coarse/matches.
// All pairs that desktop matched among the chosen frames are compared.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import { compare, readFeatures } from "./compare.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i < 0 ? fallback : args[i + 1]; };
const models = resolve(opt("models"));
const folder = resolve(opt("job"));
const coarse = join(folder, "pomap/coarse");
const frames = opt("frames", "12,11,6,62,61,56,112,111,118,162,161,156");
const chromePath = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const set = {};
set.frames = frames !== "all" ? frames.split(",").map(Number)
  : readdirSync(join(coarse, "features")).flatMap((f) => f.match(/^body-(\d+)\.bin$/)?.[1] ?? []).map(Number).sort((a, b) => a - b);
set.pairs = JSON.parse(readFileSync(join(coarse, "matches/pair-plan.json"), "utf8")).pairs.filter((pair) => pair.every((id) => set.frames.includes(id)));
const desktop = new Map(set.frames.map((id) => [id, readFeatures(join(coarse, `features/body-${id}.bin`))]));
const saved = new Map();

/** The SDK's TypeScript as a browser module. Workers have no import maps, so paths are rewritten. */
const compile = (file) =>
  ts.transpileModule(readFileSync(file, "utf8"), { compilerOptions: { target: "ES2022", module: "ESNext" } }).outputText
    .replace(/from "onnxruntime-web\/webgpu"/g, 'from "/ort/ort.webgpu.bundle.min.mjs"')
    .replace(/from "(\.\.?\/[^"]+)"/g, 'from "$1.ts"');

function answer(path) {
  const [, kind, name = ""] = path.match(/^\/([^/]*)\/?(.*)$/);
  if (path === "/") return ["text/html", "<!doctype html><title>LoMa</title><link rel=\"icon\" href=\"data:,\">"];
  if (path.endsWith(".ts")) return ["text/javascript", compile(join(root, path))];
  if (kind === "ort") return [name.endsWith(".wasm") ? "application/wasm" : "text/javascript", readFileSync(join(root, "node_modules/onnxruntime-web/dist", basename(name)))];
  if (kind === "models") return ["application/octet-stream", readFileSync(join(models, basename(name)))];
  if (kind === "images") return ["image/jpeg", readFileSync(join(folder, "source_images", `frame_${name.padStart(6, "0")}.jpg`))];
  if (kind === "masks") return ["image/png", readFileSync(join(folder, "masks", `frame_${name.padStart(6, "0")}.jpg.png`))];
  if (kind === "desktop") {
    const [id, key] = name.split(".");
    const features = desktop.get(Number(id));
    if (key === "json") return ["application/json", "{}"];
    return ["application/octet-stream", Buffer.from(features[key].buffer, features[key].byteOffset, features[key].byteLength)];
  }
  throw new Error("not found");
}
const server = createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url, "http://x").pathname);
  if (request.method === "POST") {
    const chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    saved.set(path.slice("/save/".length), Buffer.concat(chunks));
    return response.writeHead(204).end();
  }
  try {
    const [type, body] = answer(path);
    response.writeHead(200, { "content-type": type }).end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));

const profile = mkdtempSync(join(tmpdir(), "loma-bench-"));
const chrome = spawn(chromePath, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
let failed = true;
try {
  const endpoint = await new Promise((ok, no) => {
    let text = "";
    chrome.stderr.on("data", (d) => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) ok(m[0]); });
    chrome.once("exit", () => no(new Error(`Chrome stopped: ${text}`)));
  });
  const socket = new WebSocket(endpoint);
  await new Promise((ok) => socket.addEventListener("open", ok, { once: true }));
  const waiting = new Map();
  let id = 0;
  let session;
  const call = (method, params = {}, sessionId = session) => new Promise((ok, no) => {
    waiting.set(++id, { ok, no });
    socket.send(JSON.stringify({ id, method, params, sessionId }));
  });
  const log = [];
  socket.addEventListener("message", ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); return m.error ? w.no(new Error(m.error.message)) : w.ok(m.result); }
    if (m.method === "Runtime.consoleAPICalled") log.push(m.params.args.map((a) => a.value ?? a.description).join(" ").slice(0, 500));
    if (m.method === "Log.entryAdded") log.push(m.params.entry.text.slice(0, 500));
    // The worker is its own target: its console is where the runtime reports trouble.
    if (m.method === "Target.attachedToTarget") void call("Runtime.enable", {}, m.params.sessionId).then(() => call("Runtime.runIfWaitingForDebugger", {}, m.params.sessionId));
  });
  const { targetId } = await call("Target.createTarget", { url: `http://127.0.0.1:${server.address().port}/` }, undefined);
  session = (await call("Target.attachToTarget", { targetId, flatten: true }, undefined)).sessionId;
  await call("Runtime.enable");
  await call("Log.enable");
  await call("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
  const job = { ...set, batch: Number(opt("batch", 1)), repeat: Number(opt("repeat", 1)), provider: JSON.parse(opt("provider", "{}")), profile: args.includes("--profile"), matcherOnly: !args.includes("--no-matcher-only") };
  const expression = `new Promise((ok) => {
    const start = () => {
      const worker = new Worker("/tools/loma-bench/worker.ts", { type: "module" });
      worker.onmessage = (e) => ok(e.data);
      worker.onerror = (e) => ok({ error: e.message || "the worker did not start" });
      worker.postMessage(${JSON.stringify(job)});
    };
    location.href === "about:blank" ? ok({ error: "page not loaded" }) : start();
  })`;
  await call("Page.enable");
  while ((await call("Runtime.evaluate", { expression: "location.href + document.readyState" })).result.value?.startsWith("about:")) await new Promise((r) => setTimeout(r, 50));
  const limit = Number(opt("timeout", 600)) * 1000;
  const outcome = await Promise.race([
    call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }),
    new Promise((_, no) => setTimeout(() => no(new Error("timeout")), limit).unref()),
  ]).catch((error) => ({ result: { value: { error: error.message } } }));
  const { times, error } = outcome.result.value ?? { error: JSON.stringify(outcome) };
  for (const line of new Set(log)) console.error("console:", line);
  if (error) throw new Error(error);
  const report = { times, ...compare(set, desktop, saved, join(coarse, "matches")) };
  console.log(JSON.stringify(report, null, 1));
  if (opt("save")) {
    mkdirSync(opt("save"), { recursive: true });
    for (const [name, data] of saved) writeFileSync(join(opt("save"), name), data);
  }
  if (opt("json")) writeFileSync(opt("json"), JSON.stringify(report, null, 1));
  failed = false;
} catch (error) {
  console.error("FAILED", error.message);
}
chrome.removeAllListeners("exit");
chrome.once("exit", () => { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(failed ? 1 : 0); });
chrome.kill();
server.close();

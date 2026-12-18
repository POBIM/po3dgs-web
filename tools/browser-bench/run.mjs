// Runs the WASM trainer in a real, headless Chrome with WebGPU and prints what it reports.
//
//   node tools/browser-bench/run.mjs --scene <colmap dir> [--pkg packages/sdk/pkg]
//                                    [--steps 300] [--splats 300000] [--dim 0] [--holdout 8]
//                                    [--config '{"policy":{}}'] [--settings '{"compact_sharp":true}']
//                                    [--ply <file to save the model in>]
//                                    [--no-subgroups] [--dawn <toggles>] [--smoke] [--profile] [--cpu] [--timeout s]
//
// Exits 1 when the page fails, when WebGPU reports a validation error, or on timeout.
import { createServer } from "node:http";
import { execFileSync, spawn } from "node:child_process";
import { createWriteStream, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i < 0 ? fallback : args[i + 1]; };
const scene = resolve(opt("scene", "."));
const pkg = resolve(opt("pkg", join(here, "../../packages/sdk/pkg")));
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const timeoutMs = Number(opt("timeout", 900)) * 1000;
const types = { ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".json": "application/json" };

const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const send = (root, rel) => {
    const file = resolve(root, rel);
    if (file !== root && !file.startsWith(root + sep)) return res.writeHead(403).end();
    try { statSync(file); } catch { return res.writeHead(404).end(); }
    res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
  };
  if (path === "/") return send(here, "index.html");
  if (path === "/profile.js") return send(here, "profile.js");
  if (path === "/ply" && opt("ply")) return req.pipe(createWriteStream(resolve(opt("ply")))).on("finish", () => res.writeHead(204).end());
  if (path === "/scene/masks") return res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(existsSync(join(scene, "masks")) ? readdirSync(join(scene, "masks")).sort() : []));
  if (path === "/scene/list") return res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(readdirSync(join(scene, "images")).sort()));
  if (path.startsWith("/scene/")) return send(scene, path.slice(7));
  if (path.startsWith("/pkg/")) return send(pkg, path.slice(5));
  res.writeHead(404).end();
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));

const profile = mkdtempSync(join(tmpdir(), "po3dgs-bench-"));
const query = new URLSearchParams({ steps: opt("steps", "300"), splats: opt("splats", "300000"), dim: opt("dim", "0") });
for (const name of ["holdout", "config", "settings", "ply"]) if (opt(name)) query.set(name, opt(name));
if (args.includes("--smoke")) query.set("smoke", "1");
if (args.includes("--profile")) query.set("profile", "1");
if (args.includes("--no-subgroups")) query.set("no-subgroups", "1");
const dawn = opt("dawn") ? [`--enable-dawn-features=${opt("dawn")}`] : [];
const child = spawn(chrome, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
  "--no-default-browser-check", "--enable-unsafe-webgpu", "--disable-dawn-features=timestamp_quantization", "--disable-background-timer-throttling", "--mute-audio", ...dawn, "about:blank"],
  { stdio: ["ignore", "ignore", "pipe"] });
// Resident memory of this Chrome's larger processes.
const memory = () => execFileSync("ps", ["-axo", "rss=,command="], { encoding: "utf8", maxBuffer: 64e6 }).split("\n")
  .filter((line) => line.includes(profile)).map((line) => [Number(line.trim().split(" ")[0]) / 2 ** 20, line.match(/--type=([a-z-]+)/)?.[1] ?? "browser"])
  .filter(([gb]) => gb > 0.2).map(([gb, kind]) => `${kind} ${gb.toFixed(2)} GB`).join(", ");
let finished = false;
const finish = (code) => {
  if (finished) return;
  finished = true;
  child.once("exit", () => { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); process.exit(code); });
  child.kill();
  server.close();
};
setTimeout(() => { console.error("timeout"); finish(1); }, timeoutMs).unref();

const endpoint = await new Promise((ok, no) => {
  let text = "";
  child.stderr.on("data", (d) => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) ok(m[0]); });
  child.once("exit", () => no(new Error("Chrome exited: " + text)));
});
const ws = new WebSocket(endpoint);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0; const waiting = new Map();
const call = (method, params = {}, sessionId) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params, sessionId })); });
let gpuErrors = 0, session;
const cpu = args.includes("--cpu");
// Self time and inclusive time per function, from the V8 sampling profiler.
function cpuReport(p) {
  const nodes = new Map(p.nodes.map((n) => [n.id, { ...n, self: 0 }]));
  p.samples.forEach((id, i) => { nodes.get(id).self += Math.max(p.timeDeltas[i], 0) / 1000; });
  const self = new Map(), total = new Map();
  const add = (m, k, v) => m.set(k, (m.get(k) ?? 0) + v);
  const name = (n) => n.callFrame.functionName || `${n.callFrame.url.split("/").pop()}:${n.callFrame.lineNumber}`;
  const walk = (n, open) => {
    const f = name(n), outer = !open.has(f);
    if (outer) open.add(f);
    const sum = (n.children ?? []).reduce((s, c) => s + walk(nodes.get(c), open), n.self);
    add(self, f, n.self);
    if (outer) { open.delete(f); add(total, f, sum); }
    return sum;
  };
  walk(nodes.get(p.nodes[0].id), new Set());
  const top = (m, k) => [...m].sort((a, b) => b[1] - a[1]).slice(0, k).map(([f, v]) => `${v.toFixed(0).padStart(7)} ms  ${f.slice(0, 170)}`).join("\n");
  console.log(`CPU self\n${top(self, 25)}\nCPU inclusive\n${top(total, 60)}`);
}
const problem = (text) => { if (gpuErrors++ < 12) console.error("ERROR", text.slice(0, 2500)); };
ws.addEventListener("message", (event) => {
  const m = JSON.parse(event.data);
  if (m.id) { waiting.get(m.id)?.(m.result); waiting.delete(m.id); return; }
  if (m.method === "Runtime.consoleAPICalled") {
    const text = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
    if (text.startsWith("BENCH ")) {
      console.log(text.slice(6));
      const { event } = JSON.parse(text.slice(6));
      if (cpu && event === "loaded") call("Profiler.start", {}, session);
      if (cpu && event === "trained") call("Profiler.stop", {}, session).then((r) => cpuReport(r.profile));
      if (event === "step") console.log(`memory ${memory()}`);
      if (event === "failed") finish(1);
      if (event === "done") finish(gpuErrors ? 1 : 0);
    } else if (m.params.type === "error") problem(text);
  } else if (m.method === "Log.entryAdded" && ["error", "warning"].includes(m.params.entry.level)) {
    if (!/favicon/.test(m.params.entry.url ?? "")) problem(m.params.entry.text);
  } else if (m.method === "Runtime.exceptionThrown") problem(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
});
const { targetId } = await call("Target.createTarget", { url: "about:blank" });
const { sessionId } = await call("Target.attachToTarget", { targetId, flatten: true });
await call("Runtime.enable", {}, sessionId);
await call("Log.enable", {}, sessionId);
session = sessionId;
if (cpu) { await call("Profiler.enable", {}, sessionId); await call("Profiler.setSamplingInterval", { interval: 500 }, sessionId); }
await call("Page.navigate", { url: `http://127.0.0.1:${server.address().port}/?${query}` }, sessionId);

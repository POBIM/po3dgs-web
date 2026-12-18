// SPDX-License-Identifier: MIT
/**
 * Tests the model formats and the project store in a real Chrome, without a GPU:
 *
 *   node packages/sdk/test/browser/run.ts [model.ply [splats]]
 *
 * It saves projects, kills the browser in the middle of it and looks at what is left. With a
 * model it also reports size, time and memory of converting it, and then of the same model
 * repeated up to a number of splats. CHROME names another browser.
 */
import assert from "node:assert/strict";
import { spawn, execFileSync, type ChildProcess } from "node:child_process";
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { stripTypeScriptTypes } from "node:module";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, normalize } from "node:path";

const sdk = join(import.meta.dirname, "../..");
const model = process.argv[2];
const repeated = Number(process.argv[3] ?? 0);
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

const server = createServer((request, response) => {
  const path = normalize(new URL(request.url!, "http://x").pathname);
  if (path === "/") return void response.setHeader("content-type", "text/html").end(`<!doctype html><script type="module" src="/test/browser/page.ts"></script>`);
  if (path === "/model.ply" && model) {
    response.setHeader("content-length", statSync(model).size);
    return void createReadStream(model).pipe(response);
  }
  const file = [path, `${path}.ts`].map((name) => join(sdk, name)).find((name) => name.endsWith(".ts") && existsSync(name));
  if (!file) return void response.writeHead(404).end();
  response.setHeader("content-type", "text/javascript").end(stripTypeScriptTypes(readFileSync(file, "utf8")));
});
await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
const profile = mkdtempSync(join(tmpdir(), "po3dgs-browser-test-"));

interface Browser {
  process: ChildProcess;
  send(method: string, params?: object): Promise<any>;
  evaluate(expression: string): Promise<any>;
  call(action: string, ...args: unknown[]): Promise<any>;
}

async function launch(): Promise<Browser> {
  const portFile = join(profile, "DevToolsActivePort");
  rmSync(portFile, { force: true });
  const child = spawn(chrome, ["--headless=new", "--disable-gpu", "--enable-unsafe-swiftshader", "--no-first-run", "--no-default-browser-check",
    "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore", detached: true });
  while (!existsSync(portFile) || !readFileSync(portFile, "utf8").includes("\n")) await wait(50);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const pages = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()) as { type: string; webSocketDebuggerUrl: string }[];
  const socket = new WebSocket(pages.find((page) => page.type === "page")!.webSocketDebuggerUrl);
  await new Promise((done) => socket.addEventListener("open", done, { once: true }));
  const waiting = new Map<number, (message: any) => void>();
  let next = 0;
  socket.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data as string);
    waiting.get(message.id)?.(message);
  });
  const send = async (method: string, params: object = {}) => {
    const id = ++next;
    const message = await new Promise<any>((done) => {
      waiting.set(id, done);
      socket.send(JSON.stringify({ id, method, params }));
    });
    if (message.error) throw new Error(`${method}: ${message.error.message}`);
    return message.result;
  };
  const evaluate = async (expression: string) => {
    const { result, exceptionDetails } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  await send("Page.navigate", { url: origin });
  while (!(await evaluate("typeof actions !== 'undefined'").catch(() => false))) await wait(50);
  return { process: child, send, evaluate, call: (action, ...args) => evaluate(`actions.${action}(${args.map((arg) => JSON.stringify(arg)).join()})`) };
}

const kill = async ({ process: child }: Browser) => {
  const ended = new Promise((done) => child.once("exit", done));
  // The whole group, at once: no process of the browser gets to finish anything.
  process.kill(-child.pid!, "SIGKILL");
  await ended;
};

/** Resident memory of the page and its workers, in MB. */
function memory(): number {
  const rows = execFileSync("ps", ["-axo", "rss=,command="], { encoding: "utf8", maxBuffer: 1 << 26 }).split("\n");
  return Math.max(0, ...rows.filter((row) => row.includes("--type=renderer") && row.includes(profile)).map((row) => parseInt(row, 10) / 1024));
}

let browser = await launch();
try {
  const webp = await browser.call("webp");
  console.log("WebP:", webp);
  assert.ok(webp["ours read by the browser, opaque"] && webp["ours read by the browser, translucent"]);

  const converted = await browser.call("convert");
  console.log("Conversion in the worker:", converted);
  for (const format of ["ply", "spz", "sog"]) {
    const { splats, count, degree, handedOver, progress } = converted[format];
    assert.deepEqual({ splats, count, degree, handedOver, progress }, { splats: 40_000, count: 40_000, degree: 2, handedOver: true, progress: true });
  }
  assert.deepEqual([converted.dust, converted.view, converted.cancelled, converted.error], [true, true, "AbortError", "unknown"]);

  const session = await browser.call("session");
  console.log("Session of earlier versions:", session);
  assert.deepEqual(session, { ok: true, name: "lobby.mp4", source: "video", left: null, files: {} });

  const projects = await browser.call("projects");
  console.log("Projects:", projects);
  assert.deepEqual([projects.cameras, projects.model, projects.thumbnail, projects.report], [true, true, true, 1]);
  assert.deepEqual([projects.list.length, projects.list[0].name, projects.list[0].state], [1, "Lobby", "trained"]);
  assert.equal(Object.keys(projects.files).length, 6);

  await browser.send("Storage.overrideQuotaForOrigin", { origin, quotaSize: projects.usage.used + 20_000_000 });
  const full = await browser.call("full");
  console.log("Without room:", full);
  assert.deepEqual(full.errors.map((e: { code: string }) => e.code), ["quota", "quota", "quota"]);
  assert.ok(full.untouched && full.model === 80_000_000 && Object.keys(full.files).length === 6);
  await browser.send("Storage.overrideQuotaForOrigin", { origin });

  for (const delay of [0, 15, 40, 80, 130, 200, 400, 900]) {
    void browser.call("saveForever").catch(() => undefined);
    while (!(await browser.evaluate("globalThis.saving"))) await wait(2);
    await wait(delay);
    await kill(browser);
    browser = await launch();
    const { projects: count, whole, before, after } = await browser.call("afterKill");
    const stray = Object.keys(before).filter((name) => !(name in after));
    const damaged = whole.filter((project: { cameras: boolean; model: boolean }) => !project.cameras || !project.model);
    console.log(`Killed after ${delay} ms: ${count} projects, model saves ${Math.max(...whole.map((p: { saves: number }) => p.saves))}, damaged:`, damaged, "cleared away:", stray);
    assert.ok(count >= 1 && !damaged.length);
    // project.json, cameras and their index for each, and the first one's model, report and thumbnail.
    assert.equal(Object.keys(after).length, count * 3 + 3);
  }
  assert.deepEqual(await browser.call("clear"), {});

  for (const [format, splats] of model ? [["spz", 0], ["sog", 0], ...(repeated ? [["spz", repeated], ["sog", repeated]] : [])] : []) {
    await kill(browser);
    browser = await launch();
    for (const action of ["writeModel", "readModel"]) {
      let peak = 0;
      const watch = setInterval(() => (peak = Math.max(peak, memory())), 100);
      const result = await browser.call(action, format, splats);
      clearInterval(watch);
      console.log(format, action, result, `page and worker together: ${Math.round(peak)} MB at most`);
    }
  }
  console.log("All good.");
} finally {
  await kill(browser).catch(() => undefined);
  server.close();
  rmSync(profile, { recursive: true, force: true });
}

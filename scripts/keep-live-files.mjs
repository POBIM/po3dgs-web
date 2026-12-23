// Copies the scripts of the site as it is live now into a new build of it, next to the new ones:
//
//   node scripts/keep-live-files.mjs apps/web-demo/out https://pobim.github.io/po3dgs-web/
//
// A page loads its workers and WASM when a job needs them. Without this, a deployment would take them
// away from the tabs that are open, and a job there would fail at its next step. Only what the live
// page refers to is kept, so the site holds two versions at most. Never fails a deployment.
import { mkdir, stat, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

const [out, site] = process.argv.slice(2);
if (!out || !site) throw new Error("usage: keep-live-files.mjs <out dir> <site URL>");
const base = new URL(site.endsWith("/") ? site : `${site}/`);
// Scripts name them from the root of the build, style sheets from their own folder.
const NAMES = /(?:static|\.\.)\/(chunks|media)\/([\w.~-]+\.(?:m?js|css|wasm|woff2?|svg))/g;

const seen = new Set();
let [kept, bytes] = [0, 0];

/** Reads a file of the live site; the text only of what may name others. */
async function visit(path) {
  const response = await fetch(new URL(path, base), { signal: AbortSignal.timeout(60_000) });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  const data = Buffer.from(await response.arrayBuffer());
  const file = join(out, path);
  if (path && !(await stat(file).catch(() => null))) {
    await mkdir(dirname(file), { recursive: true });
    await writeFile(file, data);
    kept++;
    bytes += data.length;
  }
  if (path && !/\.(js|css)$/.test(path)) return;
  const found = Array.from(data.toString().matchAll(NAMES), ([, folder, name]) => `_next/static/${folder}/${name}`);
  await Promise.all(found.filter((name) => !seen.has(name) && seen.add(name)).map(tolerant));
}

const tolerant = (path) => visit(path).catch((err) => console.warn(`not kept: ${err.message}`));

await tolerant("");
console.log(`${seen.size} files of the live site, ${kept} of them kept beside the new ones (${(bytes / 1e6).toFixed(1)} MB)`);

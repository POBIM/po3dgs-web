// Put the LoMa models into the web app's public folder, unless they are there already.
//
//   node scripts/build-models.mjs [--key]
//
// The models are not in Git. Their authors publish them as ONNX files; tools/loma-bench/convert.py
// checks those and writes the smaller versions that run on WebGPU. It needs Python 3 and installs
// numpy and onnx into an environment of its own. Without the models the app falls back to SIFT,
// so a failure only stops the build on CI. `--key` prints the key of the result for CI caches.
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const SOURCE = "https://github.com/davnords/storage/releases/download/loma";
const FILES = ["loma_detector.onnx", "loma_descriptor_dedode_b.onnx", "loma_matcher_B128.onnx"];
const REQUIREMENTS = ["numpy>=2,<3", "onnx>=1.19,<2"];
const CONVERTER = join(root, "tools/loma-bench/convert.py");
const LICENSE = join(root, "docs/LICENSE-loma.txt");
const cache = join(root, ".cache/loma");
const out = join(root, "apps/web-demo/public/models/loma");

const key = [CONVERTER, LICENSE]
  .reduce((hash, path) => hash.update(readFileSync(path)), createHash("sha256").update(REQUIREMENTS.join()))
  .digest("hex")
  .slice(0, 20);
if (process.argv.includes("--key")) {
  console.log(key);
  process.exit(0);
}

function run(command, args) {
  const result = spawnSync(command, args, { stdio: "inherit" });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} stopped with code ${result.status}`);
}

async function build() {
  mkdirSync(cache, { recursive: true });
  for (const file of FILES) {
    const path = join(cache, file);
    if (existsSync(path)) continue;
    console.log(`Downloading ${file}`);
    const response = await fetch(`${SOURCE}/${file}`);
    if (!response.ok) throw new Error(`${response.url}: HTTP ${response.status}`);
    writeFileSync(`${path}.part`, new Uint8Array(await response.arrayBuffer()));
    renameSync(`${path}.part`, path);
  }
  const venv = join(cache, "venv");
  const python = join(venv, process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  if (!existsSync(python)) run(process.platform === "win32" ? "python" : "python3", ["-m", "venv", venv]);
  run(python, ["-m", "pip", "install", "--quiet", "--disable-pip-version-check", ...REQUIREMENTS]);
  rmSync(out, { recursive: true, force: true });
  run(python, [CONVERTER, cache, out]);
  copyFileSync(LICENSE, join(out, "LICENSE.txt"));
  writeFileSync(join(out, "source-key.txt"), key);
}

const stamp = join(out, "source-key.txt");
if (existsSync(stamp) && readFileSync(stamp, "utf8") === key) {
  console.log("LoMa models: up to date");
} else {
  try {
    await build();
    console.log("LoMa models: ready");
  } catch (err) {
    console.error(`LoMa models: ${err.message}. The app will use SIFT instead.`);
    if (process.env.CI) process.exit(1);
  }
}

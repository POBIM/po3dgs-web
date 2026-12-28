// Put the AI models into the web app's public folder, unless they are there already.
//
//   node scripts/build-models.mjs [--key loma|eomt|da3]
//
// The models are not in Git. Their authors publish them, and the converters in tools/ check those
// files and write the smaller versions that run on WebGPU. Each converter gets a Python environment
// of its own; the one for EoMT needs Python 3.12 or newer, which `uv` provides where it is installed.
// The app works without the models: it then finds points with SIFT, and leaves nothing out of the
// photos and adds no points on plain surfaces. So a failure only stops the build on CI. `--key` prints the key of a result for CI caches.
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const MODELS = {
  loma: {
    name: "LoMa models",
    without: "The app will use SIFT instead.",
    source: "https://github.com/davnords/storage/releases/download/loma",
    files: ["loma_detector.onnx", "commercial_loma_B.pt"],
    requirements: ["numpy>=2,<3", "onnx>=1.19,<2"],
    converter: join(root, "tools/loma-bench/convert.py"),
    shared: join(root, "tools/weights.py"),
    license: join(root, "docs/LICENSE-loma.txt"),
  },
  eomt: {
    name: "EoMT model",
    without: "The app cannot leave people and sky out of photos.",
    source: "https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x/resolve/10f5326794a8ce7e0e975791033ae1c13aec3767",
    files: ["config.json", "model.safetensors"],
    requirements: readFileSync(join(root, "tools/masks/requirements.txt"), "utf8").trim().split("\n"),
    // The usual PyTorch for Linux brings gigabytes of CUDA along.
    index: "https://download.pytorch.org/whl/cpu",
    python: "3.12",
    converter: join(root, "tools/masks/convert.py"),
    license: join(root, "docs/LICENSE-eomt.txt"),
  },
  da3: {
    name: "Depth Anything 3 model",
    without: "The app cannot add points on plain surfaces.",
    source: "https://huggingface.co/depth-anything/DA3-BASE/resolve/f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
    files: ["model.safetensors"],
    requirements: ["numpy>=2,<3"],
    converter: join(root, "tools/depth/convert.py"),
    shared: join(root, "tools/weights.py"),
    license: join(root, "docs/LICENSE-da3.txt"),
  },
};

const keyOf = ({ converter, shared, license, requirements }) =>
  [converter, ...(shared ? [shared] : []), license]
    .reduce((hash, path) => hash.update(readFileSync(path)), createHash("sha256").update(requirements.join()))
    .digest("hex")
    .slice(0, 20);

const asked = process.argv.indexOf("--key");
if (asked > 0) {
  console.log(keyOf(MODELS[process.argv[asked + 1]]));
  process.exit(0);
}

function run(command, args) {
  const result = spawnSync(command, args, { stdio: "inherit" });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} stopped with code ${result.status}`);
}

/** Python with the packages the converter needs, in an environment inside `cache`. */
function pythonFor({ requirements, index, python: version }, cache) {
  const venv = join(cache, "venv");
  const python = join(venv, process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  const indexes = index ? ["--extra-index-url", index] : [];
  if (version && spawnSync("uv", ["--version"]).status === 0) {
    if (!existsSync(python)) run("uv", ["venv", "--quiet", "--python", version, venv]);
    // Like pip, look for the newest match in both indexes.
    run("uv", ["pip", "install", "--quiet", "--python", python, "--index-strategy", "unsafe-best-match", ...indexes, ...requirements]);
  } else {
    if (!existsSync(python)) run(process.platform === "win32" ? "python" : "python3", ["-m", "venv", venv]);
    run(python, ["-m", "pip", "install", "--quiet", "--disable-pip-version-check", ...indexes, ...requirements]);
  }
  return python;
}

async function build(id, model, out) {
  const cache = join(root, ".cache", id);
  mkdirSync(cache, { recursive: true });
  for (const file of model.files) {
    const path = join(cache, file);
    if (existsSync(path)) continue;
    console.log(`Downloading ${file}`);
    const response = await fetch(`${model.source}/${file}`);
    if (!response.ok) throw new Error(`${response.url}: HTTP ${response.status}`);
    await pipeline(response.body, createWriteStream(`${path}.part`));
    renameSync(`${path}.part`, path);
  }
  const python = pythonFor(model, cache);
  rmSync(out, { recursive: true, force: true });
  run(python, [model.converter, cache, out]);
  copyFileSync(model.license, join(out, "LICENSE.txt"));
  writeFileSync(join(out, "source-key.txt"), keyOf(model));
}

for (const [id, model] of Object.entries(MODELS)) {
  const out = join(root, "apps/web-demo/public/models", id);
  const stamp = join(out, "source-key.txt");
  if (existsSync(stamp) && readFileSync(stamp, "utf8") === keyOf(model)) {
    console.log(`${model.name}: up to date`);
    continue;
  }
  try {
    await build(id, model, out);
    console.log(`${model.name}: ready`);
  } catch (err) {
    console.error(`${model.name}: ${err.message}. ${model.without}`);
    if (process.env.CI) process.exit(1);
  }
}

// Build the WASM packages of the SDK, but only those whose Rust sources have changed.
//
//   node scripts/build-wasm.mjs [--force] [--dev] [--key]
//
// The trainer takes minutes to compile and the web app does not, so `npm run dev` and
// `npm run build` can call this every time. `--key` prints the key of the sources for CI caches.
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { crateLicenses } from "./crate-licenses.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const flags = new Set(process.argv.slice(2));

const PACKAGES = [
  { name: "splat-wasm", out: "packages/sdk/pkg", crates: ["splat-core", "splat-wasm"] },
  { name: "pomap-wasm", out: "packages/sdk/pkg-pomap", crates: ["pomap-core", "pomap-wasm"] },
  { name: "pomap-wasm", out: "packages/sdk/pkg-pomap-threads", crates: ["pomap-core", "pomap-wasm"], threads: true },
];

/** Most memory of the build with threads: what 32 bits reach. The browser only reserves it. */
const MAX_MEMORY = 2 ** 32;

/** For memory that workers share. The standard library has to be built for it as well, for which Cargo asks a nightly Rust or this switch. */
function threadSettings() {
  const link = ["--shared-memory", `--max-memory=${MAX_MEMORY}`, "--import-memory", ...["__wasm_init_tls", "__tls_size", "__tls_align", "__tls_base"].map((name) => `--export=${name}`)];
  const flags = ["--cfg", 'getrandom_backend="wasm_js"', "-C", "target-feature=+simd128,+atomics,+bulk-memory", ...link.flatMap((arg) => ["-C", `link-arg=${arg}`])];
  return {
    args: ["--", "-Z", "build-std=panic_abort,std"],
    // Its own folder, or Cargo would build everything again whenever the flags change.
    env: { CARGO_ENCODED_RUSTFLAGS: flags.join("\x1f"), RUSTC_BOOTSTRAP: "1", CARGO_TARGET_DIR: join(process.env.CARGO_TARGET_DIR ?? join(root, "target"), "threads") },
  };
}

/** Every file that can change the output, in a fixed order. Tests and examples cannot. */
function* sources(path) {
  if (statSync(path).isFile()) {
    yield path;
    return;
  }
  for (const entry of readdirSync(path).sort()) {
    if (!["tests", "examples", "target", "pkg"].includes(entry)) yield* sources(join(path, entry));
  }
}

function keyOf(crates, dev) {
  const hash = createHash("sha256").update(dev ? "dev" : "release");
  const inputs = ["Cargo.toml", "Cargo.lock", ".cargo/config.toml", "scripts/build-wasm.mjs", "scripts/crate-licenses.mjs", "third_party", ...crates.map((c) => `crates/${c}`)];
  for (const path of inputs.flatMap((input) => [...sources(join(root, input))])) {
    hash.update(`\0${relative(root, path)}\0`).update(readFileSync(path));
  }
  return hash.digest("hex").slice(0, 20);
}

/** The module without the names of its functions: nearly half of the trainer's download. */
function withoutNames(module) {
  const kept = [module.subarray(0, 8)];
  for (let at = 8; at < module.length; ) {
    const start = at;
    const number = () => {
      let value = 0;
      for (let shift = 0; ; shift += 7) {
        const byte = module[at++];
        value += (byte & 127) * 2 ** shift;
        if (byte < 128) return value;
      }
    };
    const kind = module[at++];
    const size = number();
    const end = at + size;
    const named = kind === 0 && module.toString("utf8", at + 1, at + 1 + module[at]) === "name";
    if (!named) kept.push(module.subarray(start, end));
    at = end;
  }
  return Buffer.concat(kept);
}

const dev = flags.has("--dev");
if (flags.has("--key")) {
  console.log([...new Set(PACKAGES.map((p) => keyOf(p.crates, dev)))].join("-"));
  process.exit(0);
}

for (const { name, out, crates, threads } of PACKAGES) {
  const key = keyOf(crates, dev);
  const stamp = join(root, out, ".source-key");
  if (!flags.has("--force") && existsSync(stamp) && readFileSync(stamp, "utf8") === key) {
    console.log(`${out}: up to date`);
    continue;
  }
  const start = performance.now();
  const args = ["build", `crates/${name}`, "--target", "web", "--out-dir", `../../${out}`];
  const extra = threads ? threadSettings() : { args: [], env: {} };
  const result = spawnSync("wasm-pack", [...args, ...(dev ? ["--dev"] : ["--release", "--no-opt"]), ...extra.args], {
    cwd: root,
    env: { ...process.env, ...extra.env },
    stdio: "inherit",
  });
  if (result.error?.code === "ENOENT") {
    console.error("wasm-pack is missing. Install it with: cargo install wasm-pack");
    process.exit(1);
  }
  if (result.status !== 0) {
    if (threads) console.error("The build with threads needs the source of the standard library: rustup component add rust-src");
    process.exit(result.status ?? 1);
  }
  if (!dev) {
    const path = join(root, out, `${name.replace("-", "_")}_bg.wasm`);
    writeFileSync(path, withoutNames(readFileSync(path)));
  }
  // Listed here because a build that takes the package from a cache has no Cargo to ask.
  writeFileSync(join(root, out, "licenses.json"), JSON.stringify(crateLicenses(root, name)));
  // wasm-pack empties the folder, so the stamp only exists after a build that succeeded.
  writeFileSync(stamp, key);
  console.log(`${out}: built in ${((performance.now() - start) / 1000).toFixed(0)} s`);
}

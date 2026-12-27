// Build the experimental SIFT module of blood/sift into the web app's public folder.
//
//   node scripts/build-blood.mjs [--twin]
//
// Nothing else needs it: without the file, and without being asked for it, the app uses the SIFT of
// the mapper. The version of the compiler is in blood/sift/package.blood. `--twin` also builds the
// same algorithm in Rust, which blood/bench/bench.mjs compares it with.
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const root = fileURLToPath(new URL("..", import.meta.url));
const out = join(root, "apps/web-demo/public/blood/sift.wasm");

function run(command, args, options, missing) {
  const result = spawnSync(command, args, { stdio: "inherit", ...options });
  if (result.error?.code === "ENOENT") {
    console.error(missing);
    process.exit(1);
  }
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}

mkdirSync(dirname(out), { recursive: true });
run(
  "blood",
  ["build", "po3dgs.sift.root", "-o", out, "--emit", "cdylib", "--target", "wasm32-unknown-unknown"],
  // Where Blood's installer puts it.
  { cwd: join(root, "blood/sift"), env: { ...process.env, PATH: [process.env.PATH, join(homedir(), ".blood/bin")].join(delimiter) } },
  "Blood is missing. blood/README.md tells how to install the version this needs."
);
if (!existsSync(out)) throw new Error(`Blood did not write ${out}`);
copyFileSync(join(root, "docs/LICENSE-blood.txt"), join(dirname(out), "LICENSE.txt"));
console.log(`${out}: ${statSync(out).size} bytes, ${gzipSync(readFileSync(out)).length} with gzip`);

if (process.argv.includes("--twin")) {
  run(
    "cargo",
    ["build", "--release", "--target", "wasm32-unknown-unknown"],
    { cwd: join(root, "blood/bench/rust-twin"), env: { ...process.env, RUSTFLAGS: "-C target-feature=+simd128", CARGO_TARGET_DIR: join(root, "target/sift-twin") } },
    "Cargo is missing"
  );
}

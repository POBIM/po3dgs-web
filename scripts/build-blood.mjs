// Build the experimental SIFT module of blood/sift into the web app's public folder.
//
//   node scripts/build-blood.mjs
//
// Nothing else needs it: without the file, and without being asked for it, the app uses the SIFT of
// the mapper. The version of the compiler is in blood/sift/package.blood.
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const root = fileURLToPath(new URL("..", import.meta.url));
const out = join(root, "apps/web-demo/public/blood/sift.wasm");

mkdirSync(dirname(out), { recursive: true });
const result = spawnSync("blood", ["build", "po3dgs.sift.root", "-o", out, "--emit", "cdylib", "--target", "wasm32-unknown-unknown"], {
  cwd: join(root, "blood/sift"),
  // Where Blood's installer puts it.
  env: { ...process.env, PATH: [process.env.PATH, join(homedir(), ".blood/bin")].join(delimiter) },
  stdio: "inherit",
});
if (result.error?.code === "ENOENT") {
  console.error("Blood is missing. blood/README.md tells how to install the version this needs.");
  process.exit(1);
}
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
if (!existsSync(out)) throw new Error(`Blood did not write ${out}`);
copyFileSync(join(root, "docs/LICENSE-blood.txt"), join(dirname(out), "LICENSE.txt"));
console.log(`${out}: ${statSync(out).size} bytes, ${gzipSync(readFileSync(out)).length} with gzip`);

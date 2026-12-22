// Licences of the crates compiled into a WASM package, read from the sources Cargo compiled.
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";

const LICENSE_FILE = /^(licen[cs]e|copying|notice|unlicense|copyright)/i;

/** The licence and notice texts at the top of a package. */
export function licenseTexts(dir) {
  return readdirSync(dir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && LICENSE_FILE.test(entry.name))
    .map((entry) => readFileSync(join(dir, entry.name), "utf8").replace(/\r\n/g, "\n").trim())
    .filter((text) => text.length > 0);
}

function cargo(root, args) {
  const result = spawnSync("cargo", args, { cwd: root, encoding: "utf8", maxBuffer: 2 ** 28, stdio: ["ignore", "pipe", "inherit"] });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`cargo ${args[0]} stopped with code ${result.status}`);
  return result.stdout;
}

/** Every crate inside the workspace's `name`, without procedural macros: those only run during the build. */
export function crateLicenses(root, name) {
  const target = "wasm32-unknown-unknown";
  // `tree` knows which crates this one package compiles, `metadata` where they are.
  const tree = cargo(root, ["tree", "--locked", "--target", target, "-e", "normal,no-proc-macro", "-p", name, "--prefix", "none", "-f", "{p}"]);
  const compiled = new Set(tree.split("\n").map((line) => line.split(" ").slice(0, 2).join(" ")));
  const { packages } = JSON.parse(cargo(root, ["metadata", "--format-version", "1", "--locked", "--filter-platform", target]));
  // Crates of others that this repository holds a changed copy of.
  const changed = (p) => p.manifest_path.startsWith(join(root, "third_party"));
  return packages
    .filter((p) => (p.source || changed(p)) && compiled.has(`${p.name} v${p.version}`))
    .map((p) => {
      const git = p.source?.startsWith("git+");
      let dir = dirname(p.manifest_path);
      let texts = licenseTexts(dir);
      // A crate from a Git workspace often leaves its licence at the top of the repository.
      for (let up = 0; git && texts.length === 0 && up < 3; up++) {
        dir = dirname(dir);
        texts = licenseTexts(dir);
      }
      return {
        name: p.name,
        version: p.version,
        license: p.license ?? "",
        holders: p.authors.map((a) => a.replace(/\s*<.*>/, "")).join(", "),
        // The exact source: a Git revision, or the release on crates.io.
        source: changed(p) ? p.repository : git ? p.source.slice(4).replace(/\?.*#/, "/tree/") : `https://crates.io/crates/${p.name}/${p.version}`,
        texts,
      };
    });
}

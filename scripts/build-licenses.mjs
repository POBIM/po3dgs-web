// Write the licence texts of everything the built app contains to one file beside it.
//
//   node scripts/build-licenses.mjs
//
// The crates come from the WASM packages, which list theirs when they are built; the npm packages
// from what is installed. Fails when a part has a licence that is not on the list below, so that a
// new dependency cannot bring in terms the app's welcome page does not mention.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { licenseTexts } from "./crate-licenses.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const out = join(root, "apps/web-demo/public/licenses");
const read = (path) => readFileSync(join(root, path), "utf8").replace(/\r\n/g, "\n").trim();
const json = (path) => JSON.parse(read(path));

/** Licences under which anyone may use the app for free, commercially too. */
const ALLOWED = new Set([
  "MIT", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "MPL-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC",
  "Zlib", "BSL-1.0", "Unlicense", "Unicode-3.0", "OFL-1.1", "CC-BY-4.0",
]);

/** Whether allowed licences are enough for an SPDX expression. `/` is Cargo's old way to write `OR`. */
function allowed(expression) {
  const tokens = expression.replace(/\s*\/\s*/g, " OR ").match(/\(|\)|[^\s()]+/g) ?? [];
  let at = 0;
  const one = () => {
    if (tokens[at] === "(") {
      at++;
      const value = any();
      at++;
      return value;
    }
    let id = tokens[at++];
    if (tokens[at] === "WITH") {
      id += ` WITH ${tokens[at + 1]}`;
      at += 2;
    }
    return ALLOWED.has(id);
  };
  const all = () => {
    let value = one();
    while (tokens[at] === "AND") {
      at++;
      value = one() && value;
    }
    return value;
  };
  function any() {
    let value = all();
    while (tokens[at] === "OR") {
      at++;
      value = all() || value;
    }
    return value;
  }
  return any() && at === tokens.length;
}

const ISC = `Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is
hereby granted, provided that the above copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE
INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE,
DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN
CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.`;

/** The text for a package that names its licence but does not include it. */
function standardText({ name, license, holders }) {
  if (/\bMPL-2\.0\b/.test(license)) return read("docs/LICENSE-lambda-twist.txt");
  const copyright = `Copyright (c) ${holders || `the authors of ${name}`}`;
  if (/\bMIT\b/.test(license)) return read("LICENSE").replace(/^Copyright.*$/m, copyright);
  if (license === "ISC") return `ISC License\n\n${copyright}\n\n${ISC}`;
  if (/\bApache-2\.0\b/.test(license)) return read("LICENSE-APACHE");
  throw new Error(`${name} does not include its licence, ${license}`);
}

/** The app's npm packages. Optional ones are build tools of single systems, which do not ship. */
function npmPackages() {
  return Object.entries(json("package-lock.json").packages)
    .filter(([path, p]) => path.includes("node_modules/") && !p.link && !p.dev && !p.optional && !p.devOptional)
    .map(([path, p]) => {
      const name = path.split("node_modules/").at(-1);
      const manifest = json(`${path}/package.json`);
      return {
        name,
        version: p.version,
        license: p.license ?? manifest.license ?? "",
        holders: manifest.author?.name ?? manifest.author ?? "",
        source: `https://www.npmjs.com/package/${name}/v/${p.version}`,
        texts: licenseTexts(join(root, path)),
      };
    });
}

function crates() {
  const listed = ["packages/sdk/pkg", "packages/sdk/pkg-pomap", "packages/sdk/pkg-pomap-threads"].flatMap((dir) => json(`${dir}/licenses.json`));
  return [...new Map(listed.map((crate) => [`${crate.name} ${crate.version}`, crate])).values()];
}

/** Parts that no package manager lists. */
function others() {
  const { version } = json("node_modules/onnxruntime-web/package.json");
  const notices = `docs/licenses/onnxruntime-${version}.txt`;
  if (!existsSync(join(root, notices))) {
    throw new Error(`${notices} is missing. It holds LICENSE and ThirdPartyNotices.txt of ONNX Runtime ${version}`);
  }
  return [
    { name: "ONNX Runtime", version, license: "MIT", source: `https://github.com/microsoft/onnxruntime/tree/v${version}`, texts: [read(notices)] },
    { name: "LoMa models", version: "B, commercial weights", license: "MIT AND Apache-2.0", source: "https://github.com/davnords/LoMa", texts: [read("docs/LICENSE-loma.txt")] },
    { name: "EoMT model", version: "small, COCO panoptic 640", license: "MIT AND Apache-2.0", source: "https://github.com/tue-mps/eomt", texts: [read("docs/LICENSE-eomt.txt")] },
    { name: "Depth Anything 3 model", version: "Base", license: "Apache-2.0", source: "https://github.com/ByteDance-Seed/Depth-Anything-3", texts: [read("docs/LICENSE-da3.txt")] },
    { name: "Sarabun", version: "font", license: "OFL-1.1", source: "https://github.com/cadsondemak/Sarabun", texts: [read("docs/licenses/sarabun.txt")] },
  ];
}

const title = (part) => `${part.name} ${part.version}`;
const parts = [...others(), ...npmPackages(), ...crates()].sort((a, b) => title(a).localeCompare(title(b), "en"));
const refused = parts.filter((part) => !allowed(part.license));
if (refused.length > 0) {
  console.error("Check these licences before they ship; the allowed ones are in scripts/build-licenses.mjs:");
  for (const part of refused) console.error(`  ${title(part)}: ${part.license || "none named"}`);
  process.exit(1);
}

const users = new Map();
for (const part of parts) {
  for (const text of part.texts.length > 0 ? part.texts : [standardText(part)]) {
    users.set(text, [...(users.get(text) ?? []), title(part)]);
  }
}
const heading = (text) => ["=".repeat(80), text, "=".repeat(80), ""];
const text = [
  ...heading("PO3DGS Web"),
  read("NOTICE"),
  "",
  ...heading(`PARTS MADE BY OTHERS (${parts.length})`),
  "Each part is listed with its licence and the place to get its source code. A few of the npm packages",
  "only help to build the app. The full licence texts follow the list.",
  "",
  ...parts.map((part) => `${title(part)}\n    ${part.license}\n    ${part.source}`),
  "",
  ...[...users].flatMap(([body, names]) => [...heading([...new Set(names)].join(", ")), body, ""]),
].join("\n");
mkdirSync(out, { recursive: true });
writeFileSync(join(out, "third-party.txt"), text);
console.log(`Licences: ${parts.length} parts, ${users.size} texts, ${(Buffer.byteLength(text) / 1024).toFixed(0)} KiB`);

// Runs before `npm pack` / `npm publish` (the "prepack" script): copies Tlav's Python code into
// npm/python, so the package holds the full code and installs exactly its own version.
"use strict";
const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "../..");
const out = path.resolve(__dirname, "../python");
const skip = (name) => name === "__pycache__" || name.endsWith(".pyc") || name.endsWith(".egg-info") || name.startsWith(".");

function copy(src, dst) {
  const st = fs.statSync(src);
  if (st.isDirectory()) {
    fs.mkdirSync(dst, { recursive: true });
    for (const name of fs.readdirSync(src).sort()) if (!skip(name)) copy(path.join(src, name), path.join(dst, name));
  } else {
    fs.copyFileSync(src, dst);
  }
}

function tlavVersion() {
  const m = /__version__\s*=\s*["']([^"']+)/.exec(fs.readFileSync(path.join(root, "tlav", "__init__.py"), "utf8"));
  if (!m) throw new Error("no __version__ in tlav/__init__.py");
  return m[1];
}

function bundle() {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, "../package.json"), "utf8"));
  const version = tlavVersion();
  if (pkg.version !== "0.0.0" && pkg.version !== version) {
    throw new Error(`npm package says ${pkg.version} but the Tlav code is ${version}; they must match`);
  }
  fs.rmSync(out, { recursive: true, force: true });
  fs.mkdirSync(out, { recursive: true });
  for (const f of ["pyproject.toml", "LICENSE", "README.md", "tlav"]) copy(path.join(root, f), path.join(out, f));
  return { out, version };
}

module.exports = { bundle, tlavVersion };
if (require.main === module) {
  const { out: dir, version } = bundle();
  console.log(`bundled Tlav ${version} into ${path.relative(process.cwd(), dir) || dir}`);
}

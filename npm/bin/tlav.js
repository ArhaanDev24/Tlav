#!/usr/bin/env node
// Tlav from npm: `npx tlav-ai` or `npm i -g tlav-ai`. Tlav itself is a Python program; this launcher
// sets it up the way the install scripts do (a private Python environment in ~/.tlav/venv, so
// `tlav update` and `tlav uninstall` work the same) and then runs it with your arguments.
"use strict";
const { spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

// The package carries Tlav's own code (npm/python, filled in when the package is built), so it
// installs exactly this version. Without it (running from a git checkout), it falls back to GitHub.
const BUNDLED = path.join(__dirname, "..", "python");
const GITHUB = "https://github.com/ArhaanDev24/Tlav/archive/refs/heads/stable.zip";
const SOURCE = process.env.TLAV_SOURCE || (fs.existsSync(path.join(BUNDLED, "pyproject.toml")) ? BUNDLED : GITHUB);
const WIN = process.platform === "win32";

const home = () => process.env.TLAV_HOME || path.join(os.homedir(), ".tlav");
const venvBin = (venv) => path.join(venv, WIN ? "Scripts" : "bin");
const tlavExe = (venv) => path.join(venvBin(venv), WIN ? "tlav.exe" : "tlav");
const venvPython = (venv) => path.join(venvBin(venv), WIN ? "python.exe" : "python");

// A Python 3.8 or newer: [command, ...args before the script], or null.
function findPython(run = spawnSync) {
  const tries = WIN ? [["py", "-3"], ["python"], ["python3"]] : [["python3"], ["python"]];
  for (const [cmd, ...pre] of tries) {
    const r = run(cmd, pre.concat(["-c", "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(0 if sys.version_info >= (3, 8) else 3)"]),
      { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
    if (r && r.status === 0) return [cmd, ...pre];
  }
  return null;
}

function noPython() {
  return WIN
    ? "Tlav needs Python 3.8 or newer. Install it with:  winget install -e --id Python.Python.3.12 --scope user\n" +
      "  or from https://www.python.org/downloads/windows/ , then run  npx tlav-ai  again."
    : "Tlav needs Python 3.8 or newer. On a Mac: https://www.python.org/downloads/macos/ ; on Linux, your package manager\n" +
      "  (for example  sudo apt install python3 python3-venv ), then run  npx tlav-ai  again.";
}

const say = (s) => process.stderr.write(`  ■ ${s}\n`);

// First run: make Tlav's private environment and install Tlav into it. Returns an error message or "".
function setUp(py, venv, run = spawnSync) {
  // an environment without pip is what a try before python3-venv was installed leaves behind: made again
  const pip = fs.existsSync(venvPython(venv)) && run(venvPython(venv), ["-m", "pip", "--version"], { stdio: "ignore" });
  if (!pip || pip.status !== 0) {
    say(`Tlav's space: making a private Python environment in ${venv}`);
    fs.mkdirSync(path.dirname(venv), { recursive: true });
    const r = run(py[0], py.slice(1).concat(["-m", "venv", "--clear", venv]), { stdio: "inherit" });
    if (!r || r.status !== 0) return WIN ? "Couldn't make Tlav's Python environment." : "Couldn't make Tlav's Python environment. On Ubuntu/Debian:  sudo apt install python3-venv";
  }
  say(SOURCE === BUNDLED ? "Installing Tlav (one time only)" : "Getting Tlav: downloading and installing (one time only)");
  const r = run(venvPython(venv), ["-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--upgrade", SOURCE], { stdio: "inherit" });
  if (!r || r.status !== 0) return "Couldn't install Tlav (the reason is above). If it's the connection, check it and run  npx tlav-ai  again.";
  return "";
}

function main(argv = process.argv.slice(2), run = spawnSync) {
  const venv = path.join(home(), "venv");
  if (!fs.existsSync(tlavExe(venv))) {
    const py = findPython(run);
    if (!py) { process.stderr.write(noPython() + "\n"); return 1; }
    const err = setUp(py, venv, run);
    if (err) { process.stderr.write(err + "\n"); return 1; }
  }
  // Ctrl+C belongs to Tlav (it stops an answer); the launcher must not die and leave Tlav behind.
  const keep = () => {};
  process.on("SIGINT", keep);
  let r = run(tlavExe(venv), argv, { stdio: "inherit" });
  // Windows with Smart App Control refuses pip's unsigned tlav.exe; Python is signed, so Tlav starts through it
  if (r && r.error) r = run(venvPython(venv), ["-m", "tlav"].concat(argv), { stdio: "inherit" });
  process.removeListener("SIGINT", keep);
  if (r && r.error) { process.stderr.write(`Couldn't start Tlav (${r.error.message}).\n`); return 1; }
  return r && typeof r.status === "number" ? r.status : 1;
}

module.exports = { findPython, setUp, main, tlavExe, venvPython, noPython, SOURCE, BUNDLED, GITHUB };
if (require.main === module) process.exitCode = main();

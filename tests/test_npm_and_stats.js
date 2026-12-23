// node tests/test_npm_and_stats.js — the npm launcher and the private install counter, with fakes.
"use strict";
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");

let failed = 0;
const tests = [];
const test = (name, fn) => tests.push([name, fn]);

/* ---------- npm launcher ---------- */
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "tlav-npm-"));
process.env.TLAV_HOME = path.join(scratch, "home");
const L = require("../npm/bin/tlav.js");
const venv = path.join(process.env.TLAV_HOME, "venv");

function fakeRun(script) {
  const calls = [];
  const run = (cmd, args, opts) => {
    calls.push([cmd, args]);
    return script(cmd, args, opts, calls) || { status: 0 };
  };
  run.calls = calls;
  return run;
}

test("finds a Python 3.8+ and skips one that is too old", () => {
  const run = fakeRun((cmd) => (cmd === "python3" ? { status: 3 } : cmd === "python" || cmd === "py" ? { status: 0 } : { status: 1 }));
  const py = L.findPython(run);
  assert.ok(py, "a python was found");
  assert.notStrictEqual(py[0], "python3");
});

test("no Python: says how to get it and stops", () => {
  const run = fakeRun(() => ({ status: null, error: new Error("ENOENT") }));
  let err = "";
  const w = process.stderr.write;
  process.stderr.write = (s) => { err += s; return true; };
  try { assert.strictEqual(L.main(["--version"], run), 1); } finally { process.stderr.write = w; }
  assert.match(err, /Python 3\.8 or newer/);
  assert.ok(!run.calls.some(([c, a]) => a.includes("venv")), "no venv attempted");
});

test("first run makes the venv, installs from GitHub, then runs tlav with the same arguments", () => {
  const run = fakeRun((cmd, args) => {
    if (args.includes("venv")) {
      // pretend venv made the python and pip later made tlav
      fs.mkdirSync(path.dirname(L.venvPython(venv)), { recursive: true });
      fs.writeFileSync(L.venvPython(venv), "");
    }
    if (args.includes("pip")) fs.writeFileSync(L.tlavExe(venv), "");
    if (cmd === L.tlavExe(venv)) return { status: 7 };
  });
  const w = process.stderr.write;
  process.stderr.write = () => true;
  let code;
  try { code = L.main(["chat", "--port", "9000"], run); } finally { process.stderr.write = w; }
  assert.strictEqual(code, 7, "exit code passed through");
  const venvCall = run.calls.find(([, a]) => a.includes("venv"));
  assert.deepStrictEqual(venvCall[1].slice(-4), ["-m", "venv", "--clear", venv]);
  const pip = run.calls.find(([, a]) => a.includes("pip"));
  assert.strictEqual(pip[0], L.venvPython(venv));
  assert.ok(pip[1].includes(L.SOURCE) && pip[1].includes("--upgrade"));
  const last = run.calls[run.calls.length - 1];
  assert.deepStrictEqual(last, [L.tlavExe(venv), ["chat", "--port", "9000"]]);
  assert.strictEqual(process.listenerCount("SIGINT"), 0, "Ctrl+C handler removed after Tlav exits");
});

test("later runs go straight to tlav", () => {
  const run = fakeRun(() => ({ status: 0 }));
  assert.strictEqual(L.main(["--version"], run), 0);
  assert.strictEqual(run.calls.length, 1);
  assert.strictEqual(run.calls[0][0], L.tlavExe(venv));
});

test("a blocked tlav.exe: Tlav starts through Python instead", () => {
  const run = fakeRun((cmd) => (cmd === L.tlavExe(venv) ? { error: new Error("spawnSync UNKNOWN") } : { status: 5 }));
  assert.strictEqual(L.main(["list"], run), 5);
  assert.deepStrictEqual(run.calls[1], [L.venvPython(venv), ["-m", "tlav", "list"]]);
});

test("a half-made environment (python3-venv was missing) is made again", () => {
  fs.rmSync(venv, { recursive: true, force: true });
  fs.mkdirSync(path.dirname(L.venvPython(venv)), { recursive: true });
  fs.writeFileSync(L.venvPython(venv), "");
  let made = false;
  const run = fakeRun((cmd, args) => {
    if (args.includes("venv")) { made = true; return { status: 0 }; }
    if (args.includes("pip")) return { status: made ? 0 : 1 };          // no pip in it until it's made again
    return { status: 0 };
  });
  const w = process.stderr.write; process.stderr.write = () => true;
  let err; try { err = L.setUp(["python3"], venv, run); } finally { process.stderr.write = w; }
  assert.strictEqual(err, "");
  assert.ok(run.calls.some(([, a]) => a.includes("--clear") && a.includes("venv")));
});

test("package ships the launcher, Tlav's full code and the README", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, "../npm/package.json"), "utf8"));
  assert.strictEqual(pkg.name, "tlav-ai");
  assert.deepStrictEqual(pkg.bin, { tlav: "bin/tlav.js" }, "the command stays tlav");
  assert.deepStrictEqual(pkg.files, ["bin/", "python/", "README.md"]);
  assert.strictEqual(pkg.scripts.prepack, "node scripts/bundle.js", "the code is bundled on every pack and publish");
  assert.ok(!pkg.dependencies, "no dependencies");
  assert.ok(fs.readFileSync(path.join(__dirname, "../npm/bin/tlav.js"), "utf8").startsWith("#!/usr/bin/env node"));
});

test("the bundle copies Tlav's code without caches, and refuses a version mismatch", () => {
  const B = require("../npm/scripts/bundle.js");
  const pyDir = path.join(__dirname, "../npm/python");
  const had = fs.existsSync(pyDir);
  const pkgPath = path.join(__dirname, "../npm/package.json");
  const original = fs.readFileSync(pkgPath, "utf8");
  try {
    const { version } = B.bundle();
    assert.strictEqual(version, B.tlavVersion());
    for (const f of ["pyproject.toml", "LICENSE", "README.md", "tlav/__init__.py", "tlav/cli.py", "tlav/web/index.html", "tlav/data/whats_new.json"]) {
      assert.ok(fs.existsSync(path.join(pyDir, f)), f + " bundled");
    }
    const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? [e.name, ...walk(path.join(d, e.name))] : [e.name]));
    assert.ok(!walk(pyDir).some((n) => n === "__pycache__" || n.endsWith(".pyc")), "no caches");

    // the launcher, loaded fresh, now installs from its own copy
    const { spawnSync } = require("child_process");
    const r = spawnSync(process.execPath, ["-e", "const L=require(" + JSON.stringify(path.join(__dirname, "../npm/bin/tlav.js")) + ");console.log(L.SOURCE===L.BUNDLED)"],
      { encoding: "utf8", env: Object.assign({}, process.env, { TLAV_SOURCE: "" }) });
    assert.strictEqual(r.stdout.trim(), "true", "installs the bundled code");

    fs.writeFileSync(pkgPath, JSON.stringify(Object.assign(JSON.parse(original), { version: "9.9.9" })));
    assert.throws(() => B.bundle(), /must match/);
  } finally {
    fs.writeFileSync(pkgPath, original);
    if (!had) fs.rmSync(pyDir, { recursive: true, force: true });
  }
});

/* ---------- install counter ---------- */
function fakeRes() {
  const res = { statusCode: 0, headers: {}, body: undefined };
  res.setHeader = (k, v) => { res.headers[k.toLowerCase()] = v; };
  res.end = (b) => { res.body = b; };
  return res;
}

function fakeNet({ redisDown = false, githubDown = false, traffic = null, views = null, starsRefused = false, starCount = 8 } = {}) {
  const db = {};
  const calls = [];
  const fetch = async (url, opts = {}) => {
    calls.push(url);
    if (url.startsWith("https://redis.test/")) {
      if (redisDown) throw new Error("down");
      assert.strictEqual(opts.headers.Authorization, "Bearer tok");
      const out = JSON.parse(opts.body).map(([cmd, ...a]) => {
        if (cmd === "INCR") { db[a[0]] = (db[a[0]] || 0) + 1; return { result: db[a[0]] }; }
        if (cmd === "MGET") return { result: a.map((k) => (k in db ? String(db[k]) : null)) };
        if (cmd === "HSET") { const h = (db[a[0]] = db[a[0]] || {}); for (let i = 1; i < a.length; i += 2) h[a[i]] = a[i + 1]; return { result: 1 }; }
        if (cmd === "SET") { db[a[0]] = a[1]; return { result: "OK" }; }
        if (cmd === "GET") return { result: a[0] in db ? db[a[0]] : null };
        if (cmd === "HGETALL") return { result: Object.entries(db[a[0]] || {}).flat() };
        throw new Error("unexpected " + cmd);
      });
      return { ok: true, json: async () => out };
    }
    if (url.startsWith("https://raw.githubusercontent.com/")) {
      if (githubDown) throw new Error("down");
      return { ok: true, text: async () => "#!/bin/sh\necho " + path.basename(url) + "\n" };
    }
    if (url.includes("api.npmjs.org/downloads/range")) return { ok: true, json: async () => ({ downloads: [{ day: "2026-12-12", downloads: 4 }, { day: "2026-12-13", downloads: 6 }] }) };
    if (url.includes("api.npmjs.org/downloads/point")) return { ok: true, json: async () => ({ downloads: 42 }) };
    if (url.endsWith("/repos/ArhaanDev24/Tlav")) return { ok: true, json: async () => ({ stargazers_count: starCount }) };
    if (url.includes("/stargazers") && starsRefused) return { ok: false, status: 403, json: async () => ({ message: "Resource not accessible by personal access token" }) };
    if (url.includes("/stargazers")) {
      assert.strictEqual(opts.headers.Accept, "application/vnd.github.star+json");
      return { ok: true, json: async () => [{ starred_at: "2026-11-26T12:00:00Z" }, { starred_at: "2026-12-01T09:00:00Z" }, { starred_at: "2026-12-01T10:00:00Z" }] };
    }
    if (url.includes("/traffic/views")) return views ? { ok: true, json: async () => views } : { ok: false, status: 403 };
    if (url.includes("/traffic/clones")) {
      assert.match(opts.headers.Authorization, /^Bearer /);
      return traffic ? { ok: true, json: async () => traffic } : { ok: false, status: 403 };
    }
    if (url.includes("api.github.com")) return { ok: true, json: async () => [
      { name: "engines-2", published_at: "2026-12-09T10:00:00Z", assets: [{ download_count: 5 }, { download_count: 2 }] },
      { tag_name: "engines-1", published_at: "2026-12-03T10:00:00Z", assets: [{ download_count: 1 }] }] };
    return { ok: false, status: 404 };
  };
  return { fetch, db, calls };
}

const install = require("../api/install.js");
const stats = require("../api/stats.js");
const NOW = Date.parse("2026-12-13T10:00:00Z");
process.env.KV_REST_API_URL = "https://redis.test/";
process.env.KV_REST_API_TOKEN = "tok";

test("curl gets the real script and one install is counted, by day and in total", async () => {
  const net = fakeNet(), res = fakeRes();
  await install({ url: "/api/install?os=sh", method: "GET", headers: { "user-agent": "curl/8.5.0" } }, res, { fetch: net.fetch, now: NOW });
  assert.strictEqual(res.statusCode, 200);
  assert.match(res.body, /echo install\.sh/);
  assert.match(res.headers["content-type"], /text\/plain/);
  assert.deepStrictEqual(net.db, { "installs:sh:2026-12-13": 1, "installs:sh:total": 1 });
});

test("an ?os= that is a built-in name of objects is just the usual script", async () => {
  for (const os of ["constructor", "toString", "__proto__", "hasOwnProperty"]) {
    const net = fakeNet(), res = fakeRes();
    await install({ url: "/api/install?os=" + os, method: "GET", headers: { "user-agent": "curl/8.5.0" } }, res, { fetch: net.fetch, now: NOW });
    assert.strictEqual(res.statusCode, 200, os);
    assert.match(res.body, /echo install\.sh/, os);
    assert.deepStrictEqual(net.db, { "installs:sh:2026-12-13": 1, "installs:sh:total": 1 }, os);
  }
});

test("the daily sync refuses everyone while CRON_SECRET isn't set", async () => {
  delete process.env.CRON_SECRET;
  const sync = require("../api/sync.js"), res = fakeRes();
  let called = 0;
  await sync({ headers: { authorization: "Bearer " } }, res, { fetch: async () => { called++; return { ok: false, status: 500 }; } });
  assert.strictEqual(res.statusCode, 401);
  assert.strictEqual(called, 0);
  const page = require("fs").readFileSync(require("path").join(__dirname, "..", "site", "stats.html"), "utf8");
  assert.ok(/else if \(i\) parts\.push/.test(page), "a day with no install counts is left out of the tooltip, not a crash");
});

test("PowerShell counts as Windows; Wget counts; browsers and bots don't", async () => {
  const net = fakeNet();
  const hit = (os, ua) => install({ url: "/api/install?os=" + os, method: "GET", headers: { "user-agent": ua } }, fakeRes(), { fetch: net.fetch, now: NOW });
  await hit("ps1", "Mozilla/5.0 (Windows NT; Windows NT 10.0; en-US) WindowsPowerShell/5.1.22621.4111");
  await hit("ps1", "Mozilla/5.0 (Windows NT 10.0; Microsoft Windows 10.0.22631; en-US) PowerShell/7.4.6");
  await hit("sh", "Wget/1.21.4");
  await hit("sh", "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/131 Safari/537.36");
  await hit("sh", "Googlebot/2.1");
  assert.deepStrictEqual(net.db, { "installs:ps1:2026-12-13": 2, "installs:ps1:total": 2, "installs:sh:2026-12-13": 1, "installs:sh:total": 1 });
});

test("the counter being down never stops an install", async () => {
  const net = fakeNet({ redisDown: true }), res = fakeRes();
  await install({ url: "/api/install?os=ps1", method: "GET", headers: { "user-agent": "curl/8" } }, res, { fetch: net.fetch, now: NOW });
  assert.strictEqual(res.statusCode, 200);
  assert.match(res.body, /install\.ps1/);
});

test("no counter set up: still serves; GitHub slow: sends the installer straight there", async () => {
  const url = process.env.KV_REST_API_URL;
  delete process.env.KV_REST_API_URL;
  try {
    const net = fakeNet(), res = fakeRes();
    await install({ url: "/api/install?os=sh", method: "GET", headers: { "user-agent": "curl/8" } }, res, { fetch: net.fetch, now: NOW });
    assert.strictEqual(res.statusCode, 200);
    assert.ok(!net.calls.some((u) => u.startsWith("https://redis.test")));
  } finally { process.env.KV_REST_API_URL = url; }
  const res2 = fakeRes();
  await install({ url: "/api/install?os=sh", method: "GET", headers: { "user-agent": "curl/8" } }, res2, { fetch: fakeNet({ githubDown: true }).fetch, now: NOW });
  assert.strictEqual(res2.statusCode, 302);
  assert.strictEqual(res2.headers.location, "https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/install.sh");
});

test("stats need the key; with it they add up", async () => {
  process.env.STATS_KEY = "a-long-secret-key-for-tests";
  stats._reset();
  const net = fakeNet();
  for (let i = 0; i < 3; i++) await install({ url: "/api/install?os=sh", method: "GET", headers: { "user-agent": "curl/8" } }, fakeRes(), { fetch: net.fetch, now: NOW });
  await install({ url: "/api/install?os=ps1", method: "GET", headers: { "user-agent": "PowerShell/7.4" } }, fakeRes(), { fetch: net.fetch, now: NOW - 86400000 });

  for (const auth of [undefined, "Bearer wrong", "Bearer "]) {
    const res = fakeRes();
    await stats({ url: "/api/stats", headers: auth ? { authorization: auth } : {} }, res, { fetch: net.fetch, now: NOW });
    assert.strictEqual(res.statusCode, 401);
    assert.ok(!/installs|total/.test(res.body), "nothing leaked");
  }
  const res = fakeRes();
  await stats({ url: "/api/stats", headers: { authorization: "Bearer a-long-secret-key-for-tests" } }, res, { fetch: net.fetch, now: NOW });
  assert.strictEqual(res.statusCode, 200);
  assert.strictEqual(res.headers["cache-control"], "no-store");
  const d = JSON.parse(res.body);
  assert.deepStrictEqual(d.total, { sh: 3, ps1: 1 });
  assert.strictEqual(d.launch, "2026-11-26");
  assert.strictEqual(d.days.length, 18, "every day from launch (Nov 26) to today (Dec 13)");
  assert.strictEqual(d.days[0].day, "2026-11-26");
  assert.deepStrictEqual(d.days[17], { day: "2026-12-13", sh: 3, ps1: 0 });
  assert.deepStrictEqual(d.days[16], { day: "2026-12-12", sh: 0, ps1: 1 });
  assert.strictEqual(d.stars.total, 3, "stars keep their dates, back to launch day");
  assert.deepStrictEqual(d.stars.days[0], { day: "2026-11-26", n: 1 });
  assert.deepStrictEqual(d.stars.days[5], { day: "2026-12-01", n: 2 });
  assert.deepStrictEqual(d.releaseList, [{ name: "engines-2", tag: "", day: "2026-12-09", n: 7 }, { name: "engines-1", tag: "engines-1", day: "2026-12-03", n: 1 }]);
  assert.deepStrictEqual(d.npm, { year: 42, month: 10, days: [{ day: "2026-12-12", n: 4 }, { day: "2026-12-13", n: 6 }] });
  assert.strictEqual(d.releases, 8);
});

test("a short or missing STATS_KEY locks the stats", async () => {
  process.env.STATS_KEY = "short";
  const res = fakeRes();
  await stats({ url: "/api/stats", headers: { authorization: "Bearer short" } }, res, { fetch: fakeNet().fetch, now: NOW });
  assert.strictEqual(res.statusCode, 401);
});

test("GitHub clones are copied in each day and kept after GitHub forgets them", async () => {
  process.env.STATS_KEY = "a-long-secret-key-for-tests";
  process.env.GITHUB_TOKEN = "gh-test";
  stats._reset();
  const traffic = { count: 9, uniques: 4, clones: [
    { timestamp: "2026-12-11T00:00:00Z", count: 4, uniques: 2 },
    { timestamp: "2026-12-13T00:00:00Z", count: 5, uniques: 3 },
  ] };
  const views = { count: 30, uniques: 6, views: [{ timestamp: "2026-12-12T00:00:00Z", count: 30, uniques: 6 }] };
  const net = fakeNet({ traffic, views });
  net.db.clones = { "2026-10-01": "20" }; // a day GitHub no longer shows, saved earlier
  net.db["clones-uniques"] = { "2026-10-01": "7" };
  const res = fakeRes();
  await stats({ url: "/api/stats", headers: { authorization: "Bearer a-long-secret-key-for-tests" } }, res, { fetch: net.fetch, now: NOW });
  const c = JSON.parse(res.body).clones;
  assert.strictEqual(c.connected, true);
  assert.strictEqual(c.total, 29, "old saved day plus GitHub's 14 days");
  assert.strictEqual(c.since, "2026-10-01");
  assert.strictEqual(c.last14, 9);
  assert.strictEqual(c.uniques14, 4, "GitHub's own 14-day uniques (4), not a sum of days (5)");
  assert.strictEqual(c.days.length, 18);
  const v = JSON.parse(res.body).views;
  assert.deepStrictEqual([v.connected, v.since, v.last14, v.uniques14], [true, "2026-12-12", 30, 6], "visits are saved like clones");
  assert.deepStrictEqual(c.days[17], { day: "2026-12-13", n: 5, u: 3 });

  // the same day seen again later is replaced, not added twice
  traffic.clones[1].count = 6;
  const sync = require("../api/sync.js");
  process.env.CRON_SECRET = "cron-secret";
  const locked = fakeRes();
  await sync({ headers: {} }, locked, { fetch: net.fetch });
  assert.strictEqual(locked.statusCode, 401);
  const ok = fakeRes();
  await sync({ headers: { authorization: "Bearer cron-secret" } }, ok, { fetch: net.fetch });
  assert.deepStrictEqual(JSON.parse(ok.body), { ok: true });
  assert.strictEqual(net.db.clones["2026-12-13"], "6");
  assert.strictEqual(Object.keys(net.db.clones).length, 3);
  delete process.env.CRON_SECRET;
});

test("stars without dates: the kept history plus each day's total", async () => {
  process.env.STATS_KEY = "a-long-secret-key-for-tests";
  stats._reset();
  const net = fakeNet({ starsRefused: true, starCount: 11 });
  net.db["stars-total"] = { "2026-12-13": "8" };
  const DEC16 = Date.parse("2026-12-16T10:00:00Z");
  const res = fakeRes();
  await stats({ url: "/api/stats", headers: { authorization: "Bearer a-long-secret-key-for-tests" } }, res, { fetch: net.fetch, now: DEC16 });
  const st = JSON.parse(res.body).stars;
  assert.strictEqual(st.total, 11);
  const by = Object.fromEntries(st.days.filter((x) => x.n).map((x) => [x.day, x.n]));
  assert.deepStrictEqual(by, { "2026-11-27": 1, "2026-11-30": 1, "2026-12-09": 2, "2026-12-10": 2, "2026-12-12": 1, "2026-12-13": 1, "2026-12-16": 3 });
  assert.strictEqual(net.db["stars-total"]["2026-12-16"], "11", "today's total is saved");
});

test("no GitHub token: clones say not connected, the rest still works", async () => {
  delete process.env.GITHUB_TOKEN;
  process.env.STATS_KEY = "a-long-secret-key-for-tests";
  stats._reset();
  const res = fakeRes();
  await stats({ url: "/api/stats", headers: { authorization: "Bearer a-long-secret-key-for-tests" } }, res, { fetch: fakeNet().fetch, now: NOW });
  const d = JSON.parse(res.body);
  assert.deepStrictEqual(d.clones, { connected: false });
  assert.deepStrictEqual(d.total, { sh: 0, ps1: 0 });
});

(async () => {
  for (const [name, fn] of tests) {
    try { await fn(); console.log("ok   " + name); } catch (e) { failed++; console.log("FAIL " + name + "\n     " + (e && e.stack || e)); }
  }
  fs.rmSync(scratch, { recursive: true, force: true });
  console.log(failed ? `${failed} failed` : `all ${tests.length} passed`);
  process.exit(failed ? 1 : 0);
})();

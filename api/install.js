// Serves install.sh / install.ps1 and counts the download: one number per day.
// Nothing about the person is stored: no address, no identifier, no cookie.
// If counting fails or isn't set up, the script is served all the same.

const SOURCE = "https://raw.githubusercontent.com/ArhaanDev24/Tlav/main/";
const FILES = { sh: "install.sh", ps1: "install.ps1" };
// curl, Wget and PowerShell fetch the script to run it; browsers and bots don't count.
const INSTALLER = /^(curl|wget)\/|WindowsPowerShell\/|PowerShell\//i;
const WAIT = 1500;

function store() {
  const url = process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL;
  const token = process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN;
  return url && token ? { url: url.replace(/\/+$/, ""), token } : null;
}

function day(now) {
  return new Date(now).toISOString().slice(0, 10);
}

async function redis(commands, fetchImpl, wait = WAIT) {
  const s = store();
  if (!s) return null;
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), wait);
  try {
    const r = await fetchImpl(s.url + "/pipeline", {
      method: "POST",
      headers: { Authorization: "Bearer " + s.token, "Content-Type": "application/json" },
      body: JSON.stringify(commands),
      signal: ctl.signal,
    });
    return r.ok ? await r.json() : null;
  } finally {
    clearTimeout(t);
  }
}

async function count(os, now, fetchImpl) {
  try {
    await redis([["INCR", `installs:${os}:${day(now)}`], ["INCR", `installs:${os}:total`]], fetchImpl);
  } catch (e) {
    /* counting never breaks an install */
  }
}

async function script(file, fetchImpl) {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), 8000);
  try {
    const r = await fetchImpl(SOURCE + file, { signal: ctl.signal });
    return r.ok ? await r.text() : null;
  } catch (e) {
    return null;
  } finally {
    clearTimeout(t);
  }
}

async function handler(req, res, deps = {}) {
  const fetchImpl = deps.fetch || fetch;
  const url = new URL(req.url, "http://x");
  const want = url.searchParams.get("os");
  const os = want && Object.prototype.hasOwnProperty.call(FILES, want) ? want : "sh";   // never "constructor" and the like
  const ua = String((req.headers && req.headers["user-agent"]) || "");
  const counting = INSTALLER.test(ua) && req.method !== "HEAD" ? count(os, deps.now || Date.now(), fetchImpl) : null;
  const [body] = await Promise.all([script(FILES[os], fetchImpl), counting]);
  if (body === null) {
    // GitHub didn't answer in time: send the installer straight there (curl -L and irm follow).
    res.statusCode = 302;
    res.setHeader("Location", SOURCE + FILES[os]);
    res.setHeader("Cache-Control", "no-store");
    return res.end();
  }
  res.statusCode = 200;
  res.setHeader("Content-Type", "text/plain; charset=utf-8");
  res.setHeader("Cache-Control", "public, max-age=300");
  res.end(req.method === "HEAD" ? undefined : body);
}

module.exports = handler;
module.exports.handler = handler;
module.exports.INSTALLER = INSTALLER;
module.exports.day = day;
module.exports.redis = redis;

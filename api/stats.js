// Install numbers for the owner only: needs "Authorization: Bearer <STATS_KEY>".
const crypto = require("crypto");
const { day, redis } = require("./install.js");

const OSES = ["sh", "ps1"];
const DAYS = 30;
const PUBLIC_TTL = 10 * 60 * 1000;
let publicCache = { at: 0, data: null };

function allowed(req) {
  const want = process.env.STATS_KEY || "";
  const got = String((req.headers && req.headers.authorization) || "").replace(/^Bearer\s+/i, "");
  if (want.length < 16 || !got) return false;
  const a = crypto.createHash("sha256").update(want).digest();
  const b = crypto.createHash("sha256").update(got).digest();
  return crypto.timingSafeEqual(a, b);
}

async function getJSON(url, fetchImpl, extra = {}) {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), 4000);
  try {
    const r = await fetchImpl(url, { signal: ctl.signal, headers: Object.assign({ "User-Agent": "tlav-stats", Accept: "application/json" }, extra) });
    return r.ok ? await r.json() : null;
  } catch (e) {
    return null;
  } finally {
    clearTimeout(t);
  }
}

async function publicNumbers(now, fetchImpl) {
  if (publicCache.data && now - publicCache.at < PUBLIC_TTL) return publicCache.data;
  const [month, year, releases] = await Promise.all([
    getJSON("https://api.npmjs.org/downloads/range/last-month/tlav-ai", fetchImpl),
    getJSON("https://api.npmjs.org/downloads/point/last-year/tlav-ai", fetchImpl),
    // GitHub allows few anonymous lookups from shared addresses; an optional GITHUB_TOKEN lifts that.
    getJSON("https://api.github.com/repos/ArhaanDev24/Tlav/releases?per_page=100", fetchImpl,
      process.env.GITHUB_TOKEN ? { Authorization: "Bearer " + process.env.GITHUB_TOKEN } : {}),
  ]);
  const npmDays = month && Array.isArray(month.downloads) ? month.downloads.map((d) => ({ day: d.day, n: d.downloads })) : null;
  const data = {
    npm: npmDays || year ? {
      year: year && typeof year.downloads === "number" ? year.downloads : null,
      month: npmDays ? npmDays.reduce((s, d) => s + d.n, 0) : null,
      days: npmDays || [],
    } : null,
    releases: Array.isArray(releases)
      ? releases.reduce((s, r) => s + (r.assets || []).reduce((t, a) => t + (a.download_count || 0), 0), 0)
      : null,
  };
  // a lookup that failed keeps its last good number
  const last = publicCache.data || {};
  if (data.npm === null) data.npm = last.npm || null;
  if (data.releases === null) data.releases = last.releases == null ? null : last.releases;
  publicCache = { at: now, data };
  return data;
}

// GitHub keeps clone numbers for 14 days only, and shows them only with a token that can read the
// repo's traffic. Each day's number is copied into the store (by the daily job and on each look),
// so the history grows past 14 days.
const REPO = "ArhaanDev24/Tlav";

async function syncClones(fetchImpl) {
  const token = process.env.GITHUB_TOKEN;
  if (!token) return false;
  const t = await getJSON(`https://api.github.com/repos/${REPO}/traffic/clones?per=day`, fetchImpl, { Authorization: "Bearer " + token });
  if (!t || !Array.isArray(t.clones)) return false;
  // GitHub's own 14-day totals: its "uniques" counts a person once across the 14 days
  const window14 = ["SET", "clones-14", JSON.stringify({ count: t.count || 0, uniques: t.uniques || 0 })];
  if (!t.clones.length) { try { await redis([window14], fetchImpl); } catch (e) { /* kept for next time */ } return true; }
  const count = ["HSET", "clones"], uniq = ["HSET", "clones-uniques"];
  t.clones.forEach((c) => {
    const d = String(c.timestamp).slice(0, 10);
    count.push(d, String(c.count || 0));
    uniq.push(d, String(c.uniques || 0));
  });
  try { return !!(await redis([count, uniq, window14], fetchImpl)); } catch (e) { return false; }
}

function pairs(flat) {
  const out = {};
  if (Array.isArray(flat)) for (let i = 0; i + 1 < flat.length; i += 2) out[flat[i]] = Number(flat[i + 1]) || 0;
  return out;
}

async function clones(days, fetchImpl) {
  const synced = await syncClones(fetchImpl);
  let out;
  try { out = await redis([["HGETALL", "clones"], ["HGETALL", "clones-uniques"], ["GET", "clones-14"]], fetchImpl); } catch (e) { out = null; }
  if (!out) return null;
  const c = pairs(out[0] && out[0].result), u = pairs(out[1] && out[1].result);
  const known = Object.keys(c).sort();
  if (!known.length && !synced) return { connected: false };
  const sum = (o, ks) => ks.reduce((s, k) => s + (o[k] || 0), 0);
  const last14 = days.slice(-14);
  let w = null;
  try { w = out[2] && out[2].result ? JSON.parse(out[2].result) : null; } catch (e) { w = null; }
  return {
    connected: synced || known.length > 0,
    total: sum(c, known),
    since: known[0] || null,
    last14: w ? w.count : sum(c, last14),
    uniques14: w ? w.uniques : null,
    days: days.map((d) => ({ day: d, n: c[d] || 0, u: u[d] || 0 })),
  };
}

async function handler(req, res, deps = {}) {
  const fetchImpl = deps.fetch || fetch;
  const now = deps.now || Date.now();
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("X-Robots-Tag", "noindex");
  if (!allowed(req)) {
    res.statusCode = 401;
    return res.end(JSON.stringify({ error: "key" }));
  }
  const days = [];
  for (let i = DAYS - 1; i >= 0; i--) days.push(day(now - i * 86400000));
  const keys = [];
  OSES.forEach((os) => keys.push(`installs:${os}:total`));
  days.forEach((d) => OSES.forEach((os) => keys.push(`installs:${os}:${d}`)));
  let values = null;
  try {
    const out = await redis([["MGET", ...keys]], fetchImpl);
    values = out && out[0] && Array.isArray(out[0].result) ? out[0].result.map((v) => Number(v) || 0) : null;
  } catch (e) {
    values = null;
  }
  const [pub, cl] = await Promise.all([publicNumbers(now, fetchImpl), values ? clones(days, fetchImpl) : null]);
  const body = { store: values !== null, npm: pub.npm, releases: pub.releases, clones: cl };
  if (values) {
    body.total = { sh: values[0], ps1: values[1] };
    body.days = days.map((d, i) => ({ day: d, sh: values[2 + i * 2], ps1: values[3 + i * 2] }));
  }
  res.statusCode = 200;
  res.end(JSON.stringify(body));
}

module.exports = handler;
module.exports.handler = handler;
module.exports.syncClones = syncClones;
module.exports._reset = () => { publicCache = { at: 0, data: null }; };

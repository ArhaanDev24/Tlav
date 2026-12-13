// The daily job (vercel.json "crons"): copies GitHub's clone and visit numbers into the store
// before GitHub forgets them (it keeps 14 days). With CRON_SECRET set, only Vercel's job may call it.
const { syncAll } = require("./stats.js");

async function handler(req, res, deps = {}) {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  const secret = process.env.CRON_SECRET;
  const auth = String((req.headers && req.headers.authorization) || "");
  if (secret && auth !== "Bearer " + secret) {
    res.statusCode = 401;
    return res.end(JSON.stringify({ error: "key" }));
  }
  const ok = await syncAll(deps.fetch || fetch);
  res.statusCode = 200;
  res.end(JSON.stringify({ ok }));
}

module.exports = handler;
module.exports.handler = handler;

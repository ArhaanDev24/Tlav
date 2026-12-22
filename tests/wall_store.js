// A tiny stand-in for the store (Upstash's REST pipeline), for test_wall.js and for trying the page locally.
module.exports = () => {
  const db = {}, z = {};
  const one = ([cmd, ...a]) => {
    switch (cmd) {
      case "INCR": return (db[a[0]] = Number(db[a[0]] || 0) + 1);
      case "EXPIRE": return 1;
      case "SET": db[a[0]] = a[1]; return "OK";
      case "GET": return a[0] in db ? db[a[0]] : null;
      case "MGET": return a.map((k) => (k in db ? db[k] : null));
      case "EXISTS": return a[0] in db ? 1 : 0;
      case "DEL": a.forEach((k) => delete db[k]); return a.length;
      case "ZADD": (z[a[0]] = z[a[0]] || {})[a[2]] = Number(a[1]); return 1;
      case "ZREM": if (z[a[0]]) delete z[a[0]][a[1]]; return 1;
      case "ZCARD": return Object.keys(z[a[0]] || {}).length;
      case "ZSCORE": return z[a[0]] && a[1] in z[a[0]] ? String(z[a[0]][a[1]]) : null;
      case "ZREVRANGE": return Object.entries(z[a[0]] || {}).sort((x, y) => y[1] - x[1]).slice(Number(a[1]), Number(a[2]) + 1).map((x) => x[0]);
      default: throw new Error("unexpected " + cmd);
    }
  };
  return { db, z, fetch: async (url, opts) => ({ ok: true, json: async () => JSON.parse(opts.body).map((c) => ({ result: one(c) })) }) };
};

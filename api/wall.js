// The wall of old computers (tlav.online/wall): people send a photo of an old PC running Tlav, and the ones
// the owner approves are shown. Kept in the same store as the install counter:
//   wall:item:ID   {pc, story, name, at, w, h, take}     wall:photo:ID   the JPEG, base64
//   wall:pending / wall:live                              IDs by time
// Nothing shows before a yes from the owner ("Authorization: Bearer <STATS_KEY>", like /stats). A photo's hidden
// data (where and with which phone it was taken) is cut out here too, not only in the browser. The person gets a
// private link that takes their photo down. Their internet address is only used, scrambled, to stop floods.
const crypto = require("crypto");
const { redis, day } = require("./install.js");
const { allowed } = require("./stats.js");

const MAX_PHOTO = 420 * 1024;      // bytes; the page makes them smaller than this
const MAX_PENDING = 300;
const PER_HOUR = 5, PER_DAY = 200;
const SLOW = 8000;

const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");
const oneLine = (v, n) => String(v == null ? "" : v).replace(/[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]+/g, " ").replace(/\s+/g, " ").trim().slice(0, n);

// A JPEG without its hidden parts (EXIF with the place it was taken, comments, colour profiles), and its size.
// null when it isn't a whole JPEG.
function cleanJpeg(buf) {
  if (buf.length < 200 || buf[0] !== 0xff || buf[1] !== 0xd8) return null;
  const keep = [buf.subarray(0, 2)];
  let i = 2, w = 0, h = 0;
  while (i + 4 <= buf.length) {
    if (buf[i] !== 0xff) return null;
    const m = buf[i + 1];
    if (m === 0xff) { i++; continue; }                       // filler
    const len = buf.readUInt16BE(i + 2);
    if (len < 2 || i + 2 + len > buf.length) return null;
    if (m === 0xda) {                                        // the picture itself, up to the end mark
      const end = buf.lastIndexOf(Buffer.from([0xff, 0xd9]));
      if (!w || !h || end < i) return null;
      keep.push(buf.subarray(i, end + 2));
      return { data: Buffer.concat(keep), w, h };
    }
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
      if (len < 8) return null;
      h = buf.readUInt16BE(i + 5); w = buf.readUInt16BE(i + 7);
    }
    const hidden = (m >= 0xe1 && m <= 0xef && m !== 0xee) || m === 0xfe;      // (0xee: needed to read some colours)
    if (!hidden) keep.push(buf.subarray(i, i + 2 + len));
    i += 2 + len;
  }
  return null;
}

async function run(commands, fetchImpl) {
  const out = await redis(commands, fetchImpl, SLOW);
  if (!Array.isArray(out) || out.some((x) => x && x.error)) throw new Error("store");
  return out.map((x) => x && x.result);
}

async function items(set, fetchImpl, max) {
  const [ids] = await run([["ZREVRANGE", set, "0", String(max - 1)]], fetchImpl);
  if (!ids || !ids.length) return [];
  const [raw] = await run([["MGET", ...ids.map((id) => "wall:item:" + id)]], fetchImpl);
  return ids.map((id, i) => {
    try { const { pc, story, name, at, w, h } = JSON.parse(raw[i]); return { id, pc, story, name, at, w, h }; } catch (e) { return null; }
  }).filter(Boolean);
}

const erase = (id, fetchImpl) => run([["ZREM", "wall:live", id], ["ZREM", "wall:pending", id], ["DEL", "wall:item:" + id, "wall:photo:" + id]], fetchImpl);

async function handler(req, res, deps = {}) {
  const fetchImpl = deps.fetch || fetch, now = deps.now || Date.now();
  const url = new URL(req.url, "http://x"), q = url.searchParams, head = req.headers || {};
  const send = (code, body, cache) => {
    res.statusCode = code;
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", cache || "no-store");
    res.end(JSON.stringify(body));
  };
  const no = (code, error) => send(code, { error });
  try {
    if (req.method === "GET" || req.method === "HEAD") {
      const id = q.get("photo");
      if (id !== null) {
        if (!/^[0-9a-f]{16}$/.test(id)) return no(404, "No such photo.");
        const [live, photo] = await run([["ZSCORE", "wall:live", id], ["GET", "wall:photo:" + id]], fetchImpl);
        if (!photo || (live == null && !allowed(req))) return no(404, "No such photo.");
        res.statusCode = 200;
        res.setHeader("Content-Type", "image/jpeg");
        res.setHeader("Cache-Control", live == null ? "no-store" : "public, max-age=3600, s-maxage=3600");
        return res.end(Buffer.from(photo, "base64"));
      }
      if (q.get("review") !== null) {
        if (!allowed(req)) return no(401, "key");
        return send(200, { pending: await items("wall:pending", fetchImpl, MAX_PENDING), live: await items("wall:live", fetchImpl, 500) });
      }
      return send(200, { items: await items("wall:live", fetchImpl, 500) }, "public, max-age=30, s-maxage=60");
    }
    if (req.method !== "POST") return no(405, "Not that way.");
    if (head.origin) {
      let from = ""; try { from = new URL(head.origin).host; } catch (e) { from = ""; }
      if (from !== head.host) return no(403, "Send it from tlav.online/wall.");
    }
    let b; try { b = typeof req.body === "string" ? JSON.parse(req.body) : req.body; } catch (e) { b = null; }
    if (!b || typeof b !== "object") return no(400, "That didn't arrive whole. Try again.");

    const act = q.get("do");
    if (act) {
      const id = String(b.id || "");
      if (!/^[0-9a-f]{16}$/.test(id)) return no(404, "No such photo.");
      if (act === "withdraw") {
        const [raw] = await run([["GET", "wall:item:" + id]], fetchImpl);
        let take = ""; try { take = JSON.parse(raw).take || ""; } catch (e) { take = ""; }
        const got = sha(String(b.take || ""));
        if (take.length !== got.length || !crypto.timingSafeEqual(Buffer.from(take), Buffer.from(got))) return no(404, "That photo is gone already, or the link isn't complete.");
        await erase(id, fetchImpl);
        return send(200, { ok: true });
      }
      if (!allowed(req)) return no(401, "key");
      if (act === "remove") { await erase(id, fetchImpl); return send(200, { ok: true }); }
      if (act === "approve") {
        const [there] = await run([["EXISTS", "wall:item:" + id]], fetchImpl);
        if (!there) return no(404, "That one was taken down.");
        await run([["ZADD", "wall:live", String(now), id], ["ZREM", "wall:pending", id]], fetchImpl);
        return send(200, { ok: true });
      }
      return no(400, "Unknown.");
    }

    // a new photo
    if (b.website) return send(200, { ok: true });            // a box people don't see: only programs fill it in
    const pc = oneLine(b.pc, 80), story = oneLine(b.story, 280), name = oneLine(b.name, 40);
    if (b.agree !== true) return no(400, "Tick the box that says we may show it.");
    if (pc.length < 2) return no(400, "Say which computer it is.");
    const m = /^data:image\/jpeg;base64,([A-Za-z0-9+/]+=*)$/.exec(typeof b.photo === "string" ? b.photo : "");
    if (!m) return no(400, "Add a photo first.");
    if (m[1].length > MAX_PHOTO * 4 / 3 + 4) return no(413, "That photo is too big.");
    const jpg = cleanJpeg(Buffer.from(m[1], "base64"));
    if (!jpg || jpg.w < 200 || jpg.h < 150 || jpg.w > 4000 || jpg.h > 4000) return no(400, "That photo couldn't be read. Try another one.");

    const today = day(now), hour = Math.floor(now / 3600000);
    const who = "wall:rate:" + sha(`${head["x-real-ip"] || head["x-forwarded-for"] || ""}|${hour}|${process.env.STATS_KEY || ""}`).slice(0, 32);
    const [mine] = await run([["INCR", who], ["EXPIRE", who, "3600"]], fetchImpl);
    if (mine > PER_HOUR) return no(429, "That's a few in a row. Send the next one in an hour.");
    const [all, , waiting] = await run([["INCR", "wall:day:" + today], ["EXPIRE", "wall:day:" + today, "172800"],
      ["ZCARD", "wall:pending"]], fetchImpl);
    if (all > PER_DAY || waiting >= MAX_PENDING) return no(429, "Too many photos arrived today. Please try again tomorrow.");

    const id = crypto.randomBytes(8).toString("hex"), take = crypto.randomBytes(16).toString("hex");
    await run([["SET", "wall:photo:" + id, jpg.data.toString("base64")],
      ["SET", "wall:item:" + id, JSON.stringify({ pc, story, name, at: now, w: jpg.w, h: jpg.h, take: sha(take) })],
      ["ZADD", "wall:pending", String(now), id]], fetchImpl);
    return send(200, { ok: true, id, take });
  } catch (e) {
    return no(503, "The wall isn't answering right now. Please try again in a few minutes.");
  }
}

module.exports = handler;
module.exports.handler = handler;
module.exports.cleanJpeg = cleanJpeg;

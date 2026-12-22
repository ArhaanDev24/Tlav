// The wall of old computers (api/wall.js): nothing shows without the owner's yes, hidden photo data is cut out,
// the private link deletes a photo, floods are stopped. Run: node tests/test_wall.js
const assert = require("assert");
process.env.KV_REST_API_URL = "https://redis.test/";
process.env.KV_REST_API_TOKEN = "tok";
process.env.STATS_KEY = "a-long-enough-stats-key";
const wall = require("../api/wall.js"), store = require("./wall_store.js");

// a JPEG's outline: size marker, picture data, end; `extra` segments go first
const seg = (m, body) => Buffer.concat([Buffer.from([0xff, m, (body.length + 2) >> 8, (body.length + 2) & 255]), body]);
const jpeg = (w = 800, h = 600, extra = []) => Buffer.concat([Buffer.from([0xff, 0xd8]), seg(0xe0, Buffer.from("JFIF\0\1\1\0\0\1\0\1\0\0")), ...extra,
  seg(0xc0, Buffer.from([8, h >> 8, h & 255, w >> 8, w & 255, 1, 1, 17, 0])), seg(0xda, Buffer.from([1, 1, 0, 0, 63, 0])), Buffer.alloc(300, 7), Buffer.from([0xff, 0xd9])]);
const url64 = (b) => "data:image/jpeg;base64," + b.toString("base64");
const good = (more) => Object.assign({ photo: url64(jpeg()), pc: "ThinkPad T430", story: "Back from the drawer", name: "Sam", agree: true }, more);
const KEY = { authorization: "Bearer " + process.env.STATS_KEY };

const world = () => {
  const s = store();
  return Object.assign(s, { ask: async (method, url, body, headers = {}, now = 1e12) => {
    const res = { headers: {}, setHeader(k, v) { this.headers[k.toLowerCase()] = v; }, end(b) { this.body = b; } };
    await wall({ method, url, body, headers: Object.assign({ host: "www.tlav.online", "x-real-ip": "203.0.113.5" }, headers) }, res, { fetch: s.fetch, now });
    return { code: res.statusCode, headers: res.headers, raw: res.body, json: /json/.test(res.headers["content-type"]) ? JSON.parse(res.body) : null };
  } });
};
const tests = [], test = (n, f) => tests.push([n, f]);

test("a photo waits, the owner says yes, then it shows; its private link deletes it", async () => {
  const w = world(), sent = await w.ask("POST", "/api/wall", good());
  assert.strictEqual(sent.code, 200);
  const { id, take } = sent.json, pic = "/api/wall?photo=" + id;
  assert.deepStrictEqual((await w.ask("GET", "/api/wall")).json.items, []);
  assert.strictEqual((await w.ask("GET", pic)).code, 404, "not to be seen before the yes");
  assert.strictEqual((await w.ask("GET", pic, null, KEY)).code, 200);
  assert.strictEqual((await w.ask("GET", "/api/wall?review", null, KEY)).json.pending.length, 1);
  assert.strictEqual((await w.ask("POST", "/api/wall?do=approve", { id }, KEY)).code, 200);
  const list = (await w.ask("GET", "/api/wall")).json.items;
  assert.deepStrictEqual(list, [{ id, pc: "ThinkPad T430", story: "Back from the drawer", name: "Sam", at: 1e12, w: 800, h: 600 }]);
  assert.ok(!JSON.stringify(list).includes("take") && !JSON.stringify(w.db).includes(take), "the link's secret isn't shown or kept");
  const shown = await w.ask("GET", pic);
  assert.ok(shown.code === 200 && shown.headers["content-type"] === "image/jpeg" && shown.raw.equals(jpeg()));
  assert.strictEqual((await w.ask("POST", "/api/wall?do=withdraw", { id, take: "0".repeat(32) })).code, 404);
  assert.strictEqual((await w.ask("POST", "/api/wall?do=withdraw", { id, take })).code, 200);
  assert.strictEqual((await w.ask("GET", pic)).code, 404);
  assert.ok(!Object.keys(w.db).some((k) => k.includes(id)));
});

test("only the owner's key reviews, approves and removes", async () => {
  const w = world(), { id } = (await w.ask("POST", "/api/wall", good())).json;
  for (const h of [{}, { authorization: "Bearer wrong-wrong-wrong-wrong" }]) {
    assert.strictEqual((await w.ask("GET", "/api/wall?review", null, h)).code, 401);
    for (const act of ["approve", "remove"]) assert.strictEqual((await w.ask("POST", "/api/wall?do=" + act, { id }, h)).code, 401);
  }
  assert.strictEqual((await w.ask("POST", "/api/wall?do=remove", { id }, KEY)).code, 200);
  assert.strictEqual((await w.ask("POST", "/api/wall?do=approve", { id }, KEY)).code, 404);
});

test("the place a photo was taken is cut out of it", () => {
  const spy = jpeg(800, 600, [seg(0xe1, Buffer.from("Exif\0\0GPS 51.5 -0.1")), seg(0xfe, Buffer.from("my phone"))]);
  const c = wall.cleanJpeg(spy);
  assert.ok(c.data.equals(jpeg()) && c.w === 800 && c.h === 600);
});

test("what isn't a photo, or isn't complete, is refused in plain words", async () => {
  const w = world();
  for (const [more, code] of [[{ photo: "" }, 400], [{ photo: "data:image/svg+xml;base64,AAAA" }, 400], [{ photo: url64(Buffer.alloc(500, 1)) }, 400],
    [{ photo: url64(jpeg().subarray(0, 60)) }, 400], [{ photo: url64(jpeg(50, 50)) }, 400], [{ photo: url64(Buffer.alloc(500000, 1)) }, 413], [{ pc: " " }, 400], [{ agree: "yes" }, 400]]) {
    const r = await w.ask("POST", "/api/wall", good(more));
    assert.ok(r.code === code && r.json.error.length > 5, JSON.stringify(more).slice(0, 60) + " " + r.code);
  }
  for (const b of [null, "{oops", 5]) assert.strictEqual((await w.ask("POST", "/api/wall", b)).code, 400);
  assert.strictEqual((await w.ask("POST", "/api/wall", good(), { origin: "https://evil.example" })).code, 403);
  assert.strictEqual((await w.ask("GET", "/api/wall?photo=../x")).code, 404);
  assert.deepStrictEqual(w.z, {});
  await w.ask("POST", "/api/wall", good({ website: "spam" }));
  assert.deepStrictEqual(w.z, {}, "a program that fills in the hidden box gets a yes and nothing is kept");
});

test("words are cleaned and cut to length", async () => {
  const w = world();
  await w.ask("POST", "/api/wall", good({ pc: "  A\n\u202eB  ", story: "x".repeat(900) }));
  const p = (await w.ask("GET", "/api/wall?review", null, KEY)).json.pending[0];
  assert.ok(p.pc === "A B" && p.story.length === 280);
});

test("one place can't flood the wall, and its address isn't kept", async () => {
  const w = world(), codes = [];
  for (let i = 0; i < 7; i++) codes.push((await w.ask("POST", "/api/wall", good())).code);
  assert.deepStrictEqual(codes, [200, 200, 200, 200, 200, 429, 429]);
  assert.strictEqual((await w.ask("POST", "/api/wall", good(), { "x-real-ip": "203.0.113.9" })).code, 200);
  assert.strictEqual((await w.ask("POST", "/api/wall", good(), {}, 1e12 + 3600000)).code, 200);
  assert.ok(!JSON.stringify(w.db).includes("203.0.113"));
});

test("a store that doesn't answer gives a plain message, never a crash", async () => {
  const res = { setHeader() {}, end(b) { this.body = b; } };
  await wall({ method: "GET", url: "/api/wall", headers: {} }, res, { fetch: async () => { throw new Error("down"); } });
  assert.ok(res.statusCode === 503 && /try again/.test(res.body));
});

(async () => {
  let bad = 0;
  for (const [n, f] of tests) { try { await f(); console.log("ok   " + n); } catch (e) { bad++; console.log("FAIL " + n + "\n     " + (e.stack || e)); } }
  console.log(bad ? bad + " failed" : "all " + tests.length + " passed"); process.exitCode = bad ? 1 : 0;
})();

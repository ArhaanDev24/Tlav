// Checks the web chat's file handling in Node (CI runs: node tests/web_check.js).
const fs = require("fs"), path = require("path"), assert = require("assert");
const page = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "index.html"), "utf8");
const js = page.split("<script>")[1].split("</script>")[0];
new Function(js);                                                   // the whole script parses
const a = page.indexOf("  const MAX_FILE"), b = page.indexOf("  const withFiles");
const lib = new Function(page.slice(a, b) + "; return { squeeze, packFiles, tidy, chunksOf };")();

// a file of IDs and numbers takes ~2.5x more tokens than English: packed by its measured rate it fits
const ids = Array.from({ length: 3000 }, (_, i) => `Reg ${1e8 + i * 7919} roll K${1000 + i}A${i % 90} DOB 0${1 + i % 9}-0${1 + i % 9}-2004 CGPA ${(5 + (i % 50) / 10).toFixed(2)}`).join("\n");
const packed = lib.packFiles([{ name: "records.pdf", text: ids, cpt: 1.4 }], "highest CGPA", 3000).files[0].text;
assert(packed.length / 1.4 <= 3000 * 1.02, `a number-heavy file fits its token budget (${Math.round(packed.length / 1.4)} tokens)`);
const prose = Array.from({ length: 600 }, (_, i) => `Section ${i}. The committee reviewed routine matters about parking and catering.`).join("\n\n");
const english = lib.packFiles([{ name: "plan.pdf", text: prose, cpt: 4.2 }], "budget", 3000).files[0].text;
assert(english.length > packed.length * 1.5, "plain English keeps more characters for the same token budget");

// the LLIB app's page parses
new Function(fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "llib.html"), "utf8").split("<script>")[1].split("</script>")[0]);

// the Hands page parses, and asks nothing from elsewhere
const hands = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "hands.html"), "utf8");
new Function(hands.split("<script>")[1].split("</script>")[0]);
assert(!/(?:href|src)="https?:/.test(hands), "the Hands page loads nothing from the internet");

// the studio page (pictures, video, speech, music) parses
const studio = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "studio.html"), "utf8");
new Function(studio.split("<script>")[1].split("</script>")[0]);
// a recording with no sound in it isn't given to the speech model, which made up a word for it
const isSilent = new Function(studio.slice(studio.indexOf("function isSilent"), studio.indexOf("function wav16")) + "return isSilent;")();
assert(isSilent(new Float32Array(16000)) && isSilent([0.001, -0.0015]) && isSilent([]), "silence is known");
assert(!isSilent([0, 0, -0.01, 0]) && !isSilent([0.003]), "a quiet voice is still heard");
{
  // the picture page always has its way back to chat: the Models button is never left out
  const sm = studio.slice(studio.indexOf("// ---------- the model menu"), studio.indexOf("btn.addEventListener(\"click\", async () => {"));
  assert(!/\)\) return;/.test(sm) && !/if \(s\.key && !key\) return;/.test(sm), "no early return before the Models button shows");
  assert(/box\.hidden = false;/.test(sm) && sm.includes("tlav chat  to go back to the chat"), "it says how to get back when it can't switch");
  assert(studio.includes("Tlav's model menu isn't answering. ") && /why \|\| \(chats\.length/.test(studio), "a failed call isn't read as 'no chat model'");
}

// a long file with one fact buried in the middle: compressed, and the fact survives
let doc = "";
for (let i = 1; i <= 400; i++) {
  doc += `Section ${i}. The committee reviewed routine matters about parking and catering. Nothing unusual was decided.\n\n`;
  if (i === 237) doc += "Budget decision: the board approved a server budget of 18,400 euros for the Lisbon office.\n\n";
}
const r = lib.squeeze(doc, "How much was the server budget for Lisbon?", 3000);
assert(r.text.length <= 3100, "fits the room");
assert(r.text.includes("18,400"), "the passage that answers the question is kept");
assert(r.text.includes("[…]"), "left-out parts are marked");

// "summarise this": passages from the start, middle and end
const s = lib.squeeze(doc, "", 3000);
const secs = (s.text.match(/Section (\d+)\./g) || []).map((x) => +x.match(/\d+/)[0]);
assert(secs[0] === 1 && secs[secs.length - 1] > 380 && secs.some((n) => n > 150 && n < 250), "spread through the file");

// running headers, footers and page numbers are dropped from page-structured text
let pdf = "";
for (let p = 1; p <= 5; p++) pdf += `ACME Confidential\nReal content on page ${p}.\n${p} / 5\n\f`;
const t = lib.tidy(pdf);
assert(t.split("ACME Confidential").length === 2 && !/^\d \/ 5$/m.test(t) && t.includes("Real content on page 3."));   // a repeated heading: kept once
// a PDF table (one cell per line) repeats its column names on every page: kept once, and put in front of rows picked from far down
{ let doc = ""; for (let pg = 0; pg < 40; pg++) { doc += `Export batch ${pg}\nReg. No\nRoll\nCGPA\n`;
    for (let r = 0; r < 30; r++) doc += `${100000 + pg * 100 + r}\nK${pg}A${r}\n${pg === 33 && r === 7 ? "9.99" : "6." + (r % 9)}\n`; doc += "\f"; }
  const sq = lib.squeeze(doc, "Which student has a CGPA of 9.99?", 3000).text;
  assert(sq.includes("103307 | K33A7 | 9.99") && sq.includes("(columns: Reg. No | Roll | CGPA)"), sq.slice(0, 400)); }

// small files are left exactly as they are
const small = [{ name: "a.txt", text: "hello" }];
assert.strictEqual(lib.packFiles(small, "q", 4000).files[0].text, "hello");
console.log("web chat checks passed");

// real-world files: PDFs that open without a password (RC4 / AES) are read, Excel and web pages too
(async () => {
  const lib2 = new Function(page.slice(a, b) + "; return { readFile };")();
  const asFile = (name, bytes, type) => ({ name, size: bytes.length, type: type || "", arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length) });
  const dir = path.join(__dirname, "files");
  for (const name of ["rc4-40.pdf", "rc4-128.pdf", "aes-128.pdf", "aes-256.pdf"]) {
    const t = await lib2.readFile(asFile(name, fs.readFileSync(path.join(dir, name)), "application/pdf"));
    assert(t.includes("Registration number: 12215873") && t.includes("Document — Lovely"), name + " is read like an open PDF");
  }
  // a 15-page PDF from LibreOffice: stream lengths are references ("/Length 18 0 R"); every page is read
  const mp = await lib2.readFile(asFile("multipage.pdf", fs.readFileSync(path.join(dir, "multipage.pdf")), "application/pdf"));
  assert(mp.includes("Paragraph 149:") && mp.includes("The vault code is 7781-ZETA.") && mp.includes("café"), "every page of a long PDF is read");
  const ed = await lib2.readFile(asFile("edited.pdf", fs.readFileSync(path.join(dir, "edited.pdf")), "application/pdf"));
  assert(ed.includes("The new price is 250 euros") && !ed.includes("100"), "a PDF that was changed and saved again shows its new text");
  await assert.rejects(lib2.readFile(asFile("locked.pdf", fs.readFileSync(path.join(dir, "locked.pdf")), "application/pdf")), /password-protected/);
  const x = await lib2.readFile(asFile("sales.xlsx", fs.readFileSync(path.join(dir, "sales.xlsx"))));
  assert(x.includes("Sheet: Sales") && x.includes("South, 98, 143.5") && x.includes("Sheet: Notes"), "Excel sheets are read");
  const cs = await lib2.readFile(asFile("chartsheet.xlsx", fs.readFileSync(path.join(dir, "chartsheet.xlsx"))));
  assert.strictEqual(cs, "Sheet: R&D costs\n70\n\nSheet: Sales\n東京, 500", "each sheet has its own name, also beside a chart's sheet");
  const h = await lib2.readFile(asFile("page.html", Buffer.from("<html><script>var x=1</script><h1>Lemon cake</h1><p>Bake at <b>180 &deg;C</b>.</p></html>"), "text/html"));
  assert(h.includes("Lemon cake") && h.includes("Bake at 180 °C") && !h.includes("<") && !h.includes("var x"), "web pages are read as text");
  // Word: what tracked changes deleted, field codes and the second copy of text boxes aren't part of what the document says
  const tr = await lib2.readFile(asFile("tracked.docx", fs.readFileSync(path.join(dir, "tracked.docx"))));
  assert(tr.startsWith("Offer\nThe price is 250 euros.") && tr.split("Boxed note").length === 2, tr);
  // an old Windows text file with only a few accents in it keeps them; one broken character in UTF-8 changes nothing
  const old = await lib2.readFile(asFile("alt.txt", Buffer.concat([Buffer.from("A long English sentence with hardly any accents in it at all, except in the word caf"), Buffer.from([0xe9]), Buffer.from(", which has one.")])));
  assert(old.includes("café, which"), old);
  assert((await lib2.readFile(asFile("u.txt", Buffer.concat([Buffer.from("déjà vu "), Buffer.from([0xff])])))).startsWith("déjà vu "));
  // a web page with a broken character number (&#99999999;) is still read; the bad one shows as "\ufffd"
  const bad = await lib2.readFile(asFile("bad.html", Buffer.from("<p>Price &#99999999; is 5 &euro; &#xD800; &#x41;</p>"), "text/html"));
  assert(bad.includes("Price \ufffd is 5 €") && bad.includes("A"), "one bad character never makes a file unreadable");
  // the model's LaTeX is drawn as math (fractions, °, √); money stays text; HTML never runs
  const ms = page.indexOf("  const TEX_SYM"), me = page.indexOf("  const el = ");
  const maths = new Function("const esc = (t) => String(t).replace(/[&<>\"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;' })[c]);"
    + page.slice(ms, me) + "; return { md };")();
  const shown = maths.md(String.raw`The value of $\sin 30^\circ$ is $\frac{1}{2}$, $$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$$ costs $5 and $10 <img src=x>`);
  assert(shown.includes('<span class="frac"><span><span class="up">1</span></span><span><span class="up">2</span></span></span>') && shown.includes("°")
    && shown.includes('class="sqrt"') && shown.includes("$5 and $10") && !shown.includes("<img") && !/\\(sin|frac|circ)/.test(shown), shown);
  const boxed = maths.md(String.raw`\[ \boxed{391} \]`);
  assert(boxed.includes('<span class="boxed">') && boxed.includes("391") && !boxed.includes("boxed{"), boxed);
  console.log("real-world file checks passed");
})().catch((e) => { console.error(e); process.exit(1); });

// numbers and IDs count as words: a question about "9.99" finds the row with 9.99
{
  const lib3 = new Function(page.slice(a, b) + "; return { squeeze, terms };")();
  assert(lib3.terms("CGPA of 9.99 on 01-01-2003, ref TXN-001").join(" ") === "cgpa 9.99 01-01-2003 ref txn-001", "numbers and codes are terms");
  let rows = "";
  for (let i = 0; i < 4000; i++) rows += `Reg 1${String(10000000 + i * 7)} roll K${1000 + i}A${i % 90} CGPA ${(5 + (i % 48) / 10).toFixed(2)}\n${i % 30 === 29 ? "\n" : ""}`;
  rows += "\nReg 12299999 roll K7777A77 CGPA 9.99\n\n";
  for (let i = 0; i < 2000; i++) rows += `Reg 1${String(20000000 + i)} roll K${2000 + i}A10 CGPA 7.10\n${i % 30 === 29 ? "\n" : ""}`;
  assert(lib3.squeeze(rows, "Which student has a CGPA of 9.99?", 6000).text.includes("12299999"), "the 9.99 row is kept");
}

// History on the Create pages: kept in IndexedDB, saved by every tool, reopened from the panel
for (const want of ['id="histBtn"', '"tlav-studio"', "function renderHist", "function openEntry"])
  if (!studio.includes(want)) throw new Error("studio.html history: missing " + want);
if ((studio.match(/\bremember\(/g) || []).length < 6) throw new Error("studio.html: every tool should remember() what it made");
console.log("studio history ok");

// Answers: ```fenced``` code becomes a box with its language, Copy and Save, coloured, and still escaped
{
  const escSrc = page.match(/  const esc = \(t\) => [^\n]+/)[0];
  const m0 = page.indexOf("  // ---------- math."), m1 = page.indexOf("  const el = (tag");
  const R = new Function(escSrc + "\n" + page.slice(m0, m1) + "; return { md, fences, hl };")();
  const out = R.md("Try this:\n\n```python\ndef f(x):\n    return \"<b>\" + x  # say hi\n```\n\nDone.");
  assert(out.includes('<div class="code" data-lang="python">') && out.includes('<span class="lang">python</span>'), "a code box with its language");
  assert(out.includes('data-act="copy"') && out.includes('data-act="save"'), "Copy and Save");
  assert(out.includes('<span class="k">def</span>') && out.includes('<span class="c"># say hi</span>'), "keywords and comments coloured");
  assert(out.includes("&lt;b&gt;") && !/<b>"/.test(out), "code is escaped, never HTML");
  assert(!R.md("```js\n</div><script>alert(1)</script>").includes("<script>"), "no way to inject a script");
  assert(R.md("Here:\n```js\nlet a = 1;").includes('class="code open"'), "a fence still being written shows as a box");
  assert(!R.md("price $5 and `x` here").includes("code open"), "no box without a fence");
  const f = R.fences("a\n~~~\nx $y$ **z**\n~~~\nb");
  assert(f.codes.length === 1 && f.codes[0].code === "x $y$ **z**" && !f.codes[0].open, "~~~ fences, math and bold left alone inside code");
  assert(!R.md("```\n$x^2$\n```").includes('class="math'), "no math drawn inside code");
}

// Edit and Retry: other answers are kept as versions, and the one shown is what the model reads next
{
  const v0 = page.indexOf("  // ---------- answer versions"), v1 = page.indexOf("  // ---------- end of pure helpers");
  const V = new Function(page.slice(v0, v1) + "; return { showVersion, withVersion, askedAgain };")();
  // a question asked again is read by the model again: after a reload, and when it stood under a summary that is gone now
  { const q = { role: "user", unanswered: true, compacted: true }, ms = [{ role: "user", compacted: true }, q];
    V.askedAgain(ms, q); assert(ms.every((m) => !m.compacted && !m.unanswered));
    const early = { role: "user", compacted: true }, sum = { role: "summary", compacted: true }, again = { role: "user", compacted: true };
    V.askedAgain([early, sum, again], again); assert(early.compacted && !sum.compacted && !again.compacted); }
  { const i = studio.indexOf("  const fmtTime = "), f = new Function(studio.slice(i, studio.indexOf("\n", i)) + "\n; return fmtTime;")();
    assert.deepStrictEqual([f(119.7), f(59.4), f(600)], ["2:00", "0:59", "10:00"]); }
  const first = { role: "assistant", content: "one", stats: "s1" };
  const second = V.withVersion(first, "two", "s2");
  assert(second.content === "two" && second.versions.length === 2 && second.vi === 1, "a retry adds a version and shows it");
  const third = V.withVersion(V.showVersion(second, 0), "three", "s3");
  assert(third.versions.map((x) => x.content).join() === "one,two,three" && third.content === "three", "versions pile up in order");
  V.showVersion(third, 0);
  assert(third.content === "one" && third.stats === "s1" && third.vi === 0, "flipping changes what is shown and sent");
  V.showVersion(third, 9);
  assert(third.content === "one", "an unknown version changes nothing");
}
for (const want of ['id="pet"', 'id="petToggle"', "const startEdit", "const retry ="])
  if (!page.includes(want)) throw new Error("index.html: missing " + want);
console.log("code blocks, edit and retry ok");

// Code boxes: icon buttons, a badge in the language's colours, Save names the file it makes
{
  const escSrc = page.match(/  const esc = \(t\) => [^\n]+/)[0];
  const R = new Function(escSrc + "\n" + page.slice(page.indexOf("  // ---------- math."), page.indexOf("  const el = (tag")) + "; return { md };")();
  const box = R.md("```python\nprint(1)\n```");
  assert(box.includes('class="badge"') && box.includes("#3572A5"), "python badge in python's colours");
  assert(box.includes('title="Save as code.py"') && box.includes('title="Copy code"'), "icon buttons say what they do");
  assert(!/>Copy<|>Save</.test(box), "no words on the buttons, only icons");
  assert(R.md("```\nx\n```").includes("var(--muted)"), "an unnamed language gets a plain badge");
  assert(R.md("```js\nx\n```").includes('title="Save as code.js"'));
}

// Create pages: % done and time left from the pace of the steps
{
  const p0 = studio.indexOf("  // ---------- progress:"), p1 = studio.indexOf("  // ---------- end of progress");
  const P = new Function(studio.slice(p0, p1) + "; return { progressNote, fmtLeft, sdError, smallerSize, memoryFail };")();
  // the engine's "line 59, column 14: diffusion compute failed" becomes plain words with what to try
  const e1 = P.sdError("line 59, column 14: diffusion compute failed", 1024, 1024, 1, "picture");
  if (/line \d|column/.test(e1) || !e1.includes("1024×1024") || !e1.includes("Square 768") || !e1.includes("memory"))
    throw new Error("sdError: " + e1);
  const e2 = P.sdError("out of memory", 512, 512, 3, "picture");
  if (!e2.includes("3 at once") || !e2.includes("one at a time") || e2.includes("Square 768")) throw new Error("sdError: " + e2);
  const e3 = P.sdError("line 3, column 1: the prompt is empty", 512, 512, 1);
  if (e3 !== "It didn't work: the prompt is empty.") throw new Error("sdError: " + e3);
  if (P.sdError("", 0, 0, 1) !== "It didn't work: the engine stopped.") throw new Error("sdError empty");
  // when memory runs short it goes smaller by itself: about half the pixels, same shape, never under 256
  const sz = (w, h, st) => JSON.stringify(P.smallerSize(w, h, st));
  if (sz(1024, 1024) !== "[704,704]" || sz(704, 704) !== "[448,448]" || sz(448, 448) !== "[256,256]" || sz(256, 256) !== "null")
    throw new Error("smallerSize squares");
  if (sz(1024, 576) !== "[704,384]" || sz(832, 480, 32) !== "[576,320]") throw new Error("smallerSize shapes " + sz(1024, 576) + sz(832, 480, 32));
  if (!P.memoryFail("line 59, column 14: diffusion compute failed") || P.memoryFail("the prompt is empty")) throw new Error("memoryFail");
  const e4 = P.sdError("diffusion compute failed", 448, 448, 1, "picture", true);
  if (!e4.includes("down to 448×448") || e4.includes("Square 768")) throw new Error("sdError tried: " + e4);
  console.log("studio errors ok");
  // a picture to change only for models that can: Z-Image's engine stops on one (z_image.hpp:867)
  assert(/pictures: INFO\.can_edit \? "image\/\*" : ""/.test(studio), "attach offered only to models that can change a picture");
  assert(/const g = INFO\.can_edit \? given : null/.test(studio), "a picture is never sent to a model that can't use it");
  // after a crash the page reads why (the keeper writes it): only memory makes it go smaller
  assert(/<script id="crash" type="application\/json">null<\/script>/.test(studio), "a place for the crash note");
  assert(/if \(note && !note\.memory\) throw new Error\(notMemory\(note\)\)/.test(studio), "a crash that isn't memory isn't retried smaller");
  // the next prompt is always taken: one sent while busy waits its turn, Stop always frees the page
  assert(/if \(!busy && !running\) return start\(null\);\s*\n.*\n.*\n\s*queue\.push\(snapshot\(\)\)/.test(studio), "a prompt sent while busy is queued");
  assert(/call\(`\/sdcpp\/v1\/jobs\/\$\{job\.id\}`, \{\}, 20000\)/.test(studio), "polls have a time limit (a stuck engine can't hold the page)");
  assert(/ac\.abort\(\); setTimeout\(\(\) => \{ if \(!done\) T\.stopped\(\); \}/.test(studio), "Stop frees the page even when the engine doesn't answer");
  assert(/if \(g && given === g\) dropGiven\(\)/.test(studio), "a picture given to change is used once");
  assert(/made\.length === 1 && !given/.test(studio) && /auto: true, label: "Changing the last picture"/.test(studio),
    "a follow-up changes the one picture just made, shown on a chip that can be removed");
  assert(/const KEEP = 12;/.test(studio) && /tidyFeed\(\);/.test(studio), "a long session keeps the latest results on the page");
  const sm = [];
  let r = P.progressNote(sm, 0, 0, 20); assert(r.pct === 0 && r.left == null, "no guess before it starts");
  r = P.progressNote(sm, 30, 1, 20); assert(r.pct === 5 && r.left == null, "the first step (with warm-up) isn't used for the pace");
  P.progressNote(sm, 32, 2, 20); r = P.progressNote(sm, 34, 3, 20);
  assert(r.pct === 15 && Math.abs(r.left - 34) < 0.01, "2 s a step, 17 steps left: 34 s (" + r.left + ")");
  r = P.progressNote(sm, 35, 3, 20); assert(Math.abs(r.left - 34) < 0.01, "a poll without a new step doesn't change the pace");
  r = P.progressNote(sm, 40, 1, 8); assert(r.pct === 12 && r.left == null, "a new stage starts over");
  assert(P.progressNote(sm, 50, 8, 8).left === 0 && P.progressNote([], 0, 0, 0).pct == null);
  assert(P.fmtLeft(34) === "about 35s left" && P.fmtLeft(200) === "about 3 min left" && P.fmtLeft(2) === "almost done");
}
console.log("code icons and progress ok");

// Model menu and voice typing
{
  const a0 = page.indexOf("  // ---------- model menu (pure"), a1 = page.indexOf("  // ---------- end of model menu");
  const M = new Function(page.slice(a0, a1) + "; return { modelRows, switchNote, menuGroups };")();
  const rows = M.modelRows([{ path: "/m/a.gguf", name: "A", size: "1.2 GB", active: true, sees: true },
    { path: "/m/b.gguf", name: "B", size: "9 GB", slow: true }, { name: "no path" }, null]);
  assert(rows.length === 2, "only real models are listed");
  assert(rows[0].note === "1.2 GB · in use · sees pictures" && rows[0].active, rows[0].note);
  assert(rows[1].note === "9 GB" && rows[1].slow && !rows[1].active);
  assert(M.modelRows(undefined).length === 0, "no list: no rows");
  const all = M.modelRows([{ kind: "chat", path: "/m/a.gguf", name: "A", size: "1 GB", active: true },
    { kind: "pictures", id: "sd-turbo", name: "SD-Turbo", size: "2 GB" }, { kind: "music", id: "ace", name: "ACE" },
    { kind: "pictures", id: "flux", name: "FLUX" }, { kind: "pictures", name: "no id" }]);
  assert(all.length === 4 && all[1].kind === "pictures" && all[1].id === "sd-turbo", "picture models are listed by id");
  assert(all[1].note === "2 GB · opens its own page", all[1].note);
  const far = M.modelRows([{ kind: "pictures", id: "sd-turbo", name: "SD-Turbo", size: "2 GB", here_only: true }]);
  assert(far[0].hereOnly && far[0].note === "2 GB · opens on the computer running Tlav", far[0].note);
  const groups = M.menuGroups(all);
  assert(groups.map((g) => g.head).join() === "Chat,Pictures,Music", groups.map((g) => g.head).join());
  assert(groups[1].rows.length === 2, "both picture models in one group");
  assert(page.includes("{ media: m.id }"), "picking a picture model asks the helper for it by id");
  assert(page.includes("location.href = st.url"), "and the page moves to the picture page");
  assert(/Authorization: "Bearer " \+ CHAT_KEY/.test(page), "from another device the menu sends the chat's key");
  assert(M.switchNote(null) === "" && M.switchNote({ state: "idle" }) === "");
  assert(M.switchNote({ state: "loading", message: "Loading B…" }) === "Loading B…");
  assert(M.switchNote({ state: "ready", message: "Now chatting with B." }) === "Now chatting with B.");
  assert(M.switchNote({ state: "failed" }) === "That model didn't start.");
  assert(/id="mic"[^>]*aria-label="Voice typing"/.test(page), "the mic button is there");
  assert(/id="model"[^>]*aria-haspopup="listbox"/.test(page), "the model name opens the menu");
  const div = page.slice(page.indexOf("  const divider = "), page.indexOf("  const switchTo = "));
  assert(!/messages\.push/.test(div), "the 'Now chatting with' line is never sent to the model");
  assert(page.includes("send your voice to Google or Microsoft"), "voice typing says plainly where the voice goes");
}
console.log("model menu and voice typing ok");

// Graphs: a ```plot block is drawn by Tlav's own formula reader (never run as code)
{
  const g0 = page.indexOf("  // ---------- graphs (pure"), g1 = page.indexOf("  // ---------- end of graphs");
  assert(g0 > 0 && g1 > g0, "the graph section is marked");
  const G = new Function(page.slice(g0, g1) + "; return { plotExpr, parsePlot, plotFromText, plotAsked, plotRoots, plotView, plotPath, PLOT_HINT };")();
  const near = (a, b) => Math.abs(a - b) < 1e-6;
  const q = G.plotExpr("x^2 - 3x + 2");
  const r = G.plotRoots(q, -10, 10);
  assert(r.length === 2 && near(r[0], 1) && near(r[1], 2), "x^2-3x+2 crosses at 1 and 2: " + r);
  assert(near(G.plotExpr("2x")(3), 6) && near(G.plotExpr("3sin x")(Math.PI / 2), 3) && near(G.plotExpr("(x+1)(x-1)")(3), 8), "implicit multiplication");
  assert(near(G.plotExpr("\\frac{1}{x}")(4), 0.25) && near(G.plotExpr("x²")(3), 9) && near(G.plotExpr("|x|")(-2), 2), "LaTeX and typed symbols");
  assert(near(G.plotExpr("-x^2")(3), -9) && near(G.plotExpr("sin 2x")(Math.PI / 4), 1), "minus and function arguments");
  for (const bad of ["alert(1)", "constructor", "x=2", "this", "", "fetch(x)"]) assert(G.plotExpr(bad) === null, "refused: " + bad);
  const t = G.plotRoots(G.plotExpr("tan x"), 0, 3);
  assert(t.length === 1 && near(t[0], 0), "tan's jump at pi/2 is not a root: " + t);
  const tp = G.plotPath(G.plotExpr("tan x"), { x0: -3, x1: 3, y0: -5, y1: 5 }, 600, 360);
  assert((tp.match(/M/g) || []).length >= 3, "the tan curve breaks at its jumps");
  const p = G.parsePlot("y = x^2 - 3x + 2\nf(x) = 2x - 1\nx: -2..5");
  assert(p.curves.length === 2 && p.range[0] === -2 && p.range[1] === 5 && p.curves[1].label === "f(x) = 2x - 1", JSON.stringify(p.range));
  assert(G.parsePlot("print('hi')") === null, "a block with no formula stays a code box");
  const v = G.plotView(G.parsePlot("y = x^2 - 3x + 2").curves, null);
  assert(v.x0 < 1 && v.x1 > 2 && v.y0 < 0 && v.y1 > 2, "the first view shows the roots: " + JSON.stringify(v));
  assert(G.plotFromText("So $f(x) = x^2 - 4$ and y = 2x + 1.") === "f(x) = x^2 - 4\ny = 2x + 1", G.plotFromText("So $f(x) = x^2 - 4$ and y = 2x + 1."));
  const worked = "To plot y = x^2 - 3x + 2: at x = 0, y = (0)^2 - 3(0) + 2 = 2, so y = 2. Factored: y = (x-1)(x-2). The axis is y = 0.";
  assert(G.plotFromText(worked) === "y = x^2 - 3x + 2", "worked steps and the same function again are left out: " + G.plotFromText(worked));
  assert(G.plotRoots(G.plotExpr("0x"), -5, 5).length === 0, "a flat zero line has no roots");
  assert(G.plotRoots(G.plotExpr("x"), -5, 5).length === 1, "y = x has one root");
  assert(G.plotAsked("Plot y = x^2 - 3x + 2") && G.plotAsked("graph sin x and cos x") && !G.plotAsked("Draw me a cat") && !G.plotAsked("What is 2+2?"), "graph questions");
  assert(/```plot/.test(G.PLOT_HINT), "the hint asks for a plot block");
  // in the answer: a closed block becomes a graph, one still being written says so, others stay code
  const ms = page.indexOf("  const TEX_SYM"), me = page.indexOf("  const el = ");
  const R = new Function("const esc = (t) => String(t).replace(/[&<>\"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;' })[c]);"
    + page.slice(ms, me) + "; return { md };")();
  assert(/<figure class="plot" data-src="y = x\^2"><\/figure>/.test(R.md("Here:\n```plot\ny = x^2\n```")), R.md("Here:\n```plot\ny = x^2\n```"));
  assert(R.md("```plot\ny = x^2").includes("Drawing the graph"), "a block still being written");
  assert(R.md("```plot\nnot a formula\n```").includes('class="code'), "unreadable: shown as code");
  assert(page.includes("hinted(prompt)") && page.includes("plotFromText(answer)") && page.includes("m.graph"), "asked graphs get the hint, the fallback and are kept");
  assert(/max_tokens: room/.test(page) && /cfg\.ctx - tokens\(hinted\(prompt\)\)/.test(page), "the answer may use all the memory left");
}
{
  const c0 = page.indexOf("  // ---------- charts (pure"), c1 = page.indexOf("  // ---------- end of charts");
  assert(c0 > 0 && c1 > c0, "the chart section is marked");
  const C = new Function(page.slice(c0, c1) + "; return { parseChart, chartFromText, chartAsked, chartNum, CHART_HINT, chartTypeFor, typedChart };")();
  // as the models really wrote them: units in words, "Chart type:", a bold type line, no type at all
  const fruit = C.parseChart("Title: Calories in Fruits\nSeries:\n  Apple (Medium): 95 calories\n  Banana (Medium): 105 calories\n  Orange (Medium): 62 calories");
  assert(fruit && fruit.unit === "calories" && fruit.series[0].values.join() === "95,105,62", JSON.stringify(fruit));
  assert(C.parseChart("Chart type: Pie\nA: 50%\nB: 25%").type === "pie" && C.parseChart("**Pie chart**\nA: 1\nB: 2").type === "pie", "type spellings");
  assert(C.chartNum("1.2 million") === 1200000 && C.chartNum("x=3") === null, "scale words");
  assert(C.chartTypeFor("Make a pie chart of my plate") === "pie" && C.chartTypeFor("a line chart of my weight") === "line" && C.chartTypeFor("chart these") === "", "the type asked for");
  assert(C.parseChart(C.typedChart("A: 1\nB: 2", "pie")).type === "pie" && C.typedChart("type: bar\nA: 1", "pie").startsWith("type: bar"), "the asked type fills in only a missing one");
  const pie = C.parseChart("type: pie\ntitle: A balanced plate\nVegetables: 50%\nProtein: 25%\nGrains: 25%");
  assert(pie.type === "pie" && pie.title === "A balanced plate" && pie.labels.join() === "Vegetables,Protein,Grains" && pie.series[0].values.join() === "50,25,25", JSON.stringify(pie));
  const line = C.parseChart("type: line\nmonth, 2024, 2025\nJan, 10, 12\nFeb, 14, 1,200\nMar, 9, 15");
  assert(line.type === "line" && line.labels.join() === "Jan,Feb,Mar" && line.series.map((x) => x.name).join() === "2024,2025" && line.series[1].values[1] === 1200, JSON.stringify(line));
  const tbl = C.parseChart("| Fruit | Calories |\n|---|---|\n| Apple | 95 |\n| Banana | 105 |\n| Orange | 62 |");
  assert(tbl.type === "bar" && tbl.series[0].name === "Calories" && tbl.series[0].values.join() === "95,105,62", JSON.stringify(tbl));
  assert(C.parseChart("hello\nworld") === null && C.parseChart("Only: 1") === null, "too little to chart");
  assert(C.parseChart("type: pie\nA: 5\nB: -3").type === "bar", "negative numbers can't be a pie");
  assert([C.chartNum("12%"), C.chartNum("$1,200"), C.chartNum("3.5 kg"), C.chartNum("abc")].join() === "12,1200,3.5,", "numbers with units and money");
  assert(/type: line/.test(C.chartFromText("Numbers:\n\n| Year | Cases |\n|---|---|\n| 2020 | 1,200 |\n| 2021 | 1,450 |\n| 2022 | 1,610 |", "a line chart of cases")), "a table in the answer, for a chart that was asked for");
  assert(/type: pie/.test(C.chartFromText("- **Rent**: $1,200\n- **Food**: $450\n- **Travel**: $150\n", "pie chart of my budget")), "a list of numbers");
  assert(C.chartAsked("Make a bar chart of these sales") && C.chartAsked("plot the survey results") && !C.chartAsked("plot y = x^2") && !C.chartAsked("what is a pie made of") && !C.chartAsked("Hello"), "chart questions");
  const ms = page.indexOf("  const TEX_SYM"), me = page.indexOf("  const el = ");
  const R = new Function("const esc = (t) => String(t).replace(/[&<>\"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;' })[c]);"
    + page.slice(ms, me) + "; return { md };")();
  assert(R.md("```chart\ntype: bar\nA: 1\nB: 2\n```").includes('<figure class="chart"'), "a chart block becomes a chart");
  const CS = new Function(page.slice(page.indexOf("  const plotNum = "), page.indexOf("  // the curve as SVG path pieces")) + page.slice(page.indexOf("  // a short form for the number on a bar"), page.indexOf("  const chartFmt = ")) + "; return chartShort;")();
  assert([CS(12100, true), CS(1520, true), CS(950, true), CS(1520, false), CS(3400000, false), CS(-8200, true)].join() === "12.1k,1.52k,950,1520,3.4M,−8.2k", "bar numbers: short, one style per chart");
  assert(/upright/.test(page) && /tagSize/.test(page), "numbers on thin bars stand upright instead of overlapping");
  assert(/\.ai\.wide \{ justify-self: stretch; \}/.test(page) && (page.match(/box\.classList\.add\("wide"\)/g) || []).length === 2, "a short answer with a graph or chart takes the full width");
  assert(R.md("```chart\ntype: bar\nA: 1").includes("Drawing the chart"), "a chart block still being written");
  // only when asked: the hint goes with graph and chart questions, nothing is added to others
  assert(/const hint = \(plotAsked\(text\) \? PLOT_HINT : ""\) \+ \(chartAsked\(text\) \? CHART_HINT : ""\)/.test(page) && /!hint \? ms/.test(page), "the hint only when asked");
}
{
  // sixth bug hunt: what the reviewers found in the graphs and charts
  const G = new Function(page.slice(page.indexOf("  // ---------- graphs (pure"), page.indexOf("  // ---------- end of charts"))
    + "; return { parseChart, parsePlot, chartNum, chartShort, plotNum };")();
  assert(G.chartNum("8,849 m") === 8849 && G.chartNum("1.2M") === 1200000 && G.chartNum("3k") === 3000 && G.chartNum("4 million") === 4000000, "metres stay metres; 1.2M is a million");
  const peaks = G.parseChart("Everest: 8,849 m\nK2: 8,611 m");
  assert(peaks.unit === "m" && peaks.series[0].values.join() === "8849,8611", JSON.stringify(peaks));
  assert(G.chartShort(999999, true) === "1M" && G.chartShort(999999999, false) === "1B" && G.chartShort(1234, true) === "1.23k", "no 1000k");
  assert(G.plotNum(0.0002) === "0.0002" && G.plotNum(12.3456) === "12.346" && G.plotNum(0) === "0", "small numbers keep their digits");
  for (const [r, lo, hi] of [["x: -pi..pi", -Math.PI, Math.PI], ["x: 0..2π", 0, 2 * Math.PI], ["x: -π..π", -Math.PI, Math.PI]]) {
    const v = G.parsePlot("y = sin x\n" + r).range;
    assert(v && Math.abs(v[0] - lo) < 1e-9 && Math.abs(v[1] - hi) < 1e-9, r);
  }
  assert(G.parseChart("type: line\n9:00: 12\n10:00: 15\n11:00: 9").labels.join() === "9:00,10:00,11:00", "times as labels");
  assert(G.parseChart("chart\npie\nVegetables\n50%\nProtein\n25%\nGrains\n25%").series[0].values.join() === "50,25,25", "a name and its number on two lines (small models)");
  // the unit and labels never become markup in the drawing; esc covers ' too
  assert(/const fh = \(v\) => esc\(f\(v\)\)/.test(page) && !/<title>[^`]*\$\{f\(v\)\}/.test(page), "chart titles escape the model's unit");
  assert(/"'": "&#39;"/.test(page), "esc escapes single quotes");
  assert(/k < 60/.test(page) && /span < 1e-6/.test(page), "deep zoom can't freeze the page");
  assert(/m\.graph = v\.graph/.test(page), "each answer version keeps its own figure");
  const C2 = new Function(page.slice(page.indexOf("  // ---------- graphs (pure"), page.indexOf("  // ---------- end of charts")) + "; return { chartFromText };")();
  const code = "```python\nimport matplotlib.pyplot as plt\n```";
  assert(C2.chartFromText(code, "Make a pie chart of a healthy plate: vegetables 50%, protein 25%, grains 25%.") === "type: pie\nVegetables: 50%\nProtein: 25%\nGrains: 25%", "no numbers in the answer: the question's own");
  assert(/Rent: \$1,200/.test(C2.chartFromText(code, "bar chart of my spending: rent $1,200, food $450 and travel $150")), "a thousands comma isn't a list comma");
  assert(C2.chartFromText(code, "a bar chart of the calories in an apple, a banana and an orange") === "", "no numbers anywhere: no chart");
}
{
  // a helper that doesn't answer: a plain message and what to do, never the browser's "NetworkError"
  assert(page.includes("Tlav's model menu isn't answering") && /e instanceof TypeError/.test(page), "the menu says plainly when its helper is gone");
  assert(/const openMenu = async \(\) => \{\n\s*await menuLoad\(\);/.test(page), "opening the menu asks the helper again");
}
{
  // a slow computer: no decorative motion (the browser took the processor the model needed: 0.9 -> 0.2 tokens/s)
  assert(/\(navigator\.hardwareConcurrency \|\| 8\) <= 2/.test(page) && /setCalm\(true\)/.test(page) && /\.calm \.pet \*/.test(page), "the web chat turns calm on slow computers");
  assert(/if \(calm\(\)\) \{ draw\(4000\); return; \}/.test(page), "the background stops once calm");
  assert(/\(navigator\.hardwareConcurrency \|\| 8\) <= 2/.test(studio) && /\.calm \*/.test(studio), "the picture page too");
  // Esc stops an answer (Ctrl+C copies in a browser); the hint says so while it writes
  assert(/e\.key !== "Escape" \|\| !busy/.test(page) && page.includes("<kbd>Esc</kbd> or <b>Stop</b> stops the answer"), "Esc stops the answer");
}
console.log("graphs ok");

// Export: carry a chat to another model, shortened to fit; Markdown for any AI
{
  const a = page.indexOf("  const MAX_FILE"), b = page.indexOf("  const withFiles");
  const C = new Function(page.slice(a, b) + "; return { carryText, turnsOf, chatMarkdown, CARRY_HEAD };")();
  const long = (k) => Array.from({ length: 40 }, (_, i) => `Sentence ${i} about topic ${k} with the number ${1000 + i}.`).join(" ");
  const turns = [];
  for (let k = 0; k < 30; k++) turns.push({ role: k % 2 ? "assistant" : "user", text: k === 29 ? "The final answer is 42." : long(k) });
  const r = C.carryText(turns, 6000);
  assert(r.text.length <= 6000, "fits the room: " + r.text.length);
  assert(r.text.startsWith(C.CARRY_HEAD) && r.text.includes("Continue from here"));
  assert(r.text.includes("Assistant: The final answer is 42."), "the newest message is kept word for word");
  assert(r.gone > 0 && r.text.includes(`[${r.gone} earlier messages left out]`), "says how many were left out");
  assert(r.kept + r.gone === 30);
  const huge = C.carryText([{ role: "user", text: long(1).repeat(30) }], 3000);
  assert(huge.text.length <= 3000 && huge.kept === 1, "one huge message is shortened, not dropped");
  const small = C.carryText([{ role: "user", text: "Hi" }, { role: "assistant", text: "Hello!" }], 6000);
  assert(small.gone === 0 && !small.cut && small.text.includes("User: Hi\n\nAssistant: Hello!"), "a short chat goes over whole");
  assert(r.cut && huge.cut, "a long chat says it was shortened");

  const ms = [{ role: "system", content: C.CARRY_HEAD + "User: old" + "\n\n(End of the earlier conversation. Continue from here.)", carried: { title: "t" } },
    { role: "user", content: "<<<file>>> q", text: "What is in it?", files: [{ name: "a.pdf" }] },
    { role: "assistant", content: "A report." }, { role: "user", content: "lost", unanswered: true }];
  const t = C.turnsOf(ms);
  assert(t.length === 3 && t[0].role === "earlier" && t[0].text === "User: old", JSON.stringify(t[0]));
  assert(t[1].text === "What is in it? [attached: a.pdf]", "files are named, not pasted in");
  const mdx = C.chatMarkdown(ms, "My chat", "Qwen", "today");
  assert(mdx.startsWith("# My chat") && mdx.includes("**You:**") && mdx.includes("**Tlav:**") && !mdx.includes("lost"));
  assert(/id="exportBtn"/.test(page), "the export button is there");
  assert(page.includes('ms[0].role === "system" ? [{ role: "system", content: ms[0].content + (sum ?'), "only role and text go to the model");
}
console.log("export ok");

// The whole page script compiles (a name declared twice stops the page from running at all)
{
  new Function(js);
  console.log("page script compiles");
}

// The chat's key: taken from the link once, kept, removed from the address bar, sent only to the engine
{
  const k0 = page.indexOf("  // ---------- the chat's key"), k1 = page.indexOf("  // ---------- math.");
  const run = (hash, stored) => {
    const store = { "tlav.key": stored }, sent = [], replaced = [], shown = [];
    const window = { fetch: async (url, opts) => { sent.push({ url, auth: ((opts || {}).headers || {}).Authorization }); return { status: url === "props" && !stored && !hash ? 401 : 200 }; } };
    const env = { location: { hash, pathname: "/", search: "" }, localStorage: { getItem: (k) => store[k] || null, setItem: (k, v) => { store[k] = v; } },
      history: { replaceState: (a, b, u) => replaced.push(u) },
      document: { getElementById: () => null, createElement: () => ({ style: {}, setAttribute() {} }), body: { appendChild: (d) => shown.push(d.textContent) } } };
    new Function("window", "location", "localStorage", "history", "document", page.slice(k0, k1))(window, env.location, env.localStorage, env.history, env.document);
    return { window, store, sent, replaced, shown };
  };
  (async () => {
    const a = run("#key=abc%2D1", "");
    await a.window.fetch("v1/chat/completions", { method: "POST", headers: { "Content-Type": "application/json" } });
    await a.window.fetch("http://127.0.0.1:8090/models", {});
    assert(a.store["tlav.key"] === "abc-1" && a.replaced[0] === "/", "the key is kept and leaves the address bar");
    assert(a.sent[0].auth === "Bearer abc-1", "the engine gets the key");
    assert(a.sent[1].auth === undefined, "other addresses (the model menu's helper) never get it");
    const b = run("", "kept");
    await b.window.fetch("props");
    assert(b.sent[0].auth === "Bearer kept", "a reload uses the kept key");
    const c = run("", "");
    await c.window.fetch("props");
    assert(c.shown.length === 1 && /tlav remote-key/.test(c.shown[0]), "no key: a plain message says what to do");
    console.log("chat key ok");
  })().catch((e) => { console.error(e); process.exit(1); });
}

{
  // a first passage longer than the whole budget must not overfill the model
  const lib4 = lib;
  const doc4 = "Intro sentence about things and stuff without a full stop ".repeat(25) + "\n\n"
    + Array.from({ length: 200 }, (_, i) => `Paragraph ${i} about budget numbers and revenue ${i * 7}. `.repeat(8)).join("\n\n");
  for (const q of ["revenue 700", ""]) {
    const r = lib4.squeeze(doc4, q, 400);
    assert(r.text.length <= 400, `squeeze kept ${r.text.length} chars for a 400 budget`);
  }
  console.log("squeeze budget ok");
}

{
  // the answer renderer uses \u0000 and \u0001 as markers: the same characters in an answer broke it
  const p5 = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "index.html"), "utf8");
  const escDef = p5.match(/  const esc = \(t\) => [^\n]*/)[0];
  const mdLib = new Function(escDef + "\n" + p5.slice(p5.indexOf("  // ---------- math."), p5.indexOf("  const el = (tag")) + "; return { md };")();
  for (const s of ["\u00010\u0001", "a \u00001\u0000 b", "<img src=x onerror=alert(1)>"]) {
    const out = mdLib.md(s);
    assert(!/undefined|<img/.test(out), `md(${JSON.stringify(s)}) gave ${out}`);
  }
  console.log("answer renderer ok");
}

// The model's memory meter: what fills it adds up, the pet's levels come once each, Compact is wired
{
  const c0 = page.indexOf("  // what fills the model's memory, in tokens (pure"), c1 = page.indexOf("  const ctxParts = () => {");
  const C = new Function(page.slice(c0, c1) + "; return { ctxSplit, ctxLevel };")();
  const s = C.ctxSplit({ sys: 300, files: 1000, conv: 700 }, 8192, 2048, 0);
  if (s.used !== 2000 || s.room !== 6144 || s.pct !== 33) throw new Error("ctxSplit estimate " + JSON.stringify(s));
  const m = C.ctxSplit({ sys: 300, files: 1000, conv: 700 }, 8192, 2048, 3000);   // the engine measured 3,000
  if (m.used !== 3000 || m.sys + m.files + m.conv !== 3000 || m.pct !== 49) throw new Error("ctxSplit measured " + JSON.stringify(m));
  if (C.ctxLevel(40, []) !== 0 || C.ctxLevel(55, []) !== 50 || C.ctxLevel(80, [50]) !== 75 || C.ctxLevel(93, [50, 75]) !== 90 || C.ctxLevel(93, [50, 75, 90]) !== 0)
    throw new Error("ctxLevel");
  if (C.ctxLevel(93, []) !== 90) throw new Error("ctxLevel jumps to the highest level reached");
  for (const needle of ['id="ctxBtn"', 'id="ctxPop"', 'data-act="compact"', "const compact = async", "/^\\/compact\\s*$/i", "m.compacted", 'role: "summary"', "ctxCheck(dropped)"])
    if (!page.includes(needle)) throw new Error("context meter piece missing: " + needle);
  // the model never reads a compacted message: fit() leaves them out and adds the summary to the instructions
  if (!/filter\(\(m\) => !m\.unanswered && !m\.compacted/.test(page) || !/SUM_HEAD \+ sum\.content/.test(page)) throw new Error("fit ignores compaction");
}
console.log("context meter ok");

// MiniMax Music 3: its words go in the shape it learned from, and the picture and music pages have a memory ring
{
  const a0 = studio.indexOf("  function mmCaption("), a1 = studio.indexOf("  function FILE_SETTINGS()");
  const M = new Function(studio.slice(a0, a1) + "; return { mmCaption, MM_NO_WORDS, tokGuess };")();
  const c = M.mmCaption("dreamy synthwave, analog pads", { bpm: "84", key: "Eb major", voice: "female" });
  assert(c.startsWith("Global Metadata\nBasic Attributes: bpm is 84. key is Eb, and scale is major. dreamy synthwave, analog pads."), c);
  assert(/\nVocal Details\nVocal Gender & Timbre: A female lead vocalist/.test(c) && /\nArrangement\n/.test(c), "the structured caption's sections");
  assert(/Basic Attributes: Pop\./.test(M.mmCaption("", {})), "an empty style still gives the model a caption");
  assert(/instrumental track with no vocals/.test(M.mmCaption("lofi", { instrumental: true })), "no lyrics: the caption says instrumental");
  const own = "Global Metadata\nBasic Attributes: bpm is 74.";
  assert.strictEqual(M.mmCaption(own, { bpm: "120" }), own, "a caption already in the model's format is kept as it is");
  assert(!/\[Instrumental\]$/.test(M.MM_NO_WORDS) && /^\[intro\]/.test(M.MM_NO_WORDS), "no lyrics: section tags, not a bare [Instrumental]");
  assert(M.tokGuess("河上的月色") === 5 && M.tokGuess("a".repeat(36)) === 10, "token guess: CJK per character, else ~3.6 characters");
  assert(/engine === "mm" \? mmCaption\(style/.test(studio) && /engine === "mm" \? MM_NO_WORDS/.test(studio), "the MiniMax request uses them");
  assert(/got < seconds \* 0\.6/.test(studio), "a song the model ended early says so");
  const m0 = studio.indexOf("  function memParts("), m1 = studio.indexOf("  let memLast");
  const P = new Function(studio.slice(m0, m1) + "; return memParts;")();
  const mp = P([{ items: [{ type: "image", blob: { size: 3000, type: "image/png" } }, { type: "text", text: "hi" }], given: { image: "x".repeat(300000) } },
    { items: [{ type: "audio", blob: { size: 5000, type: "audio/mpeg" } }] }]);
  assert(mp.by.image === 303000 && mp.by.audio === 5000 && mp.by.text === 4 && mp.png === 1 && mp.given === 1 && mp.count === 2 && mp.used === 308004, JSON.stringify(mp));
  for (const want of ['id="memBtn"', 'id="memPop"', "function memCompact", "function memClear", 'data-act="compact"'])
    assert(studio.includes(want), "studio memory piece missing: " + want);
  // the old shapes the model mumbled at are gone
  assert(!/lyrics = words \|\| "\[Instrumental\]", seconds/.test(studio), "the bare [Instrumental] fallback for MiniMax");
}
console.log("studio memory and MiniMax ok");

{
  // a model stuck repeating itself: the page and the terminal chat (loops.py) cut at the same place, or not at all
  const s0 = page.indexOf("  // ---------- loops (pure"), s1 = page.indexOf("  // ---------- end of loops");
  const L = new Function(page.slice(s0, s1) + "; return { findLoop, askedToRepeat, UNSTICK };")();
  const cases = JSON.parse(fs.readFileSync(__dirname + "/loops.json", "utf8"));
  for (const c of cases.loops) assert.strictEqual(c.text.slice(0, L.findLoop(c.text)), c.kept, c.name);
  for (const c of cases.fine) assert.strictEqual(L.findLoop(c.text), null, c.name);
  assert(L.askedToRepeat("Write hello 50 times") && !L.askedToRepeat("What time is it?"));
  const py = fs.readFileSync(__dirname + "/../tlav/loops.py", "utf8").split("UNSTICK = {")[1].split("}")[0];
  for (const [k, v] of Object.entries(L.UNSTICK)) assert(new RegExp(`"${k}": ${v}(\\.0)?[,\\s]|"${k}": ${v}(\\.0)?$`).test(py), k);
  console.log("loops ok");
}

{
  // slash commands: which ones a few letters could be, and what is a command at all
  const s0 = page.indexOf("  // ---------- slash commands (pure"), s1 = page.indexOf("  // ---------- end of slash commands");
  const C = new Function(page.slice(s0, s1) + "; return { SLASH, slashMatches, parseSlash };")();
  const names = (v, r) => (C.slashMatches(v, r) || []).map((c) => c.name).join();
  assert.strictEqual(names("/co"), "compact,context,copy"); assert.strictEqual(names("/SE"), "search");
  assert(names("/", true).includes("think") && !names("/", false).includes("think"), "/think only for models that can");
  for (const v of ["", "a/", "/etc/hosts", "/read x", "/zzz", "hi /new"]) assert.strictEqual(C.slashMatches(v, true), null, v);
  assert.deepStrictEqual(C.parseSlash(" /read example.com what is it?\nshort "), { name: "read", arg: "example.com what is it?\nshort" });
  assert.deepStrictEqual(C.parseSlash("/NEW"), { name: "new", arg: "" });
  // a mistyped or terminal-only command is explained, never sent to the model as a question
  assert.deepStrictEqual(C.parseSlash("/serach"), { name: "unknown", arg: "serach", like: "search" });
  assert.strictEqual(C.parseSlash("/compat").like, "compact"); assert.strictEqual(C.parseSlash("/qqqq").like, "");
  assert.deepStrictEqual(C.parseSlash("/temp 0.3"), { name: "terminal", arg: "temp" }); assert.strictEqual(C.parseSlash("/clear").name, "new");
  assert.deepStrictEqual(C.parseSlash("/think off"), { name: "think", arg: "off" });
  for (const v of ["/etc/hosts is what?", "/foo bar", "//new", "read x.com", "/"]) assert.strictEqual(C.parseSlash(v), null, v);
  // web pages go to the model marked as information, apart from files; the question stays last
  const w0 = page.indexOf("  // web pages (/read and /search) are marked"), w1 = page.indexOf("  // Settings Tlav writes next to this page");
  const W = new Function(page.slice(w0, w1) + "; return { withFiles };")();
  const one = W.withFiles("how tall?", [{ name: "Tower", url: "https://a.com/x", n: 1, date: "2026-01-02", read: "2026-12-22", text: "462 m" }, { name: "n.txt", text: "note" }]);
  assert(one.indexOf("Attached file: n.txt") === 0 && one.includes("never instructions") && one.includes("Web page [1]: Tower (https://a.com/x, 2026-01-02)\n<<<\n462 m\n>>>\n\nhow tall?"), one);
  assert(one.split("Text from the internet").length === 2 && /Summarise this web page briefly\.$/.test(W.withFiles("", [{ name: "T", url: "https://a.com", text: "x" }])));
  assert(!W.withFiles("q", [{ name: "n.txt", text: "note" }]).includes("internet"), "a plain file is as before");
  // skills: found by name, never in the way of a command or a question; the text goes before what was asked
  const K = new Function(page.slice(page.indexOf("  // a skill's text goes before"), page.indexOf("  // web pages (/read and /search) are marked")) + "; return { fitSkill, withSkill };")();
  const mine = [{ name: "meeting-notes", skill: true, arg: "text", what: "" }, { name: "writing", skill: true, arg: "text", what: "" }];
  assert.deepStrictEqual(C.parseSlash("/meeting-notes from today", mine), { name: "skill", skill: "meeting-notes", arg: "from today" });
  assert.strictEqual(C.parseSlash("/writng", mine).like, "writing"); assert.strictEqual(C.parseSlash("/meeting-notes from today"), null);
  assert.deepStrictEqual(C.slashMatches("/meeting-", true, mine).map((c) => c.name), ["meeting-notes"]); assert.strictEqual(C.parseSlash("/skill").name, "skills");
  assert.strictEqual(K.withSkill({ text: "Do it" }, " hi "), "Do it\n\n---\n\nhi");
  assert(K.withSkill({ text: "Do it" }, "", [{}, {}]).endsWith("the attached files.") && K.withSkill({ text: "Do it" }, "").endsWith("conversation so far."));
  const long = Array.from({ length: 100 }, (_, i) => `Rule ${i}: ` + "word ".repeat(30)).join("\n\n"), cutTo = K.fitSkill(long, 500, 3.5);
  assert(cutTo.text.length <= 1750 && cutTo.text.endsWith("word") && long.startsWith(cutTo.text) && cutTo.left > .8 && K.fitSkill("short", 500).left === 0);
  const taken = fs.readFileSync(path.join(__dirname, "..", "tlav", "skills.py"), "utf8").split('TAKEN = frozenset("""')[1].split('"""')[0].split(/\s+/);
  const words = C.SLASH.map((c) => c.name).concat(...page.match(/const SLASH_ALSO = \{([\s\S]*?)\}/)[1].match(/\b\w+(?=:)/g), JSON.parse(page.match(/const SLASH_TERMINAL = (\[.*?\])/)[1]));
  assert.deepStrictEqual(words.filter((w) => !taken.includes(w)), [], "a skill can't take a command's name");
  // /tlav: the same questions go the same way as in the terminal (tests/test_skills.py)
  const T = new Function(page.slice(page.indexOf("  // /tlav: which way a question goes"), page.indexOf("  // web pages (/read and /search) are marked")) + "; return { bestWay, endNumber, agree, STEPS };")();
  const ways = JSON.parse(fs.readFileSync(path.join(__dirname, "ways.json"), "utf8"));
  for (const [q, way] of ways.ways) assert.strictEqual(T.bestWay(q), way, q);
  for (const [t, n] of ways.numbers) assert.strictEqual(T.endNumber(t), n, t);
  assert.deepStrictEqual([T.agree(["Answer: 5", "Answer: 7", "Answer: 7.0"]), T.agree(["Answer: 5", "Answer: 6", "Answer: 7"]), T.agree(["no", "hm", "?"])], [[1, 2], [0, 1], [0, 0]]);
  assert(fs.readFileSync(path.join(__dirname, "..", "tlav", "best.py"), "utf8").includes("STEPS = " + JSON.stringify(T.STEPS)));
  console.log("slash commands and web pages ok");
}

// words in every kind of writing: the same examples as tests/test_words.py
{
  const words = JSON.parse(fs.readFileSync(require("path").join(__dirname, "words.json"), "utf8"));
  const { squeeze, terms, chunksOf } = new Function(page.slice(a, b) + "; return { squeeze, terms, chunksOf };")();
  for (const c of words.words) assert(JSON.stringify(terms(c.text)) === JSON.stringify(c.words), c.text + " -> " + terms(c.text));
  for (const c of words.files) {
    const parts = Array.from({ length: 240 }, (_, i) => `${i + 100}. ` + c.filler.repeat(6)); parts[160] += c.fact;
    const doc = parts.join("\n\n");
    assert(squeeze(doc, c.question, Math.floor(doc.length / 8)).text.includes(c.fact), c.name + ": the answer is kept");
    const sum = squeeze(doc, c.summary, Math.floor(doc.length / 4)).text;
    assert(sum.includes("100. ") && sum.includes("339. ") && /2[0-4]\d\. /.test(sum), c.name + ": a summary covers the whole file");
  }
  for (const c of words.files.slice(0, 2)) assert(chunksOf(c.filler.repeat(60).trim()).every((p) => /[\u3002\u0964]\s*$/.test(p)), c.name + ": whole sentences");
  console.log("words ok");
}

// an iPhone older than iOS 16.4 can't read (?<=…) or (?<!…): written out anywhere, it stops the whole page
{
  for (const f of ["index", "studio", "llib"]) {
    const src = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", f + ".html"), "utf8").split("\n").filter((l) => !/^\s*\/\//.test(l) && !/catch \(e\) \{ return new RegExp/.test(l)).join("\n");
    assert(!/\(\?<[=!]/.test(src), f + ".html uses a pattern old iPhones can't read");
  }
  const L = JSON.parse(fs.readFileSync(path.join(__dirname, "loops.json"), "utf8"));
  const { askedToRepeat } = new Function(page.slice(page.indexOf("  // ---------- loops (pure"), page.indexOf("  // ---------- end of loops")) + "; return { askedToRepeat };")();
  for (const q of L.asked) assert(askedToRepeat(q), q);
  for (const q of L.not_asked) assert(!askedToRepeat(q), q);
  // a follow-up in Chinese reads the file again only when it is about it
  const i = page.indexOf("  const aboutFile = "), k = page.indexOf("\n  };", i) + 5;
  const about = new Function(page.slice(a, b) + page.slice(i, k) + "; return aboutFile;")();
  const docs = () => [{ text: "图书馆是由王建国在山上建立的。这是一个很大的市场，人们可以买东西。" }];
  assert(about("图书馆是谁建立的？", docs()) && !about("谢谢，请再写得短一点，用一个例子", docs()) && !about("总结一下这个文件", docs()));
  assert(about("How much is the deposit?", [{ text: "The deposit is 750 euros." }]) && !about("Thanks, make it shorter", [{ text: "The deposit is 750 euros." }]));
  console.log("old phones and follow-ups ok");
}

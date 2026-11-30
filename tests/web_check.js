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

// the studio page (pictures, video, speech, music) parses
const studio = fs.readFileSync(path.join(__dirname, "..", "tlav", "web", "studio.html"), "utf8");
new Function(studio.split("<script>")[1].split("</script>")[0]);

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
assert(!t.includes("ACME Confidential") && !/^\d \/ 5$/m.test(t) && t.includes("Real content on page 3."));

// small files are left exactly as they are
const small = [{ name: "a.txt", text: "hello" }];
assert.strictEqual(lib.packFiles(small, "q", 4000).files[0].text, "hello");
console.log("web chat checks passed");

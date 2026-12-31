"""Answers from the person's own documents, or from the web, each with the place it comes from.

Tlav looks for the pieces of text that have to do with the question. The AI may answer from those only, and has to quote
the words it relies on. Tlav looks the quotes and the numbers up, and asks once more whether the quote answers the
question. No proof: "not found", which is a way of its own on the board. Never an answer from the AI's memory.
"""

import math
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .. import config
from . import values
from .ai import _clean, _even, found, no_orders
from .checks import Said
from .more import _json, _obj, chunks
from .steps import KINDS, Again, Ctx, Done, Kind, StepError, field, place

ENDS = (".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".rtf", ".log")
PIECE = 900                      # letters of a piece
FILES, BIG = 5000, 40 * 1024 ** 2
SKIP = {"node_modules", "__pycache__", "site-packages"}


def terms(text: str) -> List[str]:
    """The words of a text as they're looked for: without accents and endings (contract, contracts)."""
    s = "".join(ch for ch in unicodedata.normalize("NFKD", text.lower().replace("\u00df", "ss")) if not unicodedata.combining(ch))
    out = []
    for w in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]|\d+(?:[.,]\d+)*|[^\W\d_]+", s):
        if w[0].isdigit() or len(w) == 1 and ord(w) > 0x3000:
            out.append(w)
        elif len(w) > 2:
            out.append(w[:7] if len(w) > 7 else w[:-1] if len(w) > 4 and w[-1] in "sne" else w)
    return out


_STOP = set(terms("the and for are was were what when where who how much many does did has have had with from that this which will can our your "
                  "der die das und ist sind war wie viel wann wer was wo von mit f\u00fcr ein eine den dem des unser "
                  "le la les des une est sont quand combien qui pour dans avec notre el los las una es son cu\u00e1ndo cu\u00e1nto qui\u00e9n para con nuestro "
                  "il gli uno sono quando quanto chi per con nostro o os as um uma quanto quem"))


class Library:
    """The words of the documents in the folders the person picked, kept so that only changed files are read again."""

    def __init__(self, path: Optional[Path] = None):
        p = path or config.home() / "flows" / "library.db"
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.db = self._open(p)
        except sqlite3.DatabaseError:                          # damaged: it's only a copy of what the files say
            for q in (p, Path(str(p) + "-wal"), Path(str(p) + "-shm")):
                try:
                    q.unlink()
                except OSError:
                    pass
            self.db = self._open(p)

    @staticmethod
    def _open(p: Path) -> sqlite3.Connection:
        db = sqlite3.connect(str(p), timeout=20, check_same_thread=False)
        try:
            db.executescript("""PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY, path TEXT UNIQUE, size INTEGER, time REAL, why TEXT);
                CREATE TABLE IF NOT EXISTS parts(id INTEGER PRIMARY KEY, file INTEGER, n INTEGER, text TEXT, len INTEGER);
                CREATE TABLE IF NOT EXISTS words(word TEXT, part INTEGER, n INTEGER);
                CREATE INDEX IF NOT EXISTS w ON words(word); CREATE INDEX IF NOT EXISTS wp ON words(part); CREATE INDEX IF NOT EXISTS pf ON parts(file);""")
            db.execute("SELECT count(*) FROM files").fetchone()
        except sqlite3.DatabaseError:
            db.close()                                         # (Windows doesn't delete an open file)
            raise
        return db

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def walk(folder: Path) -> List[Path]:
        out, top = [], os.path.realpath(folder)
        for d, dirs, names in os.walk(folder, followlinks=False):
            dirs[:] = sorted(x for x in dirs if not x.startswith((".", "$")) and x not in SKIP)
            for n in sorted(names):
                p = Path(d, n)
                if n.lower().endswith(ENDS) and not n.startswith((".", "~$")):
                    if p.is_symlink() and os.path.commonpath([os.path.realpath(p), top]) != top:
                        continue                               # a link that leads out of the folder
                    out.append(p)
                    if len(out) > FILES:
                        raise StepError(f"There are more than {FILES:,} documents in {folder.name}. Pick a folder with fewer.")
        return out

    def update(self, folder: Path, tell: Callable[[str], None] = lambda w: None, stopped: Callable[[], bool] = lambda: False) -> dict:
        """Read what is new or changed. {files, unread: [(name, why)]}"""
        ps, db = self.walk(folder), self.db
        root = str(folder).rstrip("/\\") + os.sep
        known = {r[1]: r for r in db.execute("SELECT id, path, size, time, why FROM files WHERE substr(path, 1, ?) = ?", (len(root), root))}
        unread, last = [], time.time()
        for n, p in enumerate(ps, 1):
            if stopped():
                raise StepError("Stopped.")
            if time.time() - last > .7:
                tell(f"reading {n} of {len(ps)}")
                last = time.time()
            try:
                st = p.stat()
            except OSError:
                continue
            old = known.pop(str(p), None)
            if old and old[2] == st.st_size and abs(old[3] - st.st_mtime) < .01:
                if old[4]:
                    unread.append((p.name, old[4]))
                continue
            text, why = self._read(p, st.st_size)
            with db:
                self._drop(old[0] if old else None)
                fid = db.execute("INSERT INTO files(path, size, time, why) VALUES(?,?,?,?)", (str(p), st.st_size, st.st_mtime, why)).lastrowid
                for k, part in enumerate(chunks(text, PIECE)):
                    ws = terms(p.stem + " " + part)
                    pid = db.execute("INSERT INTO parts(file, n, text, len) VALUES(?,?,?,?)", (fid, k, part, len(ws))).lastrowid
                    count: Dict[str, int] = {}
                    for w in ws:
                        count[w] = count.get(w, 0) + 1
                    db.executemany("INSERT INTO words VALUES(?,?,?)", [(w, pid, c) for w, c in count.items()])
            if why:
                unread.append((p.name, why))
        with db:
            for r in known.values():                           # gone from the folder
                self._drop(r[0])
        return {"files": len(ps), "unread": unread}

    def _drop(self, fid: Optional[int]) -> None:
        if fid is not None:
            self.db.execute("DELETE FROM words WHERE part IN (SELECT id FROM parts WHERE file = ?)", (fid,))
            self.db.execute("DELETE FROM parts WHERE file = ?", (fid,))
            self.db.execute("DELETE FROM files WHERE id = ?", (fid,))

    @staticmethod
    def _read(p: Path, size: int) -> Tuple[str, str]:
        from ..chat import read_attachment
        if size > BIG:
            return "", "too big"
        try:
            got, why = read_attachment(str(p), False)
        except Exception:  # noqa: BLE001 - one odd file must not stop the others
            return "", "can't be opened"
        if not got or not got.get("text"):
            return "", "a scan without text" if "scan" in why else "is empty" if "empty" in why or "no text" in why else "can't be opened"
        return got["text"][:3_000_000].encode("utf-8", "replace").decode(), ""

    def find(self, folder: Path, words: List[str], most: int = 6) -> List[dict]:
        """The pieces that have most to do with these words (BM25)."""
        root = str(folder).rstrip("/\\") + os.sep
        n, avg = self.db.execute("SELECT count(*), avg(len) FROM parts JOIN files ON files.id = parts.file WHERE substr(path, 1, ?) = ?", (len(root), root)).fetchone()
        if not n:
            return []
        score: Dict[int, float] = {}
        for w in dict.fromkeys(words):
            rows = self.db.execute("SELECT words.part, words.n, parts.len FROM words JOIN parts ON parts.id = words.part JOIN files ON files.id = parts.file WHERE word = ? AND substr(path, 1, ?) = ?", (w, len(root), root)).fetchall()
            idf = math.log(1 + (n - len(rows) + .5) / (len(rows) + .5))
            for part, f, size in rows:
                score[part] = score.get(part, 0) + idf * f * 2.2 / (f + 1.2 * (.25 + .75 * size / (avg or 1)))
        out = []
        for part, s in sorted(score.items(), key=lambda x: -x[1])[:most]:
            path, k, text = self.db.execute("SELECT path, parts.n, text FROM parts JOIN files ON files.id = parts.file WHERE parts.id = ?", (part,)).fetchone()
            after = self.db.execute("SELECT text FROM parts WHERE file = (SELECT file FROM parts WHERE id = ?) AND n = ?", (part, k + 1)).fetchone()
            out.append({"name": Path(path).name, "file": path, "text": text + (after[0][:250] if after else ""), "score": round(s, 2)})
        return out


# ------------------------------------------------------------------ an answer with its proof

def answer(c: Ctx, question: str, parts: List[dict]) -> dict:
    """{text, quotes: [{n, words}], why}. text is empty when these pieces don't say it."""
    body, orders = "", 0
    for n, p in enumerate(parts, 1):
        t, k = no_orders(p["text"].strip())
        p["clean"], orders = t, orders + k
        body += f"[{n}] {p['name']}\n{t}\n\n"
    order = "You answer a question from numbered pieces of text, and from nothing else: not from what you know yourself. Copy each quote word for word from one piece, short, and enough to prove the answer. If the pieces don't say the answer, give null for the answer and no quotes."
    schema = _obj({"answer": {"type": ["string", "null"], "maxLength": 700}, "quotes": {"type": "array", "maxItems": 4, "items": _obj({"piece": {"type": "integer"}, "words": {"type": "string", "maxLength": 300}})}})
    why = ""
    for again in ("", "\nCopy the quotes exactly this time, and answer only what they say."):
        data = _json(c, order, body, f"Question: {question}{again}", schema, 700)
        text = _clean(data.get("answer")) if isinstance(data, dict) else ""
        if not text:
            return {"text": "", "quotes": [], "why": "", "orders": orders}
        quotes = []
        for q in data.get("quotes") or []:
            words = str(q.get("words") or "").strip() if isinstance(q, dict) else ""
            at = q.get("piece") if isinstance(q, dict) else None
            where = [at] if isinstance(at, int) and 1 <= at <= len(parts) and _in(parts[at - 1]["clean"], words) else [n for n, p in enumerate(parts, 1) if _in(p["clean"], words)]
            if where and len(re.findall(r"\w", words)) > 1:
                quotes.append({"n": where[0], "words": words})
        if not quotes:
            why = "The AI gave an answer without a proof in the text"
            continue
        used = "\n".join(parts[q["n"] - 1]["clean"] for q in quotes) + "\n" + question
        odd = next((w for what, find in (("date", values.dates_in), ("number", values.numbers_in)) for w, _g in find(text) if not found(what, w, used) and re.sub(r"\D", "", w) not in re.sub(r"\D", "", used)), None)
        if odd and not re.fullmatch(r"\[?\d\]?", odd):
            why = f"{odd} isn't in the text the AI quoted"
            continue
        said = "\n".join(f"\u201c{q['words']}\u201d ({parts[q['n'] - 1]['name']})" for q in quotes)
        ok = _json(c, "You check an answer strictly against quotes.", f"QUESTION: {question}\nANSWER: {text}\nQUOTES:\n{said}", "Do the quotes really prove this answer to exactly this question (the same person, thing, year)? Answer yes or no.", _obj({"proven": {"enum": ["yes", "no"]}}), 30)
        if isinstance(ok, dict) and ok.get("proven") == "yes":
            return {"text": text, "quotes": quotes, "why": "", "orders": orders}
        return {"text": text, "quotes": quotes, "why": "The AI isn't sure that the quote proves this answer", "orders": orders}
    return {"text": text, "quotes": [], "why": why, "orders": orders}


def _in(text: str, words: str) -> bool:
    a, b = _even(words).strip(" .,:;\"'\u2026"), _even(text)
    return bool(a) and (a in b or re.sub(r"\W+", " ", a) in re.sub(r"\W+", " ", b))


def look_for(c: Ctx, question: str) -> List[str]:
    """The words to look for: the question's own, and others a document would use for the same."""
    own = [w for w in terms(question) if w not in _STOP]
    try:
        data = _json(c, "You help to search in documents.", question, "Which words would stand in a document that answers this question? Give up to 10 single words: other words for the same, in the language of the question and in English. No words of the question itself.",
                     _obj({"words": {"type": "array", "maxItems": 10, "items": {"type": "string", "maxLength": 40}}}), 120)
        more = [w for x in data.get("words") or [] for w in terms(str(x)) if w not in _STOP]
    except Again:
        more = []
    return own + [w for w in dict.fromkeys(more) if w not in own][:12]


class AskDocs(Kind):
    id, group, name, icon, ai, proven = "docs", "AI", "Ask my documents", "books", True, True
    about = "Looks for the answer in a folder of documents, and shows where it stands."
    fields = [field("question", "Question", "long", help_="For example: When does the rental contract end?"), field("folder", "Folder with the documents", "folder")]
    gives = {"text": "the answer", "quote": "the words that prove it", "file": "the document", "name": "its name"}

    def ways(self, s):
        return [{"id": "found", "name": "found"}, {"id": "none", "name": "not found"}]

    def run(self, c, intent):
        q, root = " ".join(c.text("question", "The question is empty.").split())[:600], place(c.text("folder"))
        lib = Library()
        try:
            state = lib.update(root, c.tell, c.stopped)
            if not state["files"]:
                raise StepError(f"There are no documents Tlav can read in {root.name}.")
            c.tell("looking for the answer")
            parts = lib.find(root, look_for(c, q))
        except sqlite3.Error as e:
            raise Again(f"Tlav's list of your documents can't be used right now ({e}).") from None
        finally:
            lib.close()
        got = answer(c, q, parts) if parts else {"text": "", "quotes": [], "why": "", "orders": 0}
        return finish(got, parts, state)


def finish(got: dict, parts: List[dict], state: Optional[dict] = None) -> Done:
    skipped = [n for n, _w in (state or {}).get("unread", [])]
    note = ""
    if skipped:
        note = f"{len(skipped)} document" + ("" if len(skipped) == 1 else "s") + " couldn't be read (" + ", ".join(skipped[:3]) + ("\u2026" if len(skipped) > 3 else "") + ")"
    first = parts[got["quotes"][0]["n"] - 1] if got["quotes"] else None
    where = "url" if first and "url" in first else "file"
    out = {"text": got["text"], "quote": got["quotes"][0]["words"] if first else "", where if first else "file": first[where] if first else "", "name": first["name"] if first else "",
           "_show": {"text": first["clean"][:1500] if first else "", "marks": [q["words"] for q in got["quotes"]], "from": first["name"] if first else ""}}
    said = []
    if not got["text"]:
        said.append(Said(True, "It isn't there: nothing in the text answers this"))
        return Done(out, ["none"], said + ([Said(True, note)] if note else []))
    if got["why"]:
        return Done(out, ["found"], [Said(False, got["why"], "text")])
    said.append(Said(True, f"Proven by {first['name']}"))
    if got["orders"]:
        said.append(Said(True, "Left out: lines that give orders to an AI"))
    return Done(out, ["found"], said + ([Said(True, note)] if note else []))


class LookUp(Kind):
    id, group, name, icon, ai, proven, web = "look_up", "Web", "Look it up", "globe", True, True, True
    about = "Searches the web, reads the best pages and answers, with the page it comes from."
    fields = [field("question", "What do you want to know?", "long", help_="For example: When is the next train strike in Germany?"),
              field("search", "Search for", "text", need=False, help_="Empty: the question itself. These words go to the search service.")]
    gives = {"text": "the answer", "quote": "the words that prove it", "url": "the page", "name": "its name"}

    def ways(self, s):
        return [{"id": "found", "name": "found"}, {"id": "none", "name": "not found"}]

    def run(self, c, intent):
        from .. import online
        if online.allowed() is not True:
            raise StepError(online.OFF)
        q = " ".join(c.text("question", "The question is empty.").split())[:400]
        c.tell("searching")
        try:
            got = online.search(c.text("search").strip()[:200] or q, 6600, 4)
        except online.OnlineError as e:
            raise Again(str(e)) from None
        parts = [{"name": r["title"][:90] or r["site"], "url": r["url"], "text": (f"(from {r['date']})\n" if r["date"] else "") + r["text"]} for r in got["results"]]
        c.tell("reading the pages")
        today = time.strftime("%d %B %Y", time.localtime(c.now()))
        return finish(answer(c, f"{q} (Today is {today}.)", parts), parts)


for _k in (AskDocs, LookUp):
    KINDS[_k.id] = _k()

"""More the AI can do with texts: pull out a list, translate, compare two, or whatever the person asks for.

What can be checked is checked against the text itself: every value of a list must stand there, and on lines that belong
together; numbers must survive a translation; a difference is only one if the quote stands in the one text and not in the
other. What can't be checked is called "by AI".
"""

import json
import re
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from . import values
from .ai import _OTHER, _clean, _even, _said, ask, found, no_orders, read_twice, same, source, tidy
from .checks import Said
from .senses import loops
from .steps import KINDS, Again, Asks, Ctx, Done, Kind, field

MOST = 200                       # rows
CHUNK = 4500                     # letters of a text that are gone through at a time


def _json(c: Ctx, order: str, text: str, want: str, schema: dict, room: int) -> dict:
    got = ask(c, order + "\nAnswer with JSON.", text, want, schema, room)
    try:
        data = json.loads(got)
    except ValueError:
        raise Again("The AI's answer can't be used.") from None
    return data if isinstance(data, dict) else {}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def chunks(text: str, most: int = CHUNK) -> List[str]:
    """Whole lines, cut where there's an empty one if possible."""
    out, now = [], ""
    for line in text.splitlines(True):
        while len(line) > most:                                 # one endless line
            at = max(line.rfind(" ", 0, most), line.rfind("\u3002", 0, most) + 1)
            at = at if at > most // 2 else most
            line, rest = line[:at], line[at:]
            out.append(now + line)
            now, line = "", rest
        if len(now) + len(line) > most or len(now) > most * .7 and not line.strip():
            out.append(now)
            now = ""
        now += line
    return [x for x in out + [now] if x.strip()]


# ------------------------------------------------------------------ a list

def _where(row: Dict[str, str], cols: List[dict], lines: List[str], used: Dict[int, int]) -> Optional[Tuple[int, int]]:
    """The lines that hold all of a row's values: one line, or a few that follow each other. Free ones first."""
    want = [(f.get("what", "text"), row[str(f["name"]).strip()]) for f in cols if row.get(str(f["name"]).strip())]
    if not want:
        return None
    for size in (1, 2, 3, 4):
        spots = []
        for n in range(len(lines) - size + 1):
            part = "\n".join(lines[n:n + size])
            if all(found(w, v, part) for w, v in want):
                spots.append(n)
        if spots:
            n = min(spots, key=lambda n: (max(used.get(k, 0) for k in range(n, n + size)), n))
            return n, n + size
    return None


def _shape(line: str) -> str:
    """What a line looks like: 9 for a number, a for a word."""
    s = re.sub(r"\d[\d.,'\u2019 ]*\d|\d", "9", line)
    s = re.sub(r"[^\W\d_]+(?:[ \-/&][^\W\d_]+)*", "a", s)
    return " ".join(s.split())


# lines that sum up, or say something about the whole: no rows
_SUMS = re.compile(r"(?i)(?<![^\W\d_])(sub-?\s?total|total\w*|sum|summe|amount (due|to pay)|to pay|gesamt\w*|zwischensumme|\w*betrag|montant|importe|totale|suma|soma|balance|saldo|" + _OTHER["net"] + "|" + _OTHER["tax"] + "|" + _OTHER["old"] + r")(?![^\W\d_])")


class Rows(Kind):
    id, group, name, icon, ai, proven = "rows", "AI", "Pull out a list", "list", True, True
    about = "Gives you every item of a text as rows: the lines of a bill, the names in a letter, the dates of a plan."
    fields = [field("source", "What to read", "source"), field("what", "One row for each", "text", help_="For example: item on the bill"), field("columns", "Columns", "facts")]
    gives = {"rows": "the rows", "count": "how many"}

    def problem(self, s):
        return super().problem(s) or KINDS["facts"].problem(dict(s, facts=s.get("columns")))

    HEAD = "You read a text carefully and list what is asked for, in the order of the text. Copy values exactly as they're written. Leave nothing out, add nothing, never calculate."

    @classmethod
    def pull(cls, c: Ctx, text: str, what: str, cols: List[dict]) -> Tuple[List[Dict[str, str]], List[Said]]:
        how = {"text": "copied word for word", "number": "the number exactly as it's written, without the currency", "date": "the date exactly as it's written"}
        keys = {f"c{n}": f for n, f in enumerate(cols)}
        want = f"List every {what}. One object for each, with:\n" + "\n".join(f"{k}: {_said(f)} \u2014 {how[f.get('what', 'text')]}" for k, f in keys.items()) + \
            "\nIf something isn't there for one of them, give null for it. Totals and headings aren't rows. If there is none at all, give an empty list."
        schema = _obj({"rows": {"type": "array", "maxItems": 80, "items": _obj({k: {"type": ["string", "null"], "maxLength": 200} for k in keys})}})
        rows, parts = [], chunks(text)
        for n, part in enumerate(parts):
            if len(parts) > 1:
                c.tell(f"part {n + 1} of {len(parts)}")
            data = _json(c, cls.HEAD, part, want, schema, 2600)
            for r in data.get("rows") or [] if isinstance(data, dict) else []:
                row = {str(f["name"]).strip(): _clean(r.get(k)) for k, f in keys.items()} if isinstance(r, dict) else {}
                if any(row.values()):
                    rows.append(row)
        return rows, cls.judge(c, rows, text, what, cols)

    @classmethod
    def judge(cls, c: Ctx, rows: List[Dict[str, str]], text: str, what: str, cols: List[dict]) -> List[Said]:
        lines = [x for x in text.splitlines() if x.strip()]
        if not rows:
            return [Said(False, "The AI found nothing for the list", "rows")]
        if len(rows) > MOST:
            return [Said(False, f"The list has more than {MOST} rows", "rows")]
        used: Dict[int, int] = {}
        places = []
        for n, row in enumerate(rows, 1):
            for f in cols:
                name = str(f["name"]).strip()
                if row[name] and not found(f.get("what", "text"), row[name], text):
                    return [Said(False, f"Row {n}: {row[name]} isn't in the text", "rows")]
            at = _where(row, cols, lines, used)
            if not at:
                return [Said(False, f"Row {n} ({', '.join(v for v in row.values() if v)[:60]}): its values don't stand together in the text", "rows")]
            for k in range(*at):
                used[k] = used.get(k, 0) + 1
            places.append(at)
        apart = Said(False, "", "rows")
        for n, at in enumerate(places):                        # the others stand on one line each: then this one's values were put together from two
            if at[1] - at[0] > 1 and (any(b - a == 1 for a, b in places) or any(m != n and p[0] < at[1] and at[0] < p[1] for m, p in enumerate(places))):
                apart.words = f"Row {n + 1} ({', '.join(v for v in rows[n].values() if v)[:60]}): its values don't stand together in the text"
                return [apart]
        for n, (at, row) in enumerate(zip(places, rows)):
            if at[1] - at[0] == 1 and used[at[0]] > 1 and any(places[m] == at and rows[m] == row for m in range(n)) and lines.count(lines[at[0]]) < 2 and \
                    not _twice(row, cols, lines[at[0]]):
                return [Said(False, f"Row {n + 1} is there twice, and once in the text", "rows")]
        # the amounts add up to a number that stands in the text: then nothing is missing
        for f in cols:
            name = str(f["name"]).strip()
            nums = [values.number(r[name]) for r in rows] if f.get("what") == "number" else []
            if len(nums) > 1 and all(x is not None for x in nums):
                total = sum(Decimal(str(x)) for x in nums)
                rest = "\n".join(x for k, x in enumerate(lines) if k not in used)
                if total and any(total in g for _w, g in values.numbers_in(rest)):
                    return [Said(True, f"{len(rows)} rows, all in the text"), Said(True, f"{name} adds up to {total}, which stands in the text")]
        first, last = min(a for a, _b in places), max(b for _a, b in places)
        shapes = {_shape(lines[a]) for a, b in places if b - a == 1}
        for k in range(max(0, first - 1), min(len(lines), last + 1)):
            if k not in used and _shape(lines[k]) in shapes and "9" in _shape(lines[k]) and not _SUMS.search(lines[k]):
                return [Said(False, f"\u201c{lines[k].strip()[:70]}\u201d looks like a row too, and isn't in the list", "rows")]
        count = _json(c, "You read a text carefully and count.", text[:CHUNK * 3], f"How many are there of this: every {what}? Totals and headings don't count.", _obj({"count": {"type": "integer"}}), 40)
        n = count.get("count") if isinstance(count, dict) else None
        if n != len(rows):
            return [Said(False, f"The list has {len(rows)} row{'' if len(rows) == 1 else 's'}, and when it counted, the AI said {n}", "rows")]
        return [Said(True, f"{len(rows)} row{'' if len(rows) == 1 else 's'}, all in the text, counted twice")]

    def run(self, c, intent):
        text, orders = no_orders(source(c))
        cols = c.set["columns"]
        rows, said = self.pull(c, text, c.text("what").strip() or "item", cols)
        kinds = {str(f["name"]).strip(): f.get("what", "text") for f in cols}
        out = [{k: tidy(kinds[k], v, text) if v else "" for k, v in r.items()} for r in rows]
        if c.reading:                                          # from a photo: every number must have been read the same twice
            c.reading.again(c)
            odd = next((v for r in rows for k, v in r.items() if v and not c.reading.agrees(kinds[k], v)), None)
            if odd:
                said = [Said(False, f"{odd} was read differently the second time", "rows")]
        if orders:
            said.append(Said(True, "Left out: lines that give orders to an AI"))
        return Done({"rows": out, "count": len(out), "_show": {"rows": out[:6], "text": text[:3000], "marks": [v for r in rows[:12] for v in r.values() if len(v) > 1][:30]}}, said=said)


def _twice(row: Dict[str, str], cols: List[dict], line: str) -> bool:
    """Several items on one line: does it hold this row's values more than once?"""
    v = next((row[str(f["name"]).strip()] for f in cols if row[str(f["name"]).strip()]), "")
    return _even(line).count(_even(v)) > 1


# ------------------------------------------------------------------ translating

def lost(a: str, b: str) -> List[str]:
    """The numbers and dates of a text that its translation doesn't have. (Small whole ones may have become words.)"""
    out, have = [], values.numbers_in(b)
    days = [d for _w, g in values.dates_in(b) for d in g]
    inside = [w for w, _g in values.dates_in(a)]
    for w, g in values.dates_in(a):
        if g and not any(x in days for x in g) and not any(_same_day(x, b) for x in g):
            out.append(w)
    digits = re.sub(r"\D", "", b)
    for w, g in values.numbers_in(a):
        if any(w in d for d in inside) or g and max(g) <= 12 and all(x == int(x) for x in g):
            continue
        if g and not any(g & h for _w, h in have) and re.sub(r"\D", "", w) not in digits:
            out.append(w)
    return list(dict.fromkeys(out))


def _same_day(day: Any, text: str) -> bool:
    """A date in a language whose months Tlav doesn't know (15 czerwca 2026): the day and the year stand together, and
    it isn't a date that Tlav can read and that says something else."""
    d, y = str(day.day), str(day.year)
    for m in re.finditer(rf"(?<!\d)0?{d}(?!\d)[^\d\n]{{2,25}}{y}(?!\d)|(?<!\d){y}(?!\d)\D{{1,20}}(?:\d{{1,2}}\D{{1,3}})?0?{d}(?!\d)", text):
        if not values.dates_in(m.group(0)):
            return True
    return False


class Translate(Kind):
    id, group, name, icon, ai = "translate", "AI", "Translate", "talk", True
    about = "Translates a text or file. Tlav checks that no number or date got lost."
    fields = [field("source", "What to translate", "source"), field("lang", "Into", "text", default="English", help_="For example: English, German, Spanish")]
    gives = {"text": "the translation"}

    def run(self, c, intent):
        text, lang = source(c), c.text("lang").strip() or "English"
        order = f"You are a careful translator. Translate the text into {lang}, completely and faithfully, in the same form (lines, lists). Keep names, numbers, dates and amounts exactly. Write only the translation. If it's in {lang} already, give it back unchanged."
        out, gone, parts = [], [], chunks(text, 2200)
        for n, part in enumerate(parts):
            if len(parts) > 1:
                c.tell(f"part {n + 1} of {len(parts)}")
            room = min(3000, int(len(part) / 1.8) + 200)
            got = ask(c, order, part, f"Translate it into {lang}.", None, room)
            miss = lost(part, got)
            if miss or self._odd(part, got):
                again = ask(c, order, part, f"Translate all of it into {lang}." + (f" These must be in your translation: {', '.join(miss[:12])}." if miss else ""), None, room)
                if len(lost(part, again)) <= len(miss) and not self._odd(part, again):
                    got, miss = again, lost(part, again)
            if self._odd(part, got):
                return Done({"text": "\n\n".join(out + [got])}, said=[Said(False, self._odd(part, got), "text")])
            out.append(got.strip())
            gone += miss
        said = [Said(False, f"{gone[0]} isn't in the translation" + (f", and {len(gone) - 1} more" if len(gone) > 1 else ""), "text")] if gone else [Said(True, "All numbers and dates are there. The words are by AI")]
        return Done({"text": "\n\n".join(out)}, said=read_twice(c) + said)

    @staticmethod
    def _odd(a: str, b: str) -> str:
        if not b.strip():
            return "The AI gave no translation"
        if loops(b) and not loops(a):
            return "The AI repeats itself"
        def size(t):
            signs = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", t))
            return len(t) - signs + signs * 2.6
        k = size(b) / max(1, size(a))
        return "A part of the text is missing in the translation" if k < .45 and len(a) > 60 else "The translation says much more than the text" if k > 2.6 and len(a) > 40 else ""


# ------------------------------------------------------------------ comparing

class Compare(Kind):
    id, group, name, icon, ai, proven = "compare", "AI", "Compare two texts", "scales", True, True
    about = "Says what is different between two texts or files, with the words from each."
    fields = [field("a", "The first", "source"), field("b", "The second", "source"), field("hint", "What matters to you", "text", need=False, help_="For example: prices and dates. Empty: everything.")]
    gives = {"text": "the differences", "rows": "the differences as rows", "count": "how many", "answer": "same or different"}

    def ways(self, s):
        return [{"id": "different", "name": "different"}, {"id": "same", "name": "the same"}]

    def run(self, c, intent):
        a = no_orders(source(c, "a"))[0]
        odd, c.reading = read_twice(c), None
        b = no_orders(source(c, "b"))[0]
        odd += read_twice(c)
        if " ".join(_even(a).split()) == " ".join(_even(b).split()):
            return Done({"text": "", "rows": [], "count": 0, "answer": "same"}, ["same"], odd + [Said(True, "Word for word the same")])
        # what stands in both, line by line, isn't worth the model's time
        la, lb = [x for x in a.splitlines() if x.strip()], [x for x in b.splitlines() if x.strip()]
        sa, sb = {_even(x) for x in la}, {_even(x) for x in lb}
        oa, ob = [x for x in la if _even(x) not in sb], [x for x in lb if _even(x) not in sa]
        if len(oa) + len(ob) < len(la) + len(lb) and oa + ob:
            a2, b2 = "\n".join(oa), "\n".join(ob)
        else:
            a2, b2 = a, b
        hint = c.text("hint").strip()
        order = "You compare two versions of a text. List what is really different in meaning: a changed number, date, name, condition, something added or taken away. Not different wording for the same." + (f" What matters most: {hint}." if hint else "") + \
            "\nFor each difference: what it is about (a few words), the words from the first text and the words from the second, copied exactly and as short as possible. If one of them says nothing about it, give null there."
        data = _json(c, order, f"FIRST TEXT:\n{a2[:9000]}\n\nSECOND TEXT:\n{b2[:9000]}", "What is different?",
                     _obj({"differences": {"type": "array", "maxItems": 30, "items": _obj({"about": {"type": "string", "maxLength": 80}, "first": {"type": ["string", "null"], "maxLength": 240}, "second": {"type": ["string", "null"], "maxLength": 240}})}}), 1800)
        rows = []
        for d in data.get("differences") or [] if isinstance(data, dict) else []:
            x, y = _clean(d.get("first")), _clean(d.get("second"))
            x, y = x if _has(a, x) else "", y if _has(b, y) else ""
            if (x or y) and _even(x) != _even(y) and not (x and not y and _has(b, x)) and not (y and not x and _has(a, y)):
                row = {"about": _clean(d.get("about")) or "a difference", "first": x, "second": y}
                if row not in rows:
                    rows.append(row)
        # numbers and dates that changed and that it didn't mention
        told = " ".join(r["first"] + " " + r["second"] for r in rows)
        for one, other, key in ((a2, b, "first"), (b2, a, "second")):
            for what, find in (("date", values.dates_in), ("number", values.numbers_in)):
                for w, _g in find(one):
                    short = re.sub(r"[\s,./-]*\d{4}$", "", w) if what == "date" else w                 # ("26 June" was told already)
                    if not found(what, w, other) and not found(what, w, told) and short not in told and re.sub(r"\D", "", w) not in re.sub(r"\D", "", other):
                        line = next((x.strip() for x in one.splitlines() if w in x), w)
                        rows.append({"about": "a number" if what == "number" else "a date", "first": line[:160] if key == "first" else "", "second": line[:160] if key == "second" else ""})
                        told += " " + line
        text = "\n".join(f"- {r['about']}: " + (f"\u201c{r['first']}\u201d \u2192 \u201c{r['second']}\u201d" if r["first"] and r["second"] else f"only in the first: \u201c{r['first']}\u201d" if r["first"] else f"only in the second: \u201c{r['second']}\u201d") for r in rows)
        if not rows:
            return Done({"text": "", "rows": [], "count": 0, "answer": "same"}, ["same"], [Said(False, "The words differ, but the AI sees no difference in what they say", "answer")])
        return Done({"text": text, "rows": rows, "count": len(rows), "answer": "different", "_show": {"rows": rows[:5]}}, ["different"], odd + [Said(True, f"{len(rows)} difference{'' if len(rows) == 1 else 's'}, each looked up in both texts")])


def _has(text: str, quote: str) -> bool:
    q = _even(quote).strip(" .,:;\"'-")
    return bool(q) and q in _even(text)


# ------------------------------------------------------------------ whatever the person wants

ANSWERS = [["text", "Text"], ["yesno", "Yes or no"], ["words", "One of my words"], ["number", "A number"], ["date", "A date"], ["rows", "A list"]]


class Own(Kind):
    id, group, name, icon, ai = "own", "AI", "Do this with AI", "wand", True
    about = "Your own instruction, for anything the other steps don't do."
    fields = [field("order", "What should it do?", "long", help_="For example: Is this customer angry? Or: Turn this into a friendly reply."), field("source", "With this", "source", need=False),
              field("how", "What do you want back?", "choice", options=ANSWERS, default="text"), field("words", "Your words", "words", need=False), field("columns", "Columns", "facts", need=False)]

    def gives_for(self, s):
        return {"rows": "the rows", "count": "how many"} if s.get("how") == "rows" else {"text": "the answer"} if s.get("how") in (None, "", "text") else {"answer": "the answer"}

    gives = {"text": "the answer"}

    def ways(self, s):
        return [{"id": "yes", "name": "yes"}, {"id": "no", "name": "no"}] if s.get("how") == "yesno" else super().ways(s)

    def problem(self, s):
        why = super().problem(s)
        if why:
            return why
        if s.get("how") == "words":
            w = [values.plain(x) for x in s.get("words") or []]
            return "It needs two words at least." if len([x for x in w if x]) < 2 else "Two of your words are the same." if len(set(w)) < len(w) else None
        if s.get("how") == "rows":
            return "The list has no columns yet." if not s.get("columns") else KINDS["facts"].problem(dict(s, facts=s["columns"]))
        return None

    def run(self, c, intent):
        how, order = c.set.get("how") or "text", " ".join(c.text("order").split())
        v = c.set.get("source")
        text = source(c) if v not in (None, "", []) else ""
        if how == "rows":
            rows, said = Rows.pull(c, no_orders(text)[0], order, c.set["columns"])
            return Done({"rows": rows, "count": len(rows), "_show": {"rows": rows[:6]}}, said=said)
        head = "You do exactly what the person asks, and use only the request and the text. Never invent facts."
        body = text or "(no text)"
        if how == "text":
            from .ai import Write
            got = ask(c, head + " Write only the result, nothing around it.", body, "Do this: " + order, None, 1400)
            return Write.judge(got)
        if how in ("yesno", "words"):
            some = ["yes", "no"] if how == "yesno" else [str(w).strip() for w in c.set["words"]]
            got = []
            for names in (some, some[::-1]):                      # asked twice, in another order: a guess often changes
                data = _json(c, head, body, f"{order}\nAnswer with one of: {', '.join(names)}. If none can be said, answer \"unclear\".", _obj({"answer": {"enum": names + ["unclear"]}}), 60)
                got.append(data.get("answer") if isinstance(data, dict) else None)
            ok = got[0] == got[1] and got[0] in some
            if how == "yesno":
                if not ok:
                    raise Asks("way", f"The AI isn't sure: {order[:200]}", [("yes", "Yes"), ("no", "No"), ("stop", "Stop this run")])
                return Done({"answer": got[0]}, [got[0]], [Said(True, "Asked twice, the same answer: Tlav can't prove it")])
            if ok:
                return Done({"answer": got[0]}, said=[Said(True, "Asked twice, the same answer: Tlav can't prove it")])
            left = [g for g in dict.fromkeys(got) if g in some]
            return Done({"answer": left[0] if left else ""}, said=[Said(False, "The AI isn't sure which of your words fits", "answer", left + [w for w in some if w not in left][:3 - len(left)])])
        got = []
        for more in ("", " Read everything again from the start before you answer."):
            data = _json(c, head, body, f"{order}{more}\nAnswer with {'the number alone, without a currency or unit' if how == 'number' else 'the date alone, as YYYY-MM-DD'}. If it can't be said, give null.", _obj({"answer": {"type": ["string", "null"], "maxLength": 60}}), 80)
            got.append(_clean(data.get("answer")) if isinstance(data, dict) else "")
        find = values.numbers if how == "number" else values.dates
        good = [g for g in got if g and find(g)]
        x = tidy(how, good[0], text) if good else ""
        if len(good) < 2 or not same(how, *good):
            return Done({"answer": x}, said=[Said(False, "The AI has no answer to this" if not good else f"The AI said {got[0] or 'nothing'} the first time and {got[1] or 'nothing'} the second", "answer", list(dict.fromkeys(tidy(how, g, text) for g in good)))])
        there = bool(text) and found(how, good[0], text)
        return Done({"answer": x}, said=[Said(True, "It stands in the text" if there else "The AI worked it out, twice the same: Tlav can't prove it")])


for _k in (Rows, Translate, Compare, Own):
    KINDS[_k.id] = _k()

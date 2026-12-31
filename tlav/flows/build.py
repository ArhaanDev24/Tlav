"""Say it, and it builds itself: a sentence becomes a workflow on the board.

A small model can't draw a whole board. So it's asked little at a time: first which start and which steps, only from
Tlav's own list; then, step by step, the words a person would type. Which value goes where, the columns, the wires, the
branches and loops, Tlav works out itself. Folders, tables, addresses and keys are never guessed: they stay open. What
no step can do is said. The result is a normal board, switched off.
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import starts, store  # noqa: F401 (starts adds its steps)
from .ai import WHATS
from .engine import KINDS, Plan
from .more import _json, _obj
from .steps import Ctx, StepError

# what the model is told about each kind of step
STARTS = {"new_file": "a new file or photo appears in a folder", "clock": "at a time: every day, on weekdays, every month, every hour", "page_changed": "a web page changes", "telegram_start": "the person sends a Telegram message",
          "button": "the person presses a button, or no start is said at all"}
STEPS = {
    "facts": "reads a text, document, scan or photo of paper and pulls out single values (sender, date, amount...)", "rows": "pulls out a list with several items (all lines of a bill, all names)",
    "sort": "decides which of several groups a text or file belongs to (bill, letter, advertising...)", "summary": "summarises a text, document or recording", "translate": "translates into a language",
    "ai_write": "writes a new text (a reply, a reminder, a post)", "compare": "compares two texts", "docs": "answers a question from a folder of documents", "own": "any other thinking about a text: judge it, answer yes or no about it, choose, change it",
    "scan": "turns a photo or scan of paper into plain text", "look": "says what is on a photo, or answers yes or no about it", "listen": "turns a recording or voice memo into text",
    "speak": "reads a text or a whole document aloud into a sound file", "make_picture": "paints a picture, or changes one", "move": "moves, copies or renames a file into a folder", "write": "writes text into a text file, or adds it to one",
    "row": "adds a row to a table (Excel, CSV)", "table": "reads the rows of a table", "if": "goes on only if a value is over, under, equal, before, after...", "each": "does the next steps once for every row of a list",
    "wait": "waits minutes, hours or days", "ask": "asks the person yes or no before it goes on", "page": "reads a web page whose address is known", "look_up": "searches the web for an answer",
    "telegram": "sends the person a Telegram message (also: tell me, notify me on my phone)", "discord": "posts to Discord", "slack": "posts to Slack"}
YESNO = ("if", "ask")


# the fields the model fills in; everything else Tlav works out or leaves open
ASKED = {"clock": ("how", "at", "days", "day", "n", "unit"), "button": ("ask",), "facts": ("facts",), "rows": ("what", "columns"), "sort": ("groups",), "summary": ("size", "lang"), "translate": ("lang",), "ai_write": ("order",),
         "own": ("order", "how", "words", "columns"), "look": ("how", "question"), "write": ("name", "how"), "move": ("how", "sub", "name"), "if": ("a", "how", "b"), "ask": ("text",), "look_up": ("question",), "docs": ("question",), "make_picture": ("prompt",),
         "wait": ("n", "unit"), "speak": (), "telegram": (), "discord": (), "slack": ()}
TELLS = ("speak", "telegram", "discord", "slack", "write")

EXAMPLES = [
    ("When a delivery note arrives, write the supplier and the weight into my list. If it's heavier than 500 kg, ask me first.",
     {"name": "Delivery notes", "start": "new_file", "start_what": "a new delivery note", "steps": [{"do": "facts", "what": "pull out supplier and weight in kg", "only_if": "always"}, {"do": "if", "what": "weight over 500", "only_if": "always"}, {"do": "ask", "what": "ask whether the note may be added", "only_if": "yes"}, {"do": "row", "what": "add supplier and weight to the list", "only_if": "always"}], "cant": []}),
    ("Sort my new files: invoices into one folder, manuals into another, and print the invoices",
     {"name": "Sort new files", "start": "new_file", "start_what": "a new file", "steps": [{"do": "sort", "what": "sort into Invoice or Manual", "only_if": "always"}, {"do": "move", "what": "move into the folder for invoices", "only_if": "Invoice"}, {"do": "move", "what": "move into the folder for manuals", "only_if": "Manual"}], "cant": ["printing"]}),
    ("Jeden Abend um 21 Uhr such im Netz nach dem Lottoergebnis und sag es mir auf Telegram",
     {"name": "Lottozahlen", "start": "clock", "start_what": "every day at 21:00", "steps": [{"do": "look_up", "what": "das Lottoergebnis von heute", "only_if": "always"}, {"do": "telegram", "what": "send the answer", "only_if": "always"}], "cant": []}),
    ("Is there a person on a new garden photo? Then read me a warning aloud",
     {"name": "Garden photo", "start": "new_file", "start_what": "a new photo", "steps": [{"do": "look", "what": "is there a person on it? yes or no", "only_if": "always"}, {"do": "speak", "what": "read a warning aloud", "only_if": "yes"}], "cant": []}),
    ("After every recorded meeting make a list of the decisions in a table",
     {"name": "Meeting decisions", "start": "new_file", "start_what": "a new recording of a meeting", "steps": [{"do": "rows", "what": "every decision, with who made it", "only_if": "always"}, {"do": "each", "what": "for every decision", "only_if": "always"}, {"do": "row", "what": "add the decision to the table", "only_if": "always"}], "cant": []}),
]


class CantBuild(StepError):
    pass


def outline(c: Ctx, wish: str) -> dict:
    menu = "\n".join(f"- {k}: {v}" for k, v in STARTS.items()) + "\n\nSteps:\n" + "\n".join(f"- {k}: {v}" for k, v in STEPS.items())
    shown = "\n\n".join(f"Example. The person says: {q}\n{json.dumps(a, ensure_ascii=False)}" for q, a in EXAMPLES)
    order = "You plan a small automatic workflow for a person, from a fixed list of building blocks. One start, then the steps in the order they happen. Use as few steps as possible, and only what the person asked for.\n\nStarts:\n" + menu + \
        "\n\nFor each step say in a few words what exactly it does here, with every detail the person gave (names, limits, times, languages)." \
        "\nonly_if: \"always\", or if the step should happen only after a yes or a no of an earlier step: \"yes\" or \"no\"; after sorting: the name of the group." \
        "\nReading a photo or a document needs no step of its own: facts, rows, summary, sort, translate and speak read files, photos and recordings themselves." \
        "\ncant: what the person wants and no building block can do (sending email, phone calls, buying...). Usually empty." \
        "\nAnything that arrives, is recorded, scanned, photographed or saved is a new file. A table, list or spreadsheet gets a row, not a text file.\n\n" + shown
    step = _obj({"do": {"enum": list(STEPS)}, "what": {"type": "string", "maxLength": 220}, "only_if": {"type": "string", "maxLength": 40}})
    return _json(c, order, wish, "Plan the workflow.", _obj({"name": {"type": "string", "maxLength": 40}, "start": {"enum": list(STARTS)}, "start_what": {"type": "string", "maxLength": 200}, "steps": {"type": "array", "minItems": 1, "maxItems": 9, "items": step},
                                                            "cant": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 100}}}), 900)


# ------------------------------------------------------------------ one step's settings

def _schema(f: dict, values_: List[str], places: List[str]) -> Optional[dict]:
    t = f["type"]
    if t == "choice":
        return {"enum": [o[0] for o in f["options"]]}
    if t in ("text", "long"):
        return {"type": ["string", "null"], "maxLength": 600 if t == "long" else 160}
    if t == "number":
        return {"type": ["number", "null"]}
    if t == "words":
        return {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 40}}
    if t == "facts":
        return {"type": "array", "maxItems": 8, "items": _obj({"name": {"type": "string", "maxLength": 30}, "what": {"enum": [w[0] for w in WHATS]}, "hint": {"type": "string", "maxLength": 80}})}
    if t == "days":
        return {"type": "array", "maxItems": 7, "items": {"enum": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]}}
    if t == "time":
        return {"type": "string", "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"}
    if t == "folder" and places:
        return {"enum": places + ["not said"]}
    if t == "value" and values_:
        return {"enum": values_}
    return None


def _parts(text: Any, names: Dict[str, dict]) -> Any:
    """Text with {Amount} in it, as the page keeps it: pieces of text and values."""
    if not isinstance(text, str):
        return text
    low = {k.casefold(): v for k, v in names.items()}
    out: List[Any] = []
    for piece in re.split(r"(\{[^{}]{1,60}\})", text):
        ref = low.get(piece[1:-1].strip().casefold()) if piece[:1] == "{" and piece[-1:] == "}" else None
        if ref:
            out.append(dict(ref))
        elif piece[:1] == "{" and piece[-1:] == "}":
            out.append(piece[1:-1])                          # a value that isn't there: only its name
        elif piece:
            out.append(piece)
    return out[0] if len(out) == 1 else out if any(isinstance(x, dict) for x in out) else "".join(out)


def settings(c: Ctx, wish: str, plan: str, kind, what: str, names: Dict[str, dict], places: List[str]) -> dict:
    """The words a person would type into this step."""
    ask = {f["id"]: (f, _schema(f, list(names), places)) for f in kind.fields if f["id"] in ASKED.get(kind.id, ()) or f["id"] == "text" and kind.id in TELLS and names}
    ask = {k: v for k, v in ask.items() if v[1]}
    if not ask:
        return {}
    how = {"facts": "what: text, number or date. hint: what exactly is meant, e.g. \"total to pay\"", "folder": "only if the person named one of these folders for exactly this, else \"not said\""}
    lines = "\n".join(f"- {k}: {f['name']}" + (f" ({'; '.join(o[0] + ' = ' + str(o[1]) for o in f['options'])})" if f["options"] else "") + (f". {f['help']}" if f["help"] else "") + (f". {how[f['type']]}" if f["type"] in how else "") + ("" if f["need"] else ". null if the person didn't say it") for k, (f, _s) in ask.items())
    texty = any(f["type"] in ("text", "long") for f, _s in ask.values())
    order = "You fill in the settings of one step of a workflow, from what the person said. Never invent facts, names, places or addresses they didn't give." + \
        (f"\nIn a text you can use values of earlier steps in curly brackets; they are filled in when it runs: {', '.join('{' + n + '}' for n in names)}." if names and texty else "")
    got = _json(c, order, wish, f"The whole workflow: {plan}\n\nThis step: \u201c{kind.name}\u201d. {kind.about}\nWhat it does here: {what}\n\nIts settings:\n{lines}", _obj({k: s for k, (_f, s) in ask.items()}), 700)
    out = {}
    for k, (f, _s) in ask.items():
        v = got.get(k) if isinstance(got, dict) else None
        if v in (None, "", [], "not said") or isinstance(v, str) and v.strip().lower() in ("null", "none"):
            continue
        t = f["type"]
        if t in ("text", "long"):
            v = _parts(v.strip(), names)
        elif t == "value":
            v = dict(names[v])
        elif t == "number":
            v = str(int(v)) if float(v) == int(v) else str(v)
        elif t == "words":
            v = list(dict.fromkeys(str(x).strip() for x in v if str(x).strip()))
        elif t == "days":
            v = [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(x) for x in dict.fromkeys(v)]
        elif t == "facts":
            seen, fs = set(), []
            for x in v:
                n = " ".join(str(x.get("name") or "").split())
                if n and n.casefold() not in seen:
                    seen.add(n.casefold())
                    fs.append({"name": n[0].upper() + n[1:], "what": x.get("what", "text"), "hint": str(x.get("hint") or "")})
            v = fs
        out[k] = v
    return out


def web_address(wish: str) -> str:
    """The address the person gave. Never one the AI thought of."""
    m = re.search(r"https?://[^\s,;\"'<>()]+|(?<![\w@.])(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|de|co\.uk|uk|fr|es|it|nl|eu|io|at|ch|pl|in|info|news|dev|app)(?:/[^\s,;\"'<>()]*)?", wish, re.I)
    if not m:
        return ""
    u = m.group(0).rstrip(".!?")
    return u if u.lower().startswith("http") else "https://" + u


_INTO = r"(?:into|to|to my|in den|in die|in das|ins|in meinen?|nach|dans|vers|en|a|nella|nel)"


def folders_said(wish: str, places: List[str]) -> Tuple[str, str]:
    """(the folder things come from, the one they go to), as far as the person named one of the usual ones."""
    names = {"Downloads": r"downloads?|t\u00e9l\u00e9chargements|descargas", "Documents": r"documents|dokumente|documentos|documenti", "Pictures": r"pictures|bilder|images|im\u00e1genes|immagini", "Music": r"music|musik|musique|m\u00fasica|musica", "Videos": r"videos?|movies", "Desktop": r"desktop|schreibtisch|bureau|escritorio"}
    src = dst = ""
    for n, words in names.items():
        if n not in places:
            continue
        for m in re.finditer(r"(?i)(\w+\s+(?:my |the |meinen? |mein |den |die |das |mes |mis )?)(?:" + words + r")(\s*-?\s*(?:folder|ordner|dossier|carpeta))?\b", wish):
            before, folder = m.group(1).lower(), bool(m.group(2)) or n in ("Downloads", "Desktop")
            if re.match(r"(into|to|nach|vers)\b", before) and folder:
                # "comes into my Downloads" is where it comes from; "move it into my Documents folder" is where it goes
                clause = re.split(r"[.;,]", wish[:m.start()])[-1]
                came = re.search(r"(?i)\b(comes?|arrives?|appears?|lands?|kommt|landet|arrive|llega)\b", clause) and not re.search(r"(?i)\b(move|copy|put|save|sort|verschieb\w*|kopier\w*)\b", clause) or n == "Downloads"
                src, dst = (src or n, dst) if came else (src, dst or n)
            elif re.match(r"(in|from|im|in|aus|dans|de|du|en|nel)\b", before) and folder:
                src = src or n
    return src, dst


# ------------------------------------------------------------------ putting it together

NEAR = {"file": ["file"], "source": ["file", "text", "new", "rows", "answer", "group"], "list": ["rows", "text"]}


def build(c: Ctx, wish: str, tell: Callable[[dict], None] = lambda e: None, places: Optional[Dict[str, str]] = None) -> dict:
    """{flow, cant: [...]}"""
    wish = " ".join(wish.split())[:1500]
    if len(wish) < 6:
        raise CantBuild("Say in a sentence what your PC should do.")
    places = places or {}
    tell({"words": "Thinking about the steps"})
    o = outline(c, wish)
    rows = [s for s in o.get("steps") or [] if isinstance(s, dict) and s.get("do") in STEPS]
    if o.get("start") in ("clock", "button") and rows and rows[0]["do"] == "page" and web_address(wish) and re.search(r"(?i)\bchang(e|es|ed)\b|\b\u00e4nder|cambi|\bwatch\b|is new\b|what's new", wish):
        o["start"] = "page_changed"                            # "when the price on this page changes"
    if not rows or o.get("start") not in STARTS:
        raise CantBuild("The AI found no steps for this. Say it in other words, or begin with an empty board.")
    plan = f"start: {STARTS[o['start']]} ({o.get('start_what') or ''}); " + "; ".join(f"{n}. {s['do']}: {s['what']}" for n, s in enumerate(rows, 1))
    steps: List[dict] = []
    wires: List[dict] = []
    values_: Dict[str, dict] = {}                              # the names of all values so far: {"Amount": reference}

    def add(kind: str, set_: dict, title: str = "") -> dict:
        s = {"id": f"s{len(steps) + 1}", "kind": kind, "set": set_, "title": title, "checks": [], "x": 0, "y": 0}
        steps.append(s)
        return s

    def name_values(s: dict) -> None:
        k = KINDS[s["kind"]]
        for v, n in k.gives_for(s["set"]).items():
            name = {"text": k.name + " text", "answer": "Answer", "file": "File", "name": "File name", "group": "Group", "rows": "Rows", "count": "Count", "url": "Address"}.get(v, n[0].upper() + n[1:]) if s["kind"] != "facts" else v
            values_[name] = {"step": s["id"], "value": v}

    def near(want: List[str], file: bool = False) -> Optional[dict]:
        before, todo = set(), [x for x, _w in last]             # only what really comes before it on this way
        while todo:
            i = todo.pop()
            if i not in before:
                before.add(i)
                todo += [w["from"] for w in wires if w["to"] == i]
        for s in reversed(steps):
            if s["id"] not in before:
                continue
            k = KINDS[s["kind"]]
            g = k.gives_for(s["set"])
            hit = next((w for w in want if w in g and (not file or w in k.files)), None)
            if hit and s["kind"] not in YESNO:
                return {"step": s["id"], "value": hit}
        return None
    src, dst = folders_said(wish, list(places))
    url = web_address(wish)
    rows = _better(rows, wish, o["start"])
    kinds = [o["start"]] + [r["do"] for r in rows]
    tell({"words": KINDS[o["start"]].name, "kinds": kinds, "at": 0})
    start = add(o["start"], settings(c, wish, plan, KINDS[o["start"]], o.get("start_what") or STARTS[o["start"]], {}, list(places)))
    if o["start"] == "new_file" and src:
        start["set"]["folder"] = places[src]
    if o["start"] == "page_changed":
        start["set"].update(url=url, n="60")
    if o["start"] == "clock":
        start["set"].setdefault("at", "07:00")
        if start["set"].get("how") == "week" and not start["set"].get("days"):
            start["set"]["how"] = "day"
    name_values(start)
    # where the next wire starts: (step, way). A branch is remembered by the step that decides.
    last: List[Tuple[str, str]] = [(start["id"], "")]
    decide: Optional[dict] = None                              # the last step that says yes or no
    groups: Optional[dict] = None                              # the last sorting, and its "several ways"
    loose: Dict[str, List[Tuple[str, str]]] = {}               # the ends of each branch
    for n, r in enumerate(rows, 1):
        if c.stopped():
            raise StepError("Stopped.")
        if r["do"] == "skip":
            continue
        kind, what, cond = KINDS[r["do"]], str(r.get("what") or ""), str(r.get("only_if") or "always").strip()
        tell({"words": kind.name, "kinds": kinds, "at": n})
        if r["do"] == "row" and near(["rows"]) and not any(s["kind"] == "each" for s in steps):       # a list goes into a table row by row
            e = add("each", {"list": near(["rows"]), "most": "100"})
            wires += [{"from": a, "to": e["id"], "way": w} for a, w in last]
            last = [(e["id"], "each")]
        # on which way?
        low = cond.casefold()
        if low in ("yes", "no") and decide:
            key = decide["id"] + low
            last = loose.get(key) or [(decide["id"], low)]
        elif low not in ("always", "yes", "no", "") and groups:
            word = next((g for g in groups["set"].get("words") or [] if g.casefold() == low), None)
            key = groups["id"] + (word or "*")
            last = loose.get(key) or [(groups["id"], word or "*")]
        else:
            key = ""
            if loose:                                           # after a branch: all its ends come together again
                ends = [x for L in loose.values() for x in L]
                last = list(dict.fromkeys(ends + ([] if any(k_.startswith(last[0][0]) for k_ in loose) else last)))
                loose = {}
        set_ = settings(c, wish, plan, kind, what, values_, list(places))
        for f in kind.fields:
            t, v = f["type"], set_.get(f["id"])
            if t == "folder":
                set_[f["id"]] = places.get(dst, "") if r["do"] == "move" and dst and dst.lower()[:5] in (what + " " + wish).lower() and not any(s["kind"] == "move" and s["set"].get("folder") for s in steps) else ""
            elif t in ("file", "source") and f["id"] != "from":
                got = near(NEAR["file"], True) if t == "file" else near(NEAR["source"])
                if got and (r["do"] != "compare" or f["id"] == "a") and not (r["do"] in ("ai_write", "own") and steps[-1]["kind"] == "button" and not f["need"]):
                    set_[f["id"]] = got
            elif t == "value" and f["id"] == "list":
                got = near(NEAR["list"])
                if got:
                    set_["list"] = got
            elif t == "columns" and r["do"] == "row":
                set_["columns"] = _columns(steps, values_)
        if r["do"] == "sort":
            _groups(set_, rows[n:])
        if r["do"] == "row" and any(s["kind"] == "each" for s in steps):
            set_["columns"] = _row_columns(steps) or set_["columns"]
        if r["do"] == "page":
            set_["url"] = url
        if r["do"] in TELLS and not _refs(set_.get("text")):       # what comes from the step before is what's meant to be said
            got = near(["text", "answer", "new", "rows"]) or (near(["file"], True) if r["do"] == "speak" else None)
            if got:
                set_["text"] = got if not set_.get("text") or len(str(set_["text"])) < 60 and steps[-1]["kind"] not in YESNO + ("look",) else set_["text"]
            elif not set_.get("text") and what:                  # a reminder: the words themselves
                set_["text"] = what
        if r["do"] == "make_picture" and steps[-1]["kind"] in ("button", "telegram_start") and near(["answer", "text"]):
            set_["prompt"] = near(["answer", "text"]) if not _refs(set_.get("prompt")) and steps[-1]["set"].get("ask") or steps[-1]["kind"] == "telegram_start" else set_.get("prompt")
        if r["do"] == "make_picture" and re.search(r"(?i)chang|\u00e4nder|turn (it|this|the)|edit", what) and near(["file"], True):
            set_["from"] = near(["file"], True)
        s = add(r["do"], {k: v for k, v in set_.items() if v not in (None, "", [])}, "")
        wires += [{"from": a, "to": s["id"], "way": w} for a, w in dict.fromkeys(last)]
        name_values(s)
        ways = [w["id"] for w in kind.ways(s["set"])]
        if ways == ["yes", "no"]:
            decide, last = s, [(s["id"], "yes")]
        elif r["do"] == "each":
            last = [(s["id"], "each")]
        elif r["do"] == "docs" or r["do"] == "look_up":
            last = [(s["id"], "found")]
        elif r["do"] == "compare":
            last = [(s["id"], "different")]
        else:
            last = [(s["id"], ways[0] if ways else "")]
        if r["do"] == "sort" and any(str(x.get("only_if") or "always").strip().casefold() in [str(g).casefold() for g in s["set"].get("groups") or []] for x in rows[n:]):
            w = add("ways", {"a": {"step": s["id"], "value": "group"}, "words": list(s["set"]["groups"])}, "Which group?")
            wires.append({"from": s["id"], "to": w["id"], "way": ""})
            groups, last = w, [(w["id"], "*")]
        if key:
            loose[key] = last
    flow = {"id": store.new_id(), "name": " ".join(str(o.get("name") or "").split()) or "New workflow", "on": False, "steps": steps, "wires": wires}
    _mend(flow)
    place_all(flow)
    return {"flow": store.clean(flow), "cant": cant_of(wish, [str(x) for x in o.get("cant") or []])}


def _refs(v: Any) -> bool:
    return isinstance(v, dict) and "step" in v or isinstance(v, list) and any(_refs(x) for x in v)


_TABLE = re.compile(r"(?i)\b(table|spreadsheet|excel|csv|tabelle|liste|tableau|tabla|hoja|tabella|foglio|tabela|planilha)\b")
_FILE = re.compile(r"(?i)(?<![\w@./])([\w-][\w -]{0,30}\.(?:txt|md))\b|\b(text files?|textdatei(?:en)?|fichier texte|archivo de texto)\b")
_SAVE = re.compile(r"(?i)\b(save|write (it|that|this|them|the|what)|note (it|down)|speicher\w*|schreib\w*|enregistre\w*|gu\u00e1rdal\w*|guarda\w*|salva\w*|into a file|in eine datei)\b")
_TELL = re.compile(r"(?i)telegram|\btell\b|notif|messag|remind|let me know|\bsend (it |that |them |this |me )|\bsag\b|bescheid|erinner|\bphone\b|pr\u00e9vien|avis\w|av\u00edsa|dimm|text me|ping me")
# what people often ask for and no step can do
_CANT = {"sending an email": r"\be-?mail(s|ed)?\b(?! (address|folder))|\bmail (it|that|this|them|me|to)\b|per mail|por correo|par (e-)?mail", "phone calls": r"\bcall (me|my|him|her|them)\b|\bruf mich an\b", "printing": r"\bprint(ed)?\b|\bdruck\w*|\bimprim\w*",
         "WhatsApp": r"whats ?app", "SMS": r"\bsms\b", "calendars": r"\b(calendar|kalender|calendrier|calendario)\b", "buying things": r"\b(buy|order|purchase) (it|a|an|the|new|one|some|me)\b"}
READS = ("facts", "rows", "sort", "summary", "translate", "ai_write", "own")


def _like(a: str, b: str) -> bool:
    """Invoice, invoices, "for invoices"."""
    x, y = [[w[:4] for w in re.findall(r"[^\W\d_]{3,}", s.casefold())] for s in (a, b)]
    return bool(set(x) & set(y))


def _groups(set_: dict, rows: List[dict]) -> None:
    """The groups of a sorting and the steps that belong to them, in the same words."""
    after = rows
    if after and after[0]["do"] == "if":                         # "if it's a bill": that's what the sorting said already
        hit = next((g for g in set_.get("groups") or [] if _like(str(g), str(after[0].get("what")))), None)
        if hit:
            after[0]["do"] = "skip"
            for r in after[1:]:
                if str(r.get("only_if")).strip().casefold() == "yes":
                    r["only_if"] = hit
            if not any(str(r.get("only_if")) == hit for r in after[1:]) and after[1:]:
                after[1]["only_if"] = hit
    named = [r for r in after if str(r.get("only_if") or "always").strip().casefold() not in ("always", "yes", "no", "")]
    groups = [str(g) for g in set_.get("groups") or []]
    for r in named:
        hit = next((g for g in groups if g.casefold() == r["only_if"].strip().casefold()), None) or next((g for g in groups if _like(g, r["only_if"])), None)
        if hit:
            r["only_if"] = hit
        else:
            groups.append(r["only_if"].strip())
    same = [r for r in after if r["do"] == "move" and str(r.get("only_if") or "always") == "always"]
    if not named and len(same) > 1:                              # "into pictures and documents": one way for each
        for r in same:
            r["only_if"] = next((g for g in groups if _like(g, str(r.get("what")))), None) or groups[min(same.index(r), len(groups) - 1)]
    elif not named and same and len(groups) > 1:
        hit = [g for g in groups if _like(g, str(same[0].get("what")))]
        if len(hit) == 1:                                        # "move the bills": only those
            same[0]["only_if"] = hit[0]
    set_["groups"] = list(dict.fromkeys(groups))[:8]


def _better(rows: List[dict], wish: str, start: str = "") -> List[dict]:
    """What small models get wrong again and again, put right."""
    out: List[dict] = []
    for n, r in enumerate(rows):
        after = rows[n + 1]["do"] if n + 1 < len(rows) else ""
        if r["do"] == "scan" and after in READS or r["do"] == "listen" and after in ("facts", "rows", "sort", "summary", "translate") and not any(x["do"] == "write" for x in rows[n + 1:]):
            rows[n + 1]["only_if"] = r["only_if"] if rows[n + 1].get("only_if") in ("always", "") else rows[n + 1]["only_if"]
            continue                                             # the next step reads the file itself
        if r["do"] == "page" and (start == "page_changed" and not out or not web_address(wish)):
            continue                                             # the start has read the page; or nobody said which one
        if r["do"] == "facts" and after == "speak" and re.search(r"(?i)\baloud|\bread (me|out)|vorles|\bvor\b|voix haute|voz alta|ad alta voce", wish) and not re.search(r"(?i)date|amount|who|total|sender|datum|betrag|\bwer\b", wish):
            continue                                             # all of it is to be read, not single values
        named = [k for k in ("telegram", "discord", "slack") if re.search(r"(?i)\b" + k, wish)]
        if r["do"] in ("telegram", "discord", "slack") and len(named) == 1 and start != "telegram_start":
            r = dict(r, do=named[0])                             # the one the person said, and no other
        if r["do"] == "telegram" and not _TELL.search(wish):
            continue                                             # (an email doesn't quietly become a Telegram message)
        if r["do"] == "write" and after == "move" and not _SAVE.search(wish) and not _FILE.search(wish):
            continue                                             # renaming needs no text file
        if r["do"] == "write" and re.search(r"(?i)\b(re)?name\b.{0,60}\b(after|by|with|to)\b|umbenenn|\brenomme|\brenombr", wish) and not _SAVE.search(wish) and not _FILE.search(wish) and not any(x["do"] == "move" for x in rows):
            r = dict(r, do="move")                               # giving a file a name
        if r["do"] == "table" and any(x["do"] in ("facts", "rows") for x in out):          # the table is where it goes, not what is read
            if any(x["do"] == "row" for x in rows):
                continue
            r = dict(r, do="row")
        if r["do"] == "telegram" and start == "telegram_start" and not out and not any(x["do"] != "telegram" for x in rows):
            out.append({"do": "ai_write", "what": r.get("what") or wish, "only_if": "always"})          # an answer has to be written first
        if r["do"] == "ai_write" and after == "make_picture" and start in ("button", "telegram_start") and not out:
            continue                                             # the person's own words are the description
        if r["do"] == "write" and _TABLE.search(wish) and not any(x["do"] == "row" for x in rows) and any(x["do"] in ("facts", "rows") for x in rows[:n]):
            r = dict(r, do="row")
        if out and r["do"] == out[-1]["do"] and r["do"] in ("facts", "ask", "row", "telegram") and r.get("only_if") == out[-1].get("only_if"):
            continue                                             # the same twice
        out.append(r)
    last = out[-1] if out else None
    if last and last["do"] in ("summary", "translate", "ai_write", "listen", "scan", "look", "own", "docs", "look_up", "compare") and not any(x["do"] == "write" for x in out) and (_FILE.search(wish) or _SAVE.search(wish)):
        m = _FILE.search(wish)
        out.append({"do": "write", "what": "write it into " + (m.group(1) if m and m.group(1) else "a text file"), "only_if": last.get("only_if") if last.get("only_if") not in ("yes", "no") else "always"})
    return out


def cant_of(wish: str, said: List[str]) -> List[str]:
    """What no step can do: what the AI said, and what Tlav knows itself."""
    out = [x.strip() for x in said if x.strip()]
    for name, words in _CANT.items():
        if re.search(words, wish, re.I) and not any(("mail" if "email" in name else name.split()[-1][:4].lower()) in x.lower() for x in out):
            out.append(name)
    return out[:5]


def _columns(steps: List[dict], values_: Dict[str, dict]) -> List[dict]:
    """What a table row usually takes: all facts, else what the last step gave."""
    out = []
    for s in steps:
        if s["kind"] == "facts":
            out += [{"name": f["name"], "value": {"step": s["id"], "value": f["name"]}} for f in s["set"].get("facts") or []]
    if not out:
        for s in reversed(steps):
            g = KINDS[s["kind"]].gives_for(s["set"])
            v = next((v for v in ("text", "answer", "group", "name") if v in g), None)
            if v and s["kind"] not in YESNO:
                out = [{"name": {"text": "Text", "answer": "Answer", "group": "Group", "name": "File"}[v], "value": {"step": s["id"], "value": v}}]
                break
    first = steps[0]
    if first["kind"] == "new_file" and not any(c["value"] == {"step": "s1", "value": "name"} for c in out):
        out.append({"name": "File", "value": {"step": "s1", "value": "name"}})
    seen, uniq = set(), []
    for c in out:
        if c["name"].casefold() not in seen:
            seen.add(c["name"].casefold())
            uniq.append(c)
    return uniq


def _row_columns(steps: List[dict]) -> List[dict]:
    """The columns of the list this "for each" goes through."""
    e = next((s for s in reversed(steps) if s["kind"] == "each"), None)
    src = next((s for s in steps if e and s["id"] == (e["set"].get("list") or {}).get("step")), None)
    if not src or src["kind"] not in ("rows", "own"):
        return []
    return [{"name": f["name"], "value": {"step": e["id"], "value": "item", "key": f["name"]}} for f in src["set"].get("columns") or []]


def is_open(words: str) -> bool:
    """Something only the person can fill in, and no mistake."""
    return "still empty" in words or "isn't connected yet" in words and not words.startswith("It ") or "Pick at least one day" in words


def _mend(flow: dict) -> None:
    """Whatever doesn't hold together goes; only open places may stay."""
    for _ in range(12):
        bad = [p for p in Plan(flow).problems() if not is_open(p["words"])]
        if not bad:
            return
        p, s = bad[0], next((s for s in flow["steps"] if s["id"] == bad[0]["step"]), None)
        if not s:
            raise CantBuild("The AI's plan doesn't hold together. Say it in other words. (" + p["words"] + ")")
        if "uses a value" in p["words"]:
            earlier = Plan(flow).before(s["id"])

            def ok(r):
                if r["step"] not in earlier:
                    return False
                t = next(x for x in flow["steps"] if x["id"] == r["step"])
                return r["value"] in KINDS[t["kind"]].gives_for(t["set"])
            before = str(s["set"])
            for k, v in list(s["set"].items()):
                s["set"][k] = _drop_refs(v, ok)
            if str(s["set"]) == before:                          # it stands outside of a "for each": then the value can't be used at all
                for k, v in list(s["set"].items()):
                    s["set"][k] = _drop_refs(v, lambda r: False)
        elif "isn't connected" in p["words"]:
            flow["wires"].append({"from": flow["steps"][flow["steps"].index(s) - 1]["id"], "to": s["id"], "way": KINDS[flow["steps"][flow["steps"].index(s) - 1]["kind"]].ways(flow["steps"][flow["steps"].index(s) - 1]["set"])[0]["id"]})
        elif "way that isn't there" in p["words"]:
            have = {w["id"] for w in KINDS[s["kind"]].ways(s["set"])}
            flow["wires"] = [w for w in flow["wires"] if w["from"] != s["id"] or w["way"] in have]
        else:                                                    # a setting that makes no sense: left open
            hit = next((f["id"] for f in KINDS[s["kind"]].fields if f["name"] in p["words"]), None)
            for k in [hit] if hit else [f["id"] for f in KINDS[s["kind"]].fields if f["type"] in ("words", "facts", "columns", "number")]:
                s["set"].pop(k, None)
    raise CantBuild("The AI's plan doesn't hold together. Say it in other words. (" + bad[0]["words"] + ")")


def _drop_refs(v: Any, ok: Callable[[dict], bool]) -> Any:
    if isinstance(v, dict) and "step" in v and "value" in v:
        return v if ok(v) else ""
    if isinstance(v, dict):
        return {k: _drop_refs(x, ok) for k, x in v.items()}
    if isinstance(v, list):
        return [x for x in (_drop_refs(x, ok) for x in v) if x != ""]
    return v


WIDE = {"new_file": 230, "facts": 420, "scan": 420, "look": 420, "listen": 420, "make_picture": 420, "speak": 420, "row": 470, "table": 470, "rows": 470, "compare": 470}


def place_all(flow: dict) -> None:
    """Where the cards go: from left to right, a new line when it gets too wide, branches below each other."""
    plan = Plan(flow)
    depth: Dict[str, int] = {}
    for i in plan.order:
        depth[i] = max([depth[w["from"]] + 1 for w in plan.into[i]], default=0)
    cols: Dict[int, List[str]] = {}
    for i in plan.order:
        cols.setdefault(depth[i], []).append(i)
    x, y, tall = 40, 60, 0
    for d in sorted(cols):
        w = max(WIDE.get(plan.steps[i]["kind"], 320) for i in cols[d])
        if x > 1100:
            x, y, tall = 40, y + tall + 60, 0
        for n, i in enumerate(cols[d]):
            plan.steps[i]["x"], plan.steps[i]["y"] = x, y + n * 270
        tall = max(tall, len(cols[d]) * 270)
        x += w + 60


def in_words(flow: dict) -> List[str]:
    """What it does, step by step, as Tlav (not the AI) reads the board."""
    plan, out = Plan(flow), []
    for i in plan.order:
        s = plan.steps[i]
        w = [x for x in plan.into[i] if x["way"] and x["way"] != "*"]
        out.append((f"If {w[0]['way']}: " if w and w[0]["way"] in ("yes", "no") else f"{w[0]['way']}: " if w and plan.steps[w[0]["from"]]["kind"] == "ways" else "") + plan.title(i))
    return out

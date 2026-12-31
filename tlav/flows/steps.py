"""Every kind of step: what it's called, what it needs, what it does, and how Tlav knows that it worked.

The page and the engine both read KINDS, so what a person sees and what happens can't drift apart.

A step that changes something says first what it's going to do (`prepare`). That is saved, then it's done (`run`).
If the computer stops in between, `recover` looks at what is really there: done, not done, or it asks. It never
simply does it again.
"""

import csv
import hashlib
import io
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import values
from .checks import Said

ROWS = 5000                      # of a table that is read
BIG = 64 * 1024 * 1024           # files up to this size are compared byte by byte


class StepError(Exception):
    """It didn't work, in plain words."""


class Again(StepError):
    """It didn't work now, but may in a moment (a table open in Excel, say)."""


class Asks(Exception):
    """Only the person can answer this."""

    def __init__(self, kind: str, words: str, choices: List[tuple], out: Optional[dict] = None, field: str = "", suggest: Optional[List[str]] = None):
        super().__init__(words)
        self.question = {"kind": kind, "words": words, "choices": [{"id": a, "words": b} for a, b in choices], "field": field, "suggest": suggest or []}
        self.out = out


class Until(Exception):
    """Go on at this time. The words say why it waits, if it isn't what the person asked for."""

    def __init__(self, when: float, words: str = ""):
        super().__init__(when)
        self.when, self.words = when, words


class Done:
    def __init__(self, out: Optional[dict] = None, ways: Optional[List[str]] = None, said: Optional[List[Said]] = None, note: str = "", end: bool = False):
        self.out, self.ways, self.said, self.note, self.end = out or {}, ways or [""], said or [], note, end


class File(str):
    """A file an earlier step really handled, or one the person named: not just a text that looks like a path."""


def fill(kind: "Kind", set_: dict, look: Callable[[dict], Any]) -> dict:
    """The step's settings with the values in them. Text from a page, a mail or a table can never name a file on this
    computer by itself: only a real file value counts, or a name inside a folder the person typed."""
    out = values.fill(set_, look)
    for f in kind.fields:
        v = set_.get(f["id"])
        if f["type"] == "file" and v and not isinstance(v, (str, list, dict)):
            raise StepError(f"\u201c{f['name']}\u201d isn't a file.")
        if f["type"] == "file" and v:
            parts = [v] if isinstance(v, str) or values.is_ref(v) else [p for p in v if p != ""]
            got = out[f["id"]]
            if len(parts) == 1 and values.is_ref(parts[0]):
                if not isinstance(got, File):
                    raise StepError(f"\u201c{f['name']}\u201d needs a file, and that value isn't one.")
                continue
            root = os.path.dirname(os.path.expanduser(parts[0])) if isinstance(parts[0], str) else ""
            full = os.path.expanduser(values.as_text(got))
            if not os.path.isabs(root):
                raise StepError(f"\u201c{f['name']}\u201d must begin with a folder on this computer.")
            if len(parts) > 1:
                real, top = os.path.realpath(full), os.path.realpath(root)
                if os.path.commonpath([real, top]) != top:
                    raise StepError(f"{os.path.basename(full)} would be outside of {root}.")
            out[f["id"]] = File(full)
    return out


class Ctx:
    """What a step gets to work with."""

    def __init__(self, set_: dict, given: Optional[dict] = None, point: Callable[[str], None] = lambda n: None, made: Callable[[str], None] = lambda p: None,
                 now: Callable[[], float] = time.time, stopped: Callable[[], bool] = lambda: False, model: Optional[Callable] = None, began: Optional[float] = None, raw: Optional[dict] = None, look: Optional[Callable] = None,
                 has: Callable[[str], bool] = lambda kind: True, tell: Callable[[str], None] = lambda words: None):
        self.set, self.given, self.point, self.made, self.now, self.stopped, self.model = set_, given or {}, point, made, now, stopped, model
        self.raw, self.look = raw or {}, look or (lambda r: None)             # the settings as they were made, before they were filled in
        self.has, self.tell = has, tell                       # can this computer do it (see, listen...)? and how far it is
        self.cut, self.reading = False, None                  # the last answer wasn't finished; what was read from a scan (senses.Reading)
        self.began, self.key = began if began is not None else now(), secrets.token_hex(3)

    def text(self, key: str, need: str = "") -> str:
        s = values.as_text(self.set.get(key))
        if need and not s.strip():
            raise StepError(need)
        return s


def field(id_: str, name: str, type_: str, need: bool = True, help_: str = "", options: Optional[list] = None, default: Any = None) -> dict:
    return {"id": id_, "name": name, "type": type_, "need": need, "help": help_, "options": options or [], "default": default}


class Kind:
    id = group = name = icon = about = ""
    fields: List[dict] = []
    gives: Dict[str, str] = {}              # the values the next steps can use: id -> name
    files = ("file",)                       # which of these are files on this computer
    start = acts = False                    # acts: it changes something outside Tlav
    web = False                             # it needs the internet
    ai = proven = False                     # the AI made the result; Tlav could check it against the source
    engine = ""                             # the AI it needs: chat, see, listen, voice or pictures (flows/engines.py)

    def engines(self, set_: dict) -> List[str]:
        return [self.engine or "chat"] if self.ai else []

    def ways(self, set_: dict) -> List[dict]:
        """The wires that can leave it."""
        return [{"id": "", "name": ""}]

    def gives_for(self, set_: dict) -> Dict[str, str]:
        return self.gives

    def problem(self, set_: dict) -> Optional[str]:
        for f in self.fields:
            v = set_.get(f["id"], f["default"])
            if f["need"] and (v is None or v == "" or v == [] or v == {}):
                return f"\u201c{f['name']}\u201d is still empty."
            if f["type"] == "choice" and v not in (None, "") and v not in [o[0] for o in f["options"]]:
                return f"\u201c{f['name']}\u201d has a value Tlav doesn't know."
            if f["type"] == "file" and v and not isinstance(v, (str, list)) and not values.is_ref(v):
                return f"\u201c{f['name']}\u201d isn't a file."
            if f["type"] in ("folder", "table") and v and (not isinstance(v, str) or not os.path.isabs(os.path.expanduser(v))):
                return f"\u201c{f['name']}\u201d: pick a place on this computer."
        return None

    def prepare(self, c: Ctx) -> dict:
        return {}

    def says(self, intent: dict) -> str:
        """What it's about to do, in one line (Try it asks with this)."""
        return self.name

    def run(self, c: Ctx, intent: dict) -> Done:
        raise NotImplementedError

    def recover(self, c: Ctx, intent: dict) -> Optional[Done]:
        """It was cut off. What is there now? None: nothing happened, do it."""
        return None

    makes = ""                              # what kind of file it gives or wants (picture, sound, table), so the page suggests only what fits

    def _shape(self, set_: dict) -> dict:
        return {"ways": [[w["id"], w["name"]] for w in self.ways(set_)], "gives": self.gives_for(set_)}

    def card(self) -> dict:
        how = next((f for f in self.fields if f["id"] == "how" and f["type"] == "choice"), None)
        by = {o[0]: self._shape({"how": o[0]}) for o in how["options"]} if how else {}
        base = self._shape({"how": how["default"]} if how else {})
        by = {k: v for k, v in by.items() if v != base}                   # only what differs from the usual
        return {"ways": base["ways"], "by": by, "makes": self.makes, "id": self.id, "group": self.group, "name": self.name, "icon": self.icon, "about": self.about, "fields": self.fields, "start": self.start, "acts": self.acts, "gives": self.gives, "files": list(self.files), "ai": self.ai, "engine": self.engine or ("chat" if self.ai else ""), "web": self.web}


# ------------------------------------------------------------------ places and files

_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.I)


def file_name(text: str) -> str:
    """A safe name for a file or folder, whatever text it's made from: it can't lead anywhere else."""
    s = re.sub(r"[\x00-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    s = " ".join(re.sub(r'[\\/:*?"<>|]', "-", s).split()).strip(". ")
    if _RESERVED.match(s):
        s = "_" + s
    stem, dot, end = s.rpartition(".")
    keep = dot + end if dot and 0 < len(end) <= 8 else ""
    s = s[:len(s) - len(keep)] if keep else s
    while len((s + keep).encode("utf-8", "replace")) > 180:
        s = s[:-1]
    s = s.rstrip(". ") + keep
    if not s or s in (".", ".."):
        raise StepError("There's no usable name for the file.")
    try:
        os.fsencode(s)
    except UnicodeEncodeError:                        # half a character
        s = s.encode("utf-8", "replace").decode()
    return s


def near(p: Path) -> str:
    """A folder as people say it: its name, and the one it's in."""
    return "/".join(p.parts[-2:]) if len(p.parts) > 2 else str(p)


def place(folder: str, make: bool = False) -> Path:
    p = Path(folder).expanduser()
    if not p.is_absolute():
        raise StepError("The folder isn't a place on this computer.")
    if not p.is_dir():
        if not make or p.exists():
            raise StepError(f"The folder {p} isn't there. Is the drive connected?")
        try:
            p.mkdir()
        except OSError as e:
            raise StepError(f"Tlav can't make the folder {p.name} ({e.strerror}).") from None
    return p


def inside(root: Path, *names: str) -> Path:
    """A place in the folder the person picked, and really in it: a link that leads out is refused."""
    p = root
    for n in names:
        p = p / file_name(n)
    real, top = os.path.realpath(p.parent), os.path.realpath(root)
    if os.path.commonpath([real, top]) != top:
        raise StepError(f"{p.name} would land outside the folder you picked.")
    return p


def free(p: Path) -> Path:
    """This name, or the next free one. Nothing is ever overwritten."""
    if not os.path.lexists(p):
        return p
    for n in range(2, 10000):
        q = p.with_name(f"{p.stem} ({n}){p.suffix}")
        if not os.path.lexists(q):
            return q
    raise StepError(f"There are too many files called {p.name}.")


def _hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mark(p: Path) -> dict:
    """Enough to know this file again."""
    st = p.stat()
    return {"size": st.st_size, "hash": _hash(p) if st.st_size <= BIG else "", "time": round(st.st_mtime, 2)}


def is_same(p: Path, m: dict) -> bool:
    try:
        st = p.stat()
        if st.st_size != m["size"]:
            return False
        return _hash(p) == m["hash"] if m["hash"] else abs(st.st_mtime - m["time"]) < 3
    except OSError:
        return False


def _part(dst: Path) -> Path:
    return dst.with_name("." + dst.name[:60] + ".tlav-part")


def _gone(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


def _words(e: OSError, p: Path) -> StepError:
    if isinstance(e, PermissionError):
        return Again(f"{p.name} can't be changed right now. If it's open in another program, close it there, then try again.")
    if e.errno == 28:
        return Again("The disk is full. Make some room, then try again.")
    return StepError(f"{p.name}: {e.strerror or e}.")


def put(tmp: Path, dst: Path) -> None:
    """Give a finished file its name, without ever replacing one that is there."""
    try:
        os.link(tmp, dst)
        tmp.unlink()
    except FileExistsError:
        raise Again(f"Another file called {dst.name} came in between. Try again.") from None
    except OSError:                                   # a disk that can't link (FAT, some networks)
        if os.path.lexists(dst):
            raise Again(f"Another file called {dst.name} came in between. Try again.") from None
        os.rename(tmp, dst)


SORTS = {"Picture": "jpg jpeg png gif webp heic heif bmp tif tiff svg raw cr2 nef", "Document": "pdf doc docx odt rtf txt md xls xlsx ods csv ppt pptx odp epub pages numbers key",
         "Music": "mp3 wav flac m4a ogg opus aac wma", "Video": "mp4 mkv mov avi webm m4v wmv mpg mpeg", "Archive": "zip rar 7z tar gz xz bz2 iso", "Program": "exe msi dmg pkg deb rpm appimage apk"}


def sort_of(name: str) -> str:
    end = name.rpartition(".")[2].lower() if "." in name else ""
    return next((k for k, v in SORTS.items() if end and end in v.split()), "Something else")


class NewFile(Kind):
    id, group, name, icon, start = "new_file", "Starts", "New file", "inbox", True
    about = "Starts when a new file appears in a folder."
    fields = [field("folder", "Folder to watch", "folder"), field("types", "Only these files", "text", need=False, help_="For example: pdf, jpg. Empty: every file.")]
    gives = {"file": "the file", "name": "its name", "kind": "what kind it is", "folder": "its folder"}

    def run(self, c, intent):
        p = Path(values.as_text(c.given.get("file")))
        if not p.is_file():
            raise StepError(f"{p.name or 'The file'} isn't there any more.")
        return Done({"file": str(p), "name": p.name, "kind": sort_of(p.name), "folder": str(p.parent)}, said=[Said(p.stat().st_size > 0, "The file is there" if p.stat().st_size else "The file is empty")])


class Button(Kind):
    id, group, name, icon, start = "button", "Starts", "A button", "click", True
    about = "Starts when you press the button."
    fields = [field("ask", "Ask for something first", "text", need=False, help_="For example: Which customer? Your answer can be used in the steps.")]
    gives = {"answer": "your answer", "time": "the time"}

    def run(self, c, intent):
        return Done({"answer": values.as_text(c.given.get("answer")), "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(c.began))}, said=[Said(True, "You pressed it")])


class MoveFile(Kind):
    id, group, name, icon, acts = "move", "Files", "Move or copy", "folder", True
    about = "Puts a file into a folder. Nothing is overwritten."
    fields = [field("file", "File", "file"), field("how", "What to do", "choice", options=[["move", "Move it"], ["copy", "Copy it"]], default="move"),
              field("folder", "Into this folder", "folder"), field("sub", "In a folder inside it", "text", need=False, help_="Made when it isn't there yet."),
              field("name", "New name", "text", need=False, help_="Empty: it keeps its name.")]
    gives = {"file": "the file", "name": "its name", "folder": "its folder"}

    def prepare(self, c):
        src = Path(c.text("file", "There's no file to move."))
        if not src.is_absolute() or not src.is_file():
            raise StepError(f"{src.name or 'The file'} isn't there any more.")
        root, sub = place(c.text("folder")), c.text("sub").strip()
        name = c.text("name").strip() or src.name
        if src.suffix and not name.lower().endswith(src.suffix.lower()):
            name += src.suffix
        dst = inside(root, sub, name) if sub else inside(root, name)
        copy = c.set.get("how") == "copy"
        if not copy and os.path.realpath(dst) == os.path.realpath(src):
            return {"from": str(src), "to": str(dst), "copy": False, "there": True, "mark": mark(src)}
        if copy or os.path.lexists(dst):
            if os.path.lexists(dst):
                dst = free(dst)
        return {"from": str(src), "to": str(dst), "sub": bool(sub), "root": str(root), "copy": copy, "there": False, "mark": mark(src)}

    def says(self, i):
        a, b = Path(i["from"]), Path(i["to"])
        return f"{'Copy' if i['copy'] else 'Move'} {a.name} into {near(b.parent)}" + (f" as {b.name}" if a.name != b.name else "")

    def _done(self, i) -> Done:
        src, dst = Path(i["from"]), Path(i["to"])
        ok = is_same(dst, i["mark"]) and (i["copy"] or i["there"] or not os.path.lexists(src))
        return Done({"file": str(dst), "name": dst.name, "folder": str(dst.parent)}, said=[Said(ok, "It's there, complete" if ok else "It isn't there as it should be")])

    def run(self, c, i):
        src, dst = Path(i["from"]), Path(i["to"])
        if i["there"]:
            return self._done(i)
        part = _part(dst)
        try:
            if i["sub"]:
                place(str(dst.parent), make=True)
                inside(Path(i["root"]), dst.parent.name, dst.name)          # (a link could have been put there)
            c.made(str(dst))
            if not i["copy"] and os.stat(src).st_dev == os.stat(dst.parent).st_dev:
                c.point("before")
                put(src, dst)
            else:
                if shutil.disk_usage(dst.parent).free < i["mark"]["size"] + (1 << 20):
                    raise Again("There isn't enough room on that disk. Make some, then try again.")
                c.point("before")
                shutil.copy2(src, part)
                with open(part, "rb+") as f:
                    os.fsync(f.fileno())
                c.point("copied")
                if not is_same(part, i["mark"]):
                    _gone(part)
                    raise Again(f"{src.name} changed while Tlav copied it. Try again.")
                put(part, dst)
                c.point("named")
                if not i["copy"]:
                    src.unlink()
        except OSError as e:
            _gone(part)
            raise _words(e, src) from None
        return self._done(i)

    def recover(self, c, i):
        src, dst, part = Path(i["from"]), Path(i["to"]), _part(Path(i["to"]))
        if i["there"]:
            return self._done(i)
        _gone(part)
        if is_same(dst, i["mark"]):
            if not i["copy"] and is_same(src, i["mark"]):           # copied and named, the old one not yet taken away
                src.unlink()
            return self._done(i)
        if is_same(src, i["mark"]):
            return None if not os.path.lexists(dst) else self._again()
        raise Asks("unsure", f"Tlav was cut off while it moved {src.name}, and can't find it where it should be. What now?", [("again", "Try again"), ("skip", "Skip it"), ("stop", "Stop this run")])

    def _again(self):
        raise Asks("unsure", "Tlav was cut off, and another file has that name now. What now?", [("again", "Use a free name"), ("skip", "Skip it"), ("stop", "Stop this run")])


# ------------------------------------------------------------------ writing at the end of a file

def add_plan(p: Path, data: bytes) -> dict:
    return {"file": str(p), "size": p.stat().st_size if p.exists() else -1, "len": len(data), "hash": hashlib.sha256(data).hexdigest()}


def add_look(i: dict, data: bytes) -> str:
    """After a stop: "none", "all" or "part" of it is in the file, or "other" (someone else wrote there too)."""
    p = Path(i["file"])
    have, was = (p.stat().st_size if p.exists() else -1), max(0, i["size"])
    if have == i["size"] or (have <= 0 and i["size"] < 0):
        return "none"
    if have < was:
        return "other"
    with open(p, "rb") as f:
        f.seek(was)
        tail = f.read(len(data) + 1)
    if tail[:len(data)] == data:
        return "all"
    return "part" if len(tail) < len(data) and data.startswith(tail) else "other"


def add(c: Ctx, i: dict, data: bytes) -> None:
    p = Path(i["file"])
    try:
        have = p.stat().st_size if p.exists() else -1
        if have != i["size"]:
            raise Again(f"{p.name} was changed by another program just now. Try again.")
        c.point("before")
        with open(p, "ab") as f:
            c.point("open")
            f.write(data[:len(data) // 2])
            f.flush()
            c.point("half")
            f.write(data[len(data) // 2:])
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        try:                                          # a disk that got full in the middle: the file is as it was
            if p.exists() and i["size"] >= 0 and p.stat().st_size > i["size"] and add_look(i, data) == "part":
                os.truncate(p, i["size"])
        except OSError:
            pass
        raise _words(e, p) from None


def add_recover(i: dict, data: bytes) -> bool:
    """True: it's in there. False: it isn't, write it."""
    got = add_look(i, data)
    if got == "part":
        os.truncate(i["file"], max(0, i["size"]))
        got = "none"
        if i["size"] < 0:
            Path(i["file"]).unlink()
    if got == "other":
        raise Asks("unsure", f"Tlav was cut off while it wrote into {Path(i['file']).name}, and the file changed since. Please look: is it in there?",
                   [("done", "Yes, it's there"), ("again", "No, add it"), ("stop", "Stop this run")],
                   {"file": i["file"], "name": Path(i["file"]).name, "number": ""})
    return got == "all"


class WriteFile(Kind):
    id, group, name, icon, acts = "write", "Files", "Write a text file", "pen", True
    about = "Writes text into a new file, or at the end of one."
    fields = [field("folder", "Folder", "folder"), field("name", "File name", "text", help_="For example: notes.txt"),
              field("how", "What to do", "choice", options=[["new", "A new file each time"], ["add", "Add to the end"]], default="new"), field("text", "Text", "long")]
    gives = {"file": "the file", "name": "its name"}

    def _data(self, c) -> bytes:
        s = c.text("text", "There's no text to write.")
        return (s if c.set.get("how") != "add" or s.endswith("\n") else s + "\n").encode("utf-8", "replace")

    def prepare(self, c):
        name = file_name(c.text("name", "The file has no name."))
        p = inside(place(c.text("folder")), name if "." in name else name + ".txt")
        data = self._data(c)
        if c.set.get("how") == "add":
            if os.path.lexists(p) and not p.is_file():
                raise StepError(f"{p.name} isn't a file.")
            return dict(add_plan(p, data), add=True)
        return {"file": str(free(p)), "add": False, "hash": hashlib.sha256(data).hexdigest(), "size": len(data)}

    def says(self, i):
        p = Path(i["file"])
        return f"Add this to {p.name} in {near(p.parent)}" if i["add"] else f"Write {p.name} into {near(p.parent)}"

    def _done(self, i, data) -> Done:
        p = Path(i["file"])
        ok = add_look(i, data) == "all" if i["add"] else is_same(p, i)
        return Done({"file": str(p), "name": p.name, "_show": {"text": data[:600].decode("utf-8", "ignore")}}, said=[Said(ok, "The text is in the file" if ok else "The text isn't in the file")])

    def run(self, c, i):
        data, p = self._data(c), Path(i["file"])
        c.made(str(p))
        if i["add"]:
            add(c, i, data)
            return self._done(i, data)
        part = _part(p)
        try:
            with open(part, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            c.point("copied")
            put(part, p)
        except OSError as e:
            _gone(part)
            raise _words(e, p) from None
        return self._done(i, data)

    def recover(self, c, i):
        data, p = self._data(c), Path(i["file"])
        if i["add"]:
            return self._done(i, data) if add_recover(i, data) else None
        _gone(_part(p))
        if is_same(p, i):
            return self._done(i, data)
        if os.path.lexists(p):
            i["file"] = str(free(p))
        return None


# ------------------------------------------------------------------ tables (CSV)

def cell(v: Any) -> str:
    """A value as a table cell. Excel runs a cell that starts with = + - @ as a formula: text from a bill or a web page
    must never get that chance."""
    s = " ".join(values.as_text(v).replace("\x00", "").split("\n")).strip()
    return "'" + s if s[:1] in "=+-@\t\r" and s and not values.numbers(s) else s


def look_at(p: Path) -> dict:
    """How a table is written: its columns, what stands between them, and its encoding."""
    with open(p, "rb") as f:
        head = f.read(1 << 20)
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4))
        tail = f.read()
    code = "utf-16-le" if head[:2] == b"\xff\xfe" else "utf-16-be" if head[:2] == b"\xfe\xff" else "utf-8"
    if code == "utf-8":
        try:
            head[:len(head) if len(head) < 1 << 20 else head.rfind(b"\n") + 1].decode("utf-8")
        except UnicodeDecodeError:
            code = "cp1252"
    text = head.decode(code, "replace").lstrip("\ufeff")
    first = next((x for x in text.splitlines() if x.strip()), "")
    sep = max(";,\t|", key=lambda s: (len(next(csv.reader([first], delimiter=s), [])), s == ","))
    if first.lower().startswith("sep=") and len(first) == 5:
        sep, first = first[4], (text.splitlines() + ["", ""])[1]
    rows = csv.reader(io.StringIO(text[text.find(first):] if first else ""), delimiter=sep)
    end = "\r\n" if "\r\n" in text else "\n"
    return {"code": code, "sep": sep, "columns": [x.strip() for x in next(rows, [])], "end": end, "ends": not tail or tail.decode(code, "replace")[-1:] in ("\n", "\r")}


def rows_of(p: Path, most: int = ROWS) -> tuple:
    how = look_at(p)
    with open(p, encoding="utf-8-sig" if how["code"] == "utf-8" else "utf-16" if how["code"].startswith("utf-16") else how["code"], errors="replace", newline="") as f:
        rd = csv.reader(f, delimiter=how["sep"])
        rows, cols = [], None
        for r in rd:
            if cols is None:
                if r and any(x.strip() for x in r) and not (len(r) <= 2 and r[0].lower().startswith("sep=")):
                    cols = [x.strip() or f"column {k + 1}" for k, x in enumerate(r)]
            elif any(x.strip() for x in r):
                rows.append({k: (r[n] if n < len(r) else "") for n, k in enumerate(cols)})
                if len(rows) > most:
                    raise StepError(f"{p.name} has more than {most} rows.")
    return cols or [], rows


class AddRow(Kind):
    id, group, name, icon, acts = "row", "Files", "Add to a table", "table", True
    makes = "table"
    about = "Adds one row to a table (CSV: opens in Excel, Numbers and LibreOffice)."
    fields = [field("table", "Table", "table", help_="A .csv file. It's made when it isn't there yet."), field("columns", "What goes into which column", "columns")]
    gives = {"file": "the table", "number": "the row's number"}

    def problem(self, s):
        cols = s.get("columns")
        if cols and (not isinstance(cols, list) or any(not isinstance(c, dict) or not str(c.get("name") or "").strip() for c in cols)):
            return "A column has no name."
        if cols and len({str(c["name"]).strip().casefold() for c in cols}) < len(cols):
            return "Two columns have the same name."
        return super().problem(s)

    def _data(self, i) -> bytes:
        buf = io.StringIO()
        w = csv.writer(buf, delimiter=i["sep"], lineterminator=i["end"])
        if i["head"]:
            w.writerow(i["head"])
        w.writerow(i["row"])
        return (b"\xef\xbb\xbf" if i["size"] <= 0 else b"") + ((i["end"] if i["glue"] else "") + buf.getvalue()).encode(i["code"], "replace")

    def prepare(self, c):
        t = Path(c.text("table")).expanduser()
        p = inside(place(str(t.parent)), t.name if t.suffix else t.name + ".csv")
        given = {str(x["name"]).strip(): cell(x.get("value")) for x in c.set.get("columns") or []}
        if not any(given.values()):
            raise StepError("Every value for this row is empty.")
        i = {"file": str(p), "sep": ",", "code": "utf-8", "end": "\r\n", "head": list(given), "row": list(given.values()), "glue": False, "size": -1}
        if p.exists() and p.stat().st_size > 3:
            if not p.is_file() or p.suffix.lower() in (".xlsx", ".xls", ".ods"):
                raise StepError(f"Tlav can only add rows to a .csv table. {p.name} isn't one: save it as CSV first.")
            how = look_at(p)
            low = {x.casefold(): n for n, x in enumerate(how["columns"])}
            missing = [k for k in given if k.casefold() not in low]
            if missing:
                raise StepError(f"{p.name} has no column \u201c{missing[0]}\u201d. It has: {', '.join(how['columns'][:8])}.")
            row = [""] * len(how["columns"])
            for k, v in given.items():
                row[low[k.casefold()]] = v
            i.update(sep=how["sep"], code=how["code"], end=how["end"], head=[], row=row, glue=not how["ends"], size=p.stat().st_size)
        elif p.exists():
            i["size"] = p.stat().st_size
        data = self._data(i)
        return dict(i, len=len(data), hash=hashlib.sha256(data).hexdigest())

    def says(self, i):
        return f"Add a row to {Path(i['file']).name}: {', '.join(x for x in i['row'] if x)}"

    def _done(self, i) -> Done:
        p = Path(i["file"])
        try:
            _cols, rows = rows_of(p, 1 << 40)
            want = [x.strip() for x in i["row"]]
            ok = bool(rows) and add_look(i, self._data(i)) == "all" and any([str(x).strip() for x in r.values()] == want for r in rows[-20:])
        except (OSError, csv.Error, StepError):
            ok, rows = False, []
        return Done({"file": str(p), "number": len(rows), "_show": {"rows": rows[-3:]}}, said=[Said(ok, "The row is there" if ok else "The row isn't in the table")])

    def run(self, c, i):
        c.made(i["file"])
        add(c, i, self._data(i))
        return self._done(i)

    def recover(self, c, i):
        return self._done(i) if add_recover(i, self._data(i)) else None


class ReadTable(Kind):
    id, group, name, icon = "table", "Files", "Read a table", "table"
    makes = "table"
    about = "Reads the rows of a table (CSV), for \u201cFor each one\u201d or the AI."
    fields = [field("table", "Table", "file", help_="A .csv file, or a file from an earlier step.")]
    gives = {"rows": "the rows", "count": "how many", "columns": "the columns"}

    def run(self, c, intent):
        p = Path(c.text("table", "There's no table to read.")).expanduser()
        if not p.is_absolute() or not p.is_file():
            raise StepError(f"{p.name or 'The table'} isn't there.")
        if p.suffix.lower() not in (".csv", ".tsv", ".txt"):
            raise StepError(f"Tlav reads tables saved as CSV. Save {p.name} as CSV first.")
        try:
            cols, rows = rows_of(p)
        except (OSError, csv.Error) as e:
            raise _words(e, p) if isinstance(e, OSError) else StepError(f"{p.name} can't be read as a table.") from None
        return Done({"rows": rows, "count": len(rows), "columns": cols}, said=[Said(bool(cols), f"It has {len(rows)} row{'' if len(rows) == 1 else 's'}" if cols else "The table is empty")])


# ------------------------------------------------------------------ deciding

class If(Kind):
    id, group, name, icon = "if", "Decide", "If", "fork"
    about = "Goes one way or the other."
    fields = [field("a", "Look at", "value"), field("how", "Is it so that it", "choice", options=[[k, v] for k, v in values.HOWS.items()], default="is"),
              field("b", "This", "text", need=False)]
    gives = {"answer": "yes or no"}

    def ways(self, s):
        return [{"id": "yes", "name": "yes"}, {"id": "no", "name": "no"}]

    def problem(self, s):
        return super().problem(s) or ("\u201cThis\u201d is still empty." if s.get("how") not in ("empty", "full", None) and s.get("b") in (None, "", []) else None)

    def run(self, c, intent):
        try:
            yes = values.compare(c.set.get("a"), c.set.get("how") or "is", c.set.get("b"))
        except values.Unclear as e:
            raise Asks("way", f"{e} So: is it so that it {values.HOWS[c.set['how']]} {c.text('b')}?", [("yes", "Yes"), ("no", "No"), ("stop", "Stop this run")]) from None
        except ValueError as e:
            raise StepError(str(e)) from None
        how = {"over": "numbers", "under": "numbers", "before": "dates", "after": "dates"}.get(c.set.get("how"), "")
        return Done({"answer": "yes" if yes else "no", "_show": {"a": values.as_text(c.set.get("a"))[:200], "b": c.text("b")[:80], "how": how}}, ["yes" if yes else "no"], [Said(True, f"Compared as {how}" if how else "Compared")])


class Ways(Kind):
    id, group, name, icon = "ways", "Decide", "Several ways", "fork"
    about = "One way for each word, and one for everything else."
    fields = [field("a", "Look at", "value"), field("words", "The ways", "words")]
    gives = {"answer": "the way it went"}

    def ways(self, s):
        return [{"id": str(w), "name": str(w)} for w in s.get("words") or [] if str(w).strip()] + [{"id": "*", "name": "anything else"}]

    def problem(self, s):
        w = [values.plain(x) for x in s.get("words") or []]
        return super().problem(s) or ("Two ways have the same word." if len(set(w)) < len(w) else "A way has no word." if "" in w or "*" in w else None)

    def run(self, c, intent):
        a = values.plain(c.set.get("a"))
        way = next((str(w) for w in c.set["words"] if values.plain(w) == a), "*")
        return Done({"answer": way if way != "*" else values.as_text(c.set.get("a"))}, [way], [Said(True, "One of the words" if way != "*" else "None of the words")])


class Each(Kind):
    """The engine walks through the items; this gives them."""
    id, group, name, icon = "each", "Decide", "For each one", "each"
    about = "Does the next steps once for every row or line."
    fields = [field("list", "The list", "value", help_="Rows of a table, or a text with one per line."), field("most", "At most", "number", need=False, default=100)]
    gives = {"item": "this one", "number": "its number", "count": "how many"}

    def ways(self, s):
        return [{"id": "each", "name": "each one"}, {"id": "after", "name": "afterwards"}]

    def run(self, c, intent):
        v = c.set.get("list")
        items = v if isinstance(v, list) else [x.strip() for x in values.as_text(v).splitlines() if x.strip()]
        most = int(min(1000, max(1, values.number(c.set.get("most")) or 100)))
        if len(items) > most:
            raise Asks("many", f"There are {len(items)}, and this step does {most} at most. Do the first {most}?", [("use", f"Yes, the first {most}"), ("stop", "Stop this run")],
                       {"items": items[:most], "count": most})
        return Done({"items": items, "count": len(items)}, ["each", "after"], [Said(True, f"{len(items)} to do" if items else "Nothing to do")])


class Wait(Kind):
    id, group, name, icon = "wait", "Decide", "Wait", "clock"
    about = "Waits, then goes on. The computer may be off in between."
    fields = [field("n", "How long", "number", default=10), field("unit", "In", "choice", options=[["minutes", "minutes"], ["hours", "hours"], ["days", "days"]], default="minutes")]

    def run(self, c, intent):
        n = values.number(c.set.get("n"))
        if n is None or not 0 < n <= 10000:
            raise StepError("How long to wait must be a number above 0.")
        when = c.began + float(n) * {"minutes": 60, "hours": 3600, "days": 86400}[c.set.get("unit") or "minutes"]
        if c.now() < when:
            raise Until(when)
        return Done(said=[Said(True, "Waited")])


class AskMe(Kind):
    id, group, name, icon = "ask", "Messages", "Ask me first", "ask"
    about = "Waits for your yes or no, here or on Telegram."
    fields = [field("text", "Question", "long"), field("to", "Ask me on Telegram too", "telegram", need=False)]
    gives = {"answer": "your answer"}

    def ways(self, s):
        return [{"id": "yes", "name": "yes"}, {"id": "no", "name": "no"}]

    def run(self, c, intent):
        raise Asks("ask", c.text("text", "The question is empty."), [("yes", "Yes"), ("no", "No")])


class Stop(Kind):
    id, group, name, icon = "stop", "Decide", "Stop", "hand"
    about = "Ends the run here."
    fields = [field("text", "Note", "text", need=False)]

    def ways(self, s):
        return []

    def run(self, c, intent):
        return Done({}, [], [Said(True, "Stopped here, as planned")], c.text("text"), end=True)


KINDS: Dict[str, Kind] = {k.id: k() for k in (Button, NewFile, MoveFile, WriteFile, AddRow, ReadTable, If, Ways, Each, Wait, AskMe, Stop)}

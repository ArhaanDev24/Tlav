"""Skills: a short text that tells the model how to do one kind of work well, used by its name in the chat:
`/writing make this email friendlier: ...`.

A skill is one Markdown file in the SKILL.md format other AI tools use too: a few lines between --- at the top
(name, description), then the instructions. Some come with Tlav (tlav/data/skills); a person's own are in
~/.tlav/skills, written by them or added from a file or a link. A skill goes along only with the message it was
typed for, so every other chat stays exactly as it was. Tlav only ever reads text: a skill can't run
anything, and programs that came with it are left out (Tlav says so).
"""
import io
import json
import os
import re
import zipfile
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import quote, unquote, urlsplit

from . import config

BUILT_IN = Path(__file__).parent / "data" / "skills"
MAX_CHARS = 60_000
SHARE = 0.25              # of the model's memory a skill may take: the rest is for the question and the answer
NAME = re.compile(r"[a-z][a-z0-9-]{1,29}")
# what both chats already understand after a "/" (tests compare this with their lists)
TAKEN = frozenset("""search read file new retry copy save load list export models think thoughts system temp context
compact undo stats web help stop exit quit q bye h reset clear again thought temperature open ls attach image picture
url google model ctx chats history skill skills etc usr home var tmp""".split())


class SkillError(RuntimeError):
    """Why a skill can't be used or added, in plain words."""


def folder() -> Path:
    return config.home() / "skills"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:30].strip("-")


def _unquoted(v: str) -> str:
    """A value from the lines at the top, without its quotation marks: "He said \\"hi\\"" is He said "hi"."""
    if len(v) > 1 and v[0] == v[-1] == '"':
        try:
            return str(json.loads(v))
        except ValueError:
            return v[1:-1]
    return v[1:-1].replace("''", "'") if len(v) > 1 and v[0] == v[-1] == "'" else v


def parse(text: str, name: str = "") -> Dict:
    """{name, description, example, text} from a SKILL.md. Without the lines at the top, `name` is used and the
    first line describes it."""
    text = text.replace("\r\n", "\n").replace("\ufeff", "").strip()
    head: Dict[str, str] = {}
    m = re.match(r"---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", text, re.S)
    if m:
        text, key = text[m.end():].strip(), ""
        for ln in m.group(1).split("\n"):
            k = re.match(r"([A-Za-z_-]+):[ \t]*(.*)$", ln)
            if k:
                key, val = k.group(1).lower(), k.group(2).strip()
                head[key] = "" if val in (">", "|", ">-", "|-", ">+", "|+") else val
            elif key and ln.strip():                 # a description written over several lines
                head[key] = (head[key] + " " + ln.strip()).strip()
        head = {k: _unquoted(v) for k, v in head.items()}
    if not text:
        raise SkillError("That skill has no instructions in it.")
    if len(text) > MAX_CHARS:
        raise SkillError(f"That skill is too long ({len(text):,} characters; the most is {MAX_CHARS:,}).")
    if "\0" in text or sum(c == "\ufffd" for c in text) > 3:
        raise SkillError("That isn't a text file, so it can't be a skill.")
    first = re.sub(r"^[#>*\-\s]+", "", text.split("\n", 1)[0]).strip()
    about = " ".join((head.get("description") or first).split())
    return {"name": slug(head.get("name") or name), "description": about[:300], "example": head.get("example", "")[:200],
            "text": text}


def _read(path: Path, own: bool) -> Optional[Dict]:
    try:
        s = parse(path.read_text(encoding="utf-8", errors="replace"), path.parent.name if own else path.stem)
    except (OSError, SkillError):
        return None
    if own:
        s["name"] = path.parent.name                  # the folder is the name: one never hides another
    return dict(s, own=own) if NAME.fullmatch(s["name"]) else None


def all_skills() -> List[Dict]:
    """Tlav's own first, then the person's, by name."""
    order = ["tlav", "writing", "code", "summarise"]
    ours = [s for s in (_read(p, False) for p in sorted(BUILT_IN.glob("*.md"))) if s]
    ours.sort(key=lambda s: order.index(s["name"]) if s["name"] in order else 99)
    names = {s["name"] for s in ours} | TAKEN
    own = [s for s in (_read(p, True) for p in sorted(folder().glob("*/SKILL.md"))) if s]
    return ours + [s for s in own if s["name"] not in names]


def get(name: str) -> Optional[Dict]:
    return next((s for s in all_skills() if s["name"] == name.lower().strip().lstrip("/")), None)


def check_name(name: str, new: bool = True) -> str:
    """The name as it will be typed, or a SkillError that says what to change."""
    n = slug(name)
    if not NAME.fullmatch(n):
        raise SkillError("A skill needs a short name of letters and numbers, like  recipes  or  meeting-notes.")
    if n in TAKEN:
        raise SkillError(f"/{n} is already a command of the chat. Pick another name.")
    if (BUILT_IN / (n + ".md")).exists():
        raise SkillError(f"/{n} is a skill that comes with Tlav. Pick another name.")
    if new and (folder() / n).exists():
        raise SkillError(f"You already have a skill called {n}. Remove it first (tlav skills remove {n}), or pick another name.")
    return n


def save(name: str, description: str, text: str, replace: bool = False) -> Dict:
    """Keep a skill of the person's own."""
    n = check_name(name, new=not replace)
    s = parse(f"---\nname: {n}\ndescription: {json.dumps(' '.join(description.split()), ensure_ascii=False)}\n---\n{text}" if description.strip() else text, n)
    d = folder() / n
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{os.getpid()}.tmp"
    tmp.write_text(f"---\nname: {n}\ndescription: {json.dumps(s['description'], ensure_ascii=False)}\n---\n\n{s['text']}\n", encoding="utf-8")
    os.replace(tmp, d / "SKILL.md")
    return dict(s, name=n, own=True)


def remove(name: str) -> bool:
    n = slug(name)
    d = folder() / n
    if not n or not (d / "SKILL.md").is_file():
        return False
    (d / "SKILL.md").unlink()
    try:
        d.rmdir()                       # (something of the person's own in there stays)
    except OSError:
        pass
    return True


# ------------------------------------------------------------------ from a file, a package or a link

class Several(SkillError):
    """More than one skill in there: `names` says which ones, to pick from."""

    def __init__(self, names: List[str]):
        super().__init__(f"There are {len(names)} skills in there: " + ", ".join(names[:40]) + ("..." if len(names) > 40 else ""))
        self.names = names


MAX_PACK = 8 * 1024 * 1024
MAX_REPO = 40 * 1024 * 1024
MAX_FILES = 20_000
EXTRA = 8                 # texts of its own a skill may bring (what SKILL.md mentions, like references/style.md)


def _base(path: str) -> str:
    return path.rsplit("/", 1)[0] + "/" if "/" in path else ""


def _with_texts(text: str, read: Callable[[str], Optional[str]]) -> str:
    """SKILL.md, and after it the text files it mentions (`read` gives one by its name, or None). What a small
    model has no room for falls off the end, so the skill itself always comes first."""
    out, seen = text.rstrip(), set()
    for m in re.finditer(r"(?<![\w/:.])(?:\./)?((?:[\w-]+/)*[\w-]+\.(?:md|txt))\b", text, re.I):
        name = m.group(1)
        if name.lower() in seen or re.search(r"skill\.md$|licen[sc]e", name, re.I) or len(seen) >= EXTRA:
            continue
        seen.add(name.lower())
        more = (read(name) or "").strip()
        if more and "\0" not in more and len(out) + len(more) < MAX_CHARS - 200:
            out += f"\n\n## From {name}\n\n{more}"
    return out


def _pick(paths: List[str], pick: str) -> str:
    """The SKILL.md meant, out of all of them in a package or a repository."""
    names = {(slug(_base(p).rstrip("/").rsplit("/", 1)[-1]) or "skill"): p for p in sorted(paths, key=len, reverse=True)}
    if not names:
        raise SkillError("There's no SKILL.md in there, so it isn't a skill.")
    if pick and slug(pick) in names:
        return names[slug(pick)]
    if len(names) > 1:
        raise Several(sorted(names))
    return next(iter(names.values()))


def from_package(data: bytes, name: str = "", pick: str = "", inside: str = "") -> Dict:
    """A skill out of a .zip or .skill package (inside: only that folder of it, below its top one). Read in memory:
    nothing is unpacked onto the disk."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {i.filename: i for i in z.infolist()[:MAX_FILES] if not i.is_dir() and "__MACOSX" not in i.filename}

            def read(path: str) -> Optional[str]:
                i = files.get(path)
                if not i or i.file_size > MAX_CHARS * 4:
                    return None
                with z.open(i) as f:                  # (the size a package claims isn't trusted)
                    return f.read(MAX_CHARS * 4).decode("utf-8", "replace")
            path = _pick([n for n in files if n.rsplit("/", 1)[-1].lower() == "skill.md" and (not inside or n.split("/", 1)[-1].startswith(inside))], pick)
            text = read(path)
            if text is None:
                raise SkillError("The SKILL.md in there is too big.")
            return parse(_with_texts(text, lambda n: read(_base(path) + n)), _base(path).rstrip("/").rsplit("/", 1)[-1] or name)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError, zlib.error, ValueError) as e:
        if isinstance(e, SkillError):
            raise
        raise SkillError("That package can't be opened. It may be damaged or have a password.") from None


def from_bytes(data: bytes, filename: str, pick: str = "") -> Dict:
    """A skill from an uploaded file: a SKILL.md, any text, or a .zip / .skill package."""
    stem = re.sub(r"\.\w+$", "", filename)
    if len(data) > MAX_PACK:
        raise SkillError("That file is too big to be a skill (over 8 MB).")
    if data[:2] == b"PK":
        return from_package(data, stem, pick)
    if len(data) > MAX_CHARS * 4:
        raise SkillError("That file is too big to be a skill.")
    return parse(data.decode("utf-8", "replace"), "" if stem.lower() == "skill" else stem)


def _github(url: str) -> Optional[tuple]:
    """(owner/repo, branch, path) for a link to GitHub, else None."""
    u = urlsplit(url)
    parts = [unquote(p) for p in u.path.split("/") if p]
    host = (u.hostname or "").lower()
    if host == "raw.githubusercontent.com" and len(parts) > 3:
        return "/".join(parts[:2]), parts[2], "/".join(parts[3:])
    if host not in ("github.com", "www.github.com") or len(parts) < 2:
        return None
    repo = re.sub(r"\.git$", "", "/".join(parts[:2]))
    if len(parts) > 3 and parts[2] in ("blob", "raw", "tree"):
        return repo, parts[3], "/".join(parts[4:])
    if len(parts) == 4 and parts[2] == "tree":
        return repo, parts[3], ""
    return (repo, "HEAD", "") if len(parts) == 2 or parts[2] == "tree" else None


def _text(url: str) -> str:
    from . import online
    return online.fetch(url, accept="text/plain,text/markdown,*/*;q=0.5", max_time=25)["data"].decode("utf-8", "replace")


def _file(url: str, most: int = MAX_PACK) -> bytes:
    from . import online
    got = online.fetch(url, accept="text/plain,text/markdown,application/zip,*/*;q=0.5", max_time=90, most=most)
    if got.get("cut"):
        raise SkillError(f"That is too big (over {most // 1024 ** 2} MB). Use the link to the skill's own folder or file.")
    return got["data"]


def from_link(link: str, pick: str = "") -> Dict:
    """A skill from a link: a SKILL.md, a package, or GitHub's page of a file, a folder or a whole repository."""
    from . import online
    url = link.strip() if "://" in link else "https://" + link.strip()
    hub = _github(url)
    if not hub:
        data = _file(url)
        last = unquote(urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1])
        if re.match(rb"\s*<(!doctype|html)", data[:300], re.I):
            raise SkillError("That link is a web page, not a skill. Use the link to the SKILL.md file or the .zip itself.")
        s = from_bytes(data, last, pick)
        if not s["name"]:
            s["name"] = slug((urlsplit(url).path.rstrip("/").split("/") + [""])[-3 if last else -2])
        return dict(s, source=url)
    repo, branch, path = hub
    raw = lambda p: f"https://raw.githubusercontent.com/{repo}/{quote(branch)}/{quote(p)}"      # noqa: E731
    if re.search(r"\.(zip|skill)$", path, re.I):
        return dict(from_bytes(_file(raw(path)), path.rsplit("/", 1)[-1], pick), source=raw(path))
    if not re.search(r"\.(md|txt|markdown)$", path, re.I):          # a folder or the repository: which skills are in it?
        folder_ = path.strip("/") + "/" if path.strip("/") else ""
        try:
            text = _text(raw(folder_ + "SKILL.md"))
            path = folder_ + "SKILL.md"
        except online.OnlineError:
            try:
                tree = json.loads(_text(f"https://api.github.com/repos/{repo}/git/trees/{quote(branch)}?recursive=1"))
            except (online.OnlineError, ValueError):       # (GitHub lists only so many an hour): the whole repository, as a .zip
                s = from_package(_file(f"https://codeload.github.com/{repo}/zip/{quote(branch)}", MAX_REPO), repo.split("/")[1], pick, folder_)
                return dict(s, source=url)
            path = _pick([t["path"] for t in tree.get("tree") or [] if t.get("type") == "blob" and t["path"].startswith(folder_)
                          and t["path"].rsplit("/", 1)[-1].lower() == "skill.md"], pick)
            text = _text(raw(path))
    else:
        text = _text(raw(path))

    def read(name: str) -> Optional[str]:
        try:
            return _text(raw(_base(path) + name))
        except online.OnlineError:
            return None
    file = path.rsplit("/", 1)[-1]
    name = re.sub(r"\.\w+$", "", file) if file.lower() != "skill.md" else _base(path).rstrip("/").rsplit("/", 1)[-1] or repo.split("/")[1]
    return dict(parse(_with_texts(text, read), name), source=f"https://github.com/{repo}/blob/{branch}/{path}")


def fetch(source: str, pick: str = "") -> Dict:
    """A skill from a file, a folder, a package or a link, to look at before it's added: {name, description, text,
    source}. Several (a SkillError) when there is more than one: ask again with `pick`."""
    source = source.strip().strip("\"'")
    if not source:
        raise SkillError("Which skill?  Give a file, a .zip, or a link to one.")
    p = Path(source).expanduser()
    try:
        if p.is_dir():
            paths = [f.relative_to(p).as_posix() for f in p.rglob("*") if f.name.lower() == "skill.md" and f.is_file()]
            main = p / _pick(paths, pick)

            def read(name: str) -> Optional[str]:
                f = main.parent / name
                return f.read_text(encoding="utf-8", errors="replace") if f.is_file() and f.stat().st_size < MAX_CHARS * 4 else None
            return dict(parse(_with_texts(read(main.name) or "", read), main.resolve().parent.name), source=str(main))
        if p.is_file():
            if p.name.lower() == "skill.md":
                return fetch(str(p.resolve().parent))
            if p.stat().st_size > MAX_PACK:
                raise SkillError("That file is too big to be a skill (over 8 MB).")
            return dict(from_bytes(p.read_bytes(), p.name, pick), source=str(p))
    except OSError as e:
        raise SkillError(f"{source} can't be read ({e.strerror or e}).") from None
    if not is_link(source):
        raise SkillError(f"There's no file at {source}, and it isn't a link.")
    return from_link(source, pick)


def is_link(text: str) -> bool:
    return bool(re.match(r"https?://|(?:www\.)?[\w-]+(?:\.[\w-]+)+/", text.strip(), re.I))


def needs_more(text: str) -> bool:
    """Does it lean on programs that came with it? Tlav uses its texts only."""
    return bool(re.search(r"\b(?:scripts?|assets)/[\w.-]+|[\w-]+\.(?:py|sh|js|ts|rb|ps1)\b", text))


# ------------------------------------------------------------------ in a message

def fit(text: str, max_tokens: int, chars_per_token: float = 3.5) -> tuple:
    """(the skill's text, how much of it is left out 0-1): whole when it fits the room, else its beginning, cut
    between paragraphs (a skill says what matters most first)."""
    room = max(200, int(max_tokens * chars_per_token))
    if len(text) <= room:
        return text, 0.0
    cut = text.rfind("\n\n", room // 2, room)
    cut = cut if cut > 0 else text.rfind("\n", room // 2, room)
    kept = text[:cut if cut > 0 else room].rstrip()
    return kept, 1 - len(kept) / len(text)


def wrap(skill_text: str, question: str) -> str:
    """The message as the model gets it: how to work first, then what to work on (small models follow what
    stands close to the question best). Nothing typed: it's about the conversation so far."""
    return f"{skill_text}\n\n---\n\n{question.strip() or 'Do this for our conversation so far.'}"

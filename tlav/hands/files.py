"""Finding, moving, renaming and making files directly (no clicking), only inside the person's own folders.

The AI sees short names ("Downloads/ticket.pdf"), whatever the folder is really called or wherever it is (OneDrive,
another language, another disk). Deleting means the system's own bin. Everything can be undone.
"""
import ctypes
import filecmp
import difflib
import fnmatch
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NAMES = ("Desktop", "Documents", "Downloads", "Music", "Pictures", "Videos")
TEXT = (".txt", ".md", ".csv", ".log", ".tsv", ".json", ".ini", ".srt")
SHOW, LOOK_TIME, LOOK_MAX = 80, 6.0, 60_000


class FileError(Exception):
    """Why something couldn't be done, in words for the AI and the person."""


# ------------------------------------------------------------------ the person's folders

def _windows_folders() -> Dict[str, Path]:
    ids = {"Desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641", "Documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
           "Downloads": "374DE290-123F-4565-9164-39C4925E467B", "Music": "4BD8D571-6D19-48D3-BE97-422220080E43",
           "Pictures": "33E28130-4E1E-4676-835A-98395C3BC3BB", "Videos": "18989B1D-99B5-455B-841C-AB7C74E4DDFC"}
    import uuid
    out = {}
    shell, ole = ctypes.windll.shell32, ctypes.windll.ole32
    shell.SHGetKnownFolderPath.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    for name, guid in ids.items():
        got = ctypes.c_wchar_p()
        if shell.SHGetKnownFolderPath(uuid.UUID(guid).bytes_le, 0, None, ctypes.byref(got)) == 0 and got.value:
            out[name] = Path(got.value)
            ole.CoTaskMemFree(ctypes.cast(got, ctypes.c_void_p))
    return out


def _linux_folders() -> Dict[str, Path]:
    out = {}
    keys = {"DESKTOP": "Desktop", "DOCUMENTS": "Documents", "DOWNLOAD": "Downloads", "MUSIC": "Music", "PICTURES": "Pictures", "VIDEOS": "Videos"}
    f = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "user-dirs.dirs"
    try:
        for k, v in re.findall(r'^XDG_(\w+)_DIR="(.*)"', f.read_text(encoding="utf-8", errors="replace"), re.M):
            p = Path(v.replace("$HOME", str(Path.home())))
            if k in keys and p != Path.home():              # "$HOME/" means that folder doesn't exist
                out[keys[k]] = p
    except OSError:
        pass
    return out


def folders() -> Dict[str, Path]:
    """The person's own folders that exist: {"Downloads": /real/path, ...}."""
    found: Dict[str, Path] = {}
    try:
        found = _windows_folders() if os.name == "nt" else _linux_folders() if platform.system() == "Linux" else {}
    except (OSError, AttributeError, ValueError):
        pass
    mac_videos = {"Videos": Path.home() / "Movies"} if platform.system() == "Darwin" else {}
    out = {}
    for n in NAMES:
        p = found.get(n) or mac_videos.get(n) or Path.home() / n
        try:
            if p.is_dir():
                out[n] = p.resolve()
        except OSError:
            continue
    return out


# ------------------------------------------------------------------ the bin

def _free_name(p: Path) -> Path:
    n, q = 2, p
    while q.exists() or q.is_symlink():
        q = p.with_name(f"{p.stem} {n}{p.suffix}")
        n += 1
    return q


def _bin_linux(p: Path) -> Path:
    """The desktop's own bin (freedesktop.org's rules), so the file manager shows it and can put it back."""
    t = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Trash"
    (t / "files").mkdir(parents=True, exist_ok=True)
    (t / "info").mkdir(parents=True, exist_ok=True)
    to = _free_name(t / "files" / p.name)
    info = t / "info" / (to.name + ".trashinfo")
    info.write_text(f"[Trash Info]\nPath={urllib.parse.quote(str(p))}\nDeletionDate={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
    try:
        shutil.move(str(p), str(to))
    except OSError:
        info.unlink()
        raise
    return to


def _bin_mac(p: Path) -> Path:
    t = Path.home() / ".Trash"
    to = _free_name(t / p.name)
    shutil.move(str(p), str(to))
    return to


def _bin_windows(p: Path) -> None:
    """The Recycle Bin. Windows is told never to delete for good: when it can't use the bin, nothing happens."""
    class OP(ctypes.Structure):
        _pack_ = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 1
        _fields_ = [("hwnd", ctypes.c_void_p), ("wFunc", ctypes.c_uint), ("pFrom", ctypes.c_void_p), ("pTo", ctypes.c_void_p),
                    ("fFlags", ctypes.c_uint16), ("aborted", ctypes.c_int), ("maps", ctypes.c_void_p), ("title", ctypes.c_void_p)]
    if not _has_bin(p):
        raise FileError(f"{p.name} is on a drive with no Recycle Bin, so Hands leaves it alone.")
    name = ctypes.create_unicode_buffer(str(p) + "\0")                    # a list of names ends with two zeros
    op = OP(None, 3, ctypes.addressof(name), None, 0x40 | 0x10 | 0x4 | 0x400 | 0x4000, 0, None, None)   # allow undo, no questions, warn instead of nuke
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if code or op.aborted or p.exists():
        raise FileError(f"Windows couldn't put {p.name} in the Recycle Bin (is it open in another program?).")


def _has_bin(p: Path) -> bool:
    kind = ctypes.windll.kernel32.GetDriveTypeW(str(p.anchor))
    return kind == 3                                                    # a fixed disk; sticks and network drives delete for good


# ------------------------------------------------------------------ what the AI can do

class Files:
    def __init__(self, roots: Optional[Dict[str, Path]] = None):
        self.roots = {k: Path(v).resolve() for k, v in (folders() if roots is None else roots).items()}
        self.undo: List[tuple] = []            # newest last: ("move", from, to) / ("made", path, print) / ("text", path, before, print, its date) / ("folder", path)

    # names

    def rel(self, p: Path) -> str:
        for n, r in sorted(self.roots.items(), key=lambda x: -len(str(x[1]))):
            if p == r:
                return n
            if r in p.parents:
                return n + "/" + p.relative_to(r).as_posix()
        return p.name

    def path(self, text: str, new: bool = False) -> Path:
        s = text.strip().strip("\"'`").strip().replace("\\", "/")
        s = re.sub(r"^(~|home)?/+", "", s, flags=re.I) if not Path(s).is_absolute() or s.startswith("/") and not any(
            s.startswith(r.as_posix()) for r in self.roots.values()) else s
        if any(ord(c) < 32 for c in s):
            raise FileError("That isn't a file name.")
        if Path(s).is_absolute():
            p = Path(os.path.normpath(s))
        else:
            top, _, rest = s.partition("/")
            name = next((n for n in self.roots if n.lower() == top.lower()), None)
            if not name:
                raise FileError(f"'{top}' isn't one of the person's folders. Start with one of: {', '.join(self.roots)}."
                                + self._near(s))
            p = Path(os.path.normpath(self.roots[name] / rest)) if rest else self.roots[name]
        real = self._real(p)
        if not any(real == r or r in real.parents for r in self.roots.values()):
            raise FileError("That is outside the person's own folders.")
        if any(part.startswith(".") for part in Path(self.rel(p)).parts):
            raise FileError("Hidden files are left alone.")
        if new and os.name == "nt" and (re.search(r'[<>:"|?*]', p.name) or p.name.rstrip(" .") != p.name
                                        or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", p.name)):
            raise FileError(f"Windows doesn't allow the name '{p.name}'.")
        if not new and not p.exists():
            raise FileError(f"There is no '{s}'." + self._near(s))
        return p

    @staticmethod
    def _real(p: Path) -> Path:
        """Where it really is: a link must not lead out of the person's folders."""
        q = p
        while not q.exists() and q != q.parent:
            q = q.parent
        return q.resolve() / p.relative_to(q) if q != p else q.resolve()

    def _near(self, s: str) -> str:
        want = s.rstrip("/").rsplit("/", 1)[-1].lower()
        if not want or any(c in want for c in "*?"):
            return ""
        same, alike, end = [], [], Path(want).suffix
        for f in self._all():
            n = f.name.lower()
            if n == want:
                same.append(self.rel(f))
            elif len(alike) < 200 and (end and f.suffix.lower() == end or difflib.SequenceMatcher(None, n, want).ratio() > .75):
                alike.append((-difflib.SequenceMatcher(None, n, want).ratio(), self.rel(f)))
        if same:
            return f" Did you mean: {', '.join(same[:3])}?"
        return f" There is: {', '.join(x for _r, x in sorted(alike)[:4])}." if alike else ""

    def _all(self):
        """Every visible file and folder, for at most a few seconds."""
        end, n = time.time() + LOOK_TIME, 0
        for r in self.roots.values():
            for d, dirs, names in os.walk(r):
                dirs[:] = sorted(x for x in dirs if not x.startswith(".") and not os.path.islink(os.path.join(d, x)))
                for x in dirs + sorted(names):
                    if not x.startswith("."):
                        yield Path(d) / x
                        n += 1
                if time.time() > end or n > LOOK_MAX:
                    self.cut = True
                    return

    def many(self, text: str) -> List[Path]:
        """One file, a pattern (Downloads/*.pdf) or several with commas."""
        s = text.strip().strip("\"'`")
        try:
            return [self.path(s)]                   # a name that has a comma or a star in it
        except FileError:
            if not any(c in s for c in "*?,") and not re.search(r"\s(?:%s)/" % "|".join(map(re.escape, self.roots)), s, re.I):
                raise
        if re.search(r"\s(?:%s)/" % "|".join(map(re.escape, self.roots)), s, re.I) or "," not in s and len(re.findall(r"[*?]", s)) > 1 and re.search(r"\s", s):     # Downloads/*.exe Downloads/*.msi
            top = "|".join(map(re.escape, self.roots))
            s = re.sub(rf"\s*,?\s+(?:and\s+)?(?=(?:{top})/|\*)", ", ", s, flags=re.I)
        out: List[Path] = []
        folder = ""
        for part in (x.strip().strip("\"'`") for x in s.split(",")):
            if not part:
                continue
            if "/" in part:
                folder = part.rsplit("/", 1)[0]
            elif folder:
                part = folder + "/" + part
            if any(c in part for c in "*?"):
                d = self.path(part.rsplit("/", 1)[0]) if "/" in part else None
                if d is None or any(c in str(part.rsplit("/", 1)[0]) for c in "*?"):
                    raise FileError("Say the folder too, like Downloads/*.pdf")
                want = part.rsplit("/", 1)[-1].lower()
                out += [f for f in sorted(d.iterdir()) if f.is_file() and not f.name.startswith(".") and fnmatch.fnmatchcase(f.name.lower(), want)]
            else:
                out.append(self.path(part))
        if not out:
            raise FileError(f"No files match '{s}'.")
        return list(dict.fromkeys(out))

    # looking

    def home(self) -> str:
        return "The person's folders:\n" + "\n".join(f"  {n}/ ({self._count(p)} inside)" for n, p in self.roots.items())

    @staticmethod
    def _count(p: Path) -> str:
        try:
            return str(sum(1 for f in p.iterdir() if not f.name.startswith(".")))
        except OSError:
            return "can't be opened,"

    def list(self, text: str) -> str:
        if text.strip().strip("\"'`/~.").lower() in ("", "home"):
            return self.home()
        d = self.path(text)
        if d.is_file():
            return f"{self.rel(d)} is a file, {d.stat().st_size:,} bytes."
        rows = []
        for f in sorted(d.iterdir(), key=lambda f: (f.is_file(), f.name.lower())):
            if f.name.startswith(".") or f.name.lower() in ("desktop.ini", "thumbs.db"):
                continue
            try:
                rows.append(f"  {f.name}/ (folder, {self._count(f)} inside)" if f.is_dir() else f"  {f.name} ({f.stat().st_size:,} bytes)")
            except OSError:
                continue
        more = f"\n  ...and {len(rows) - SHOW} more (find *.pdf or part of a name to see the right ones)" if len(rows) > SHOW else ""
        return f"In {self.rel(d)} ({len(rows)}):\n" + "\n".join(rows[:SHOW] or ["  (empty)"]) + more

    def find(self, text: str) -> str:
        w = text.strip().strip("\"'`").lower()
        if not w:
            raise FileError("Say what to look for.")
        names, texts, n, self.cut = [], [], 0, False
        star = any(c in w for c in "*?")
        for f in self._all():
            if fnmatch.fnmatchcase(f.name.lower(), w if star else f"*{w}*"):
                n += 1
                if len(names) < 40:
                    try:
                        names.append(self.rel(f) + ("/" if f.is_dir() else f" ({f.stat().st_size:,} bytes)"))
                    except OSError:
                        continue
            elif not star and f.suffix.lower() in TEXT and len(texts) < 15:
                try:
                    if f.stat().st_size < 400_000:
                        line = next((x for x in f.read_text(encoding="utf-8", errors="replace").splitlines() if w in x.lower()), None)
                        if line is not None:
                            texts.append(f'{self.rel(f)}: "{line.strip()[:120]}"')
                except OSError:
                    continue
        out = []
        if names:
            out.append(f"Files named like it ({n}):\n  " + "\n  ".join(names) + ("\n  ..." if n > len(names) else ""))
        if texts:
            out.append(f"Files with it inside ({len(texts)}):\n  " + "\n  ".join(texts))
        if self.cut:
            out.append("(There are so many files that not all were looked at.)")
        return "\n".join(out) or f"Nothing found for '{w}'."

    def read(self, text: str) -> str:
        f = self.path(text)
        if f.is_dir():
            return self.list(text)
        from ..chat import read_attachment
        got, why = read_attachment(str(f), False)
        if not got or "text" not in got:
            return f"{self.rel(f)} can't be read as text: {why or 'it is a picture'} ({f.stat().st_size:,} bytes)"
        t = got["text"]
        return f'{self.rel(f)} says:\n"""\n{t[:5000]}\n"""' + ("\n(only the beginning is shown)" if len(t) > 5000 else "")

    def same(self, a: str, b: str) -> str:
        x, y = self.path(a), self.path(b)
        if x == y:
            raise FileError("That is the same file twice.")
        if not (x.is_file() and y.is_file()):
            raise FileError("Only files can be compared.")
        return f"{x.name} and {y.name} are " + ("exactly the same." if filecmp.cmp(str(x), str(y), shallow=False) else "different.")

    # changing

    def _folder(self, d: Path) -> None:
        """Make a folder (and the ones above it), written down for Undo."""
        new = []
        q = d
        while not q.exists():
            new.append(q)
            q = q.parent
        if q.is_file():
            raise FileError(f"{self.rel(q)} is a file, not a folder.")
        for x in reversed(new):
            x.mkdir()
            self.undo.append(("folder", str(x)))

    def make_folder(self, text: str) -> str:
        several = [x.strip() for x in re.split(r"\s*(?:,|\band\b)\s*(?=(?:%s)/)" % "|".join(map(re.escape, self.roots)), text, flags=re.I) if x.strip()]
        if len(several) > 1:
            return " ".join(self.make_folder(x) for x in several)
        d = self.path(text, True)
        if d.is_file():
            raise FileError(f"{self.rel(d)} is a file, not a folder.")
        self._folder(d)
        return f"Folder {self.rel(d)} is there."

    @staticmethod
    def _tops(fs: List[Path]) -> List[Path]:
        """Without what lies in a folder that is in the list as well: it goes along with its folder."""
        have = set(fs)
        return [f for f in fs if have.isdisjoint(f.parents)]

    def pairs(self, a: str, b: str) -> List[Tuple[Path, Path]]:
        """What would go where (nothing is done yet)."""
        src = self._tops(self.many(a))
        for f in src:
            if f in self.roots.values():
                raise FileError(f"{self.rel(f)} itself stays where it is.")
        d = self.path(b, True)
        into = len(src) > 1 or d.is_dir() or b.strip().strip("\"'`").endswith(("/", "\\")) or (src[0].is_file() and not d.suffix and bool(src[0].suffix))
        out = [(f, d / f.name) for f in src] if into else [(src[0], d)]
        for f, t in out:
            if t == f:
                raise FileError(f"{self.rel(f)} is already there.")
            if f in t.parents:
                raise FileError(f"{self.rel(f)} can't go inside itself.")
            if t.exists() and not (os.path.samefile(f, t)):            # (only the letters' case changes: Photo.jpg -> photo.jpg)
                raise FileError(f"{self.rel(t)} is already there. Nothing was moved or copied.")
        if len({str(t).lower() for _f, t in out}) != len(out):
            raise FileError("Two of them have the same name. Nothing was moved or copied.")
        return out

    def move(self, a: str, b: str) -> str:
        ps = self.pairs(a, b)
        for f, t in ps:
            self._folder(t.parent)
            shutil.move(str(f), str(t))
            self.undo.append(("move", str(f), str(t)))
        return f"Moved {len(ps)}: " + self._say(ps)

    def copy(self, a: str, b: str) -> str:
        ps = self.pairs(a, b)
        need = sum(_size(f) for f, _t in ps)
        if need > shutil.disk_usage(str(next(iter(self.roots.values())))).free - (200 << 20):
            raise FileError("There isn't enough free space on the disk for that.")
        for f, t in ps:
            self._folder(t.parent)
            try:
                (shutil.copytree if f.is_dir() else shutil.copy2)(str(f), str(t))
            except (OSError, shutil.Error):
                if t.is_dir():                                     # half a copy helps nobody (it wasn't there before)
                    shutil.rmtree(str(t), ignore_errors=True)
                elif t.exists():
                    t.unlink()
                raise
            self.undo.append(("made", str(t), _print(t)))
        return f"Copied {len(ps)}: " + self._say(ps)

    def _say(self, ps) -> str:
        return ", ".join(f"{self.rel(f)} -> {self.rel(t)}" for f, t in ps[:12]) + (f" and {len(ps) - 12} more" if len(ps) > 12 else "")

    def write(self, a: str, text: str, add: bool = False) -> str:
        f = self.path(a, True)
        if f.is_dir():
            raise FileError(f"{self.rel(f)} is a folder.")
        if f.suffix.lower() not in TEXT:
            raise FileError("Hands writes text files only: give it a name that ends in .txt")
        old = f.read_bytes() if f.exists() else None
        was = f.stat().st_mtime_ns if old is not None else 0
        if old is not None and len(old) > 2_000_000:
            raise FileError(f"{self.rel(f)} is too big to change safely.")
        body = text.rstrip("\n") + "\n"
        if add and old:
            from ..chat import decode_text
            if old[:2] in (b"\xff\xfe", b"\xfe\xff") or "\ufffd" in old.decode("utf-8", "replace"):
                before, body = decode_text(old), body        # not UTF-8: written again as UTF-8, nothing lost
                new = (before if before.endswith("\n") else before + "\n") + body
                data = new.encode("utf-8")
            else:
                nl = b"\r\n" if b"\r\n" in old else b"\n"
                data = old + (b"" if old.endswith(b"\n") else nl) + body.encode("utf-8").replace(b"\n", nl)
        else:
            data = body.encode("utf-8")
        self._folder(f.parent)
        tmp = f.with_name(f".{f.name}.hands")
        try:
            tmp.write_bytes(data)
            os.replace(str(tmp), str(f))                 # whole or not at all
        finally:
            if tmp.exists():
                tmp.unlink()
        self.undo.append(("text", str(f), old, _print(f), was) if old is not None else ("made", str(f), _print(f)))
        return f"{'Added to' if add and old is not None else 'Wrote'} {self.rel(f)}."

    def trash(self, a: str) -> str:
        fs = self._tops(self.many(a))
        for f in fs:
            if f in self.roots.values():
                raise FileError(f"{self.rel(f)} itself is never deleted.")
        for f in fs:
            put_in_bin(f, self.undo)
        return f"Put in the bin ({len(fs)}): " + ", ".join(f.name for f in fs[:20])

    # back

    def undo_all(self) -> List[str]:
        """Take everything back, newest first. What the person changed since is left as it is. Returns what couldn't be undone."""
        left = []
        while self.undo:
            step = self.undo.pop()
            try:
                kind, p = step[0], Path(step[1])
                if kind == "move":
                    now = Path(step[2])
                    if p.exists() and not (now.exists() and os.path.samefile(p, now)):
                        left.append(f"{p.name}: something else has that name now")
                    elif not now.exists():
                        left.append(f"{p.name}: it isn't where Hands put it any more")
                    else:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(now), str(p))
                elif kind == "made":
                    if not p.exists():
                        continue
                    if _print(p) != step[2]:
                        left.append(f"{p.name}: it was changed since, so it stays")
                    else:
                        put_in_bin(p, [])
                elif kind == "text":
                    if p.exists() and _print(p) != step[3]:
                        left.append(f"{p.name}: it was changed since, so it stays")
                    else:
                        p.write_bytes(step[2])
                        os.utime(str(p), ns=(step[4], step[4]))        # its old date too (and so an earlier step knows it again)
                elif kind == "folder":
                    if p.is_dir() and not any(p.iterdir()):
                        p.rmdir()
                elif kind == "bin":
                    if step[2] is None:
                        left.append(f"{p.name}: open the Recycle Bin and choose Restore")
                    elif p.exists() or not Path(step[2]).exists():
                        left.append(f"{p.name}: look for it in the bin")
                    else:
                        shutil.move(str(step[2]), str(p))
                        info = Path(step[2]).parent.parent / "info" / (Path(step[2]).name + ".trashinfo")
                        if info.exists():
                            info.unlink()
            except (OSError, FileError) as e:
                left.append(f"{Path(step[1]).name}: {e}")
        return left


def _size(p: Path) -> int:
    """How much room a file takes, or a folder with everything in it."""
    total = 0
    for f in (p.rglob("*") if p.is_dir() else [p]):
        try:
            total += f.stat().st_size if f.is_file() else 0
        except OSError:
            continue
    return total


def _print(p: Path) -> tuple:
    """Enough to see whether a file was changed since."""
    try:
        s = p.stat()
        return ("dir", sum(1 for _ in p.rglob("*"))) if p.is_dir() else (s.st_size, s.st_mtime_ns)
    except OSError:
        return ()


def put_in_bin(p: Path, undo: List[tuple]) -> None:
    system = platform.system()
    if system == "Windows":
        _bin_windows(p)
        undo.append(("bin", str(p), None))
    else:
        to = _bin_mac(p) if system == "Darwin" else _bin_linux(p)
        undo.append(("bin", str(p), str(to)))


def open_folder(p: Path) -> None:
    """Show a folder in the file manager."""
    if os.name == "nt":
        os.startfile(str(p))                # noqa: S606 - a folder of the person's own
    else:
        subprocess.Popen(["open" if platform.system() == "Darwin" else "xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

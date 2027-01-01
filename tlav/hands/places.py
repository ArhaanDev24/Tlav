"""The folders a person lets Hands use besides their own six: which, and whether it may change things there.

Kept in Tlav's settings. Only the person adds one (on the Hands page or with `tlav hands allow`): nothing the AI
answers ever gets here. A whole drive, the system's folders and Tlav's own are never accepted.
"""
import os
import platform
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .. import config

MOST = 40
_LOCK = threading.RLock()


class PlaceError(ValueError):
    """Why a folder can't be added, in words for the person."""


def _system() -> List[Path]:
    """Folders that belong to the computer, not to the person."""
    if os.name == "nt":
        named = [os.environ.get(k) for k in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "APPDATA", "LOCALAPPDATA")]
        return [Path(x) for x in named if x] + [Path.home() / "AppData"]
    if platform.system() == "Darwin":
        return [Path(x) for x in ("/System", "/Library", "/Applications", "/usr", "/bin", "/sbin", "/private/etc", "/private/var/db", "/dev")] + [Path.home() / "Library"]
    return [Path(x) for x in ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/dev", "/proc", "/sys", "/run/systemd", "/var/lib", "/var/log", "/var/cache", "/var/spool")]


def _real(p: Path) -> Path:
    try:
        return p.resolve()
    except (OSError, RuntimeError):
        return p


def _in(p: Path, top: Path) -> bool:
    return p == top or top in p.parents


def why_not(p: Path) -> str:
    """Why Hands may never get this folder, or ''."""
    real = _real(p)
    if real.parent == real or os.path.ismount(str(real)):
        return "That is a whole drive. Pick a folder on it."
    own = _real(config.home())
    if _in(real, own):
        return "Tlav keeps its own files in there."
    if real in own.parents:
        return "Tlav keeps its own files in there. Pick a folder inside it."
    if _in(_real(Path.home()), real):
        return "Your whole user folder is too much. Pick a folder inside it."
    for s in map(_real, _system()):
        if _in(real, s) or _in(s, real):
            return "That belongs to the system of this computer."
    if any(x.startswith(".") for x in real.parts[1:]):
        return "Hidden folders are left alone."
    return ""


def saved() -> List[dict]:
    """[{"name": short name, "path": as the person gave it, "change": may Hands change things}], without what makes no sense."""
    out, names = [], set()
    rows = config.load_state().get("hands_folders")
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or not isinstance(r.get("path"), str) or not isinstance(r.get("name"), str):
            continue
        p = Path(r["path"])
        if not r["name"] or r["name"].lower() in names or not p.is_absolute() or why_not(p):
            continue
        names.add(r["name"].lower())
        out.append({"name": r["name"], "path": str(p), "change": r.get("change") is True})
    return out[:MOST]


def there(path: str) -> bool:
    try:
        return Path(path).is_dir()
    except OSError:
        return False


def shown() -> List[dict]:
    """For the page and the terminal: also whether each one can be reached now."""
    return [dict(r, there=there(r["path"])) for r in saved()]


def _name(p: Path, taken) -> str:
    """A short name for the AI: no signs that mean something in its answers, and never one that is in use."""
    n = " ".join(re.sub(r"[^\w .()+-]|->", " ", p.name).split()).strip(". -") or "folder"
    n = n + " folder" if n.lower() in ("home", "file", "folder", "words", "name") else n
    low, out, i = {x.lower() for x in taken}, n, 2
    while out.lower() in low:
        out, i = f"{n} {i}", i + 1
    return out


def _find(rows: List[dict], which: str) -> Optional[dict]:
    """By its short name or its path."""
    which = which.strip().strip("\"'")
    for r in rows:
        if which.lower() == r["name"].lower():
            return r
    if which:
        p = _real(Path(os.path.abspath(os.path.expanduser(which))))
        for r in rows:
            if _real(Path(r["path"])) == p:
                return r
    return None


def add(path: str, change: bool = False) -> dict:
    """Let Hands use a folder. Read only, unless the person says it may change things."""
    from .files import NAMES, folders
    text = str(path or "").strip().strip("\"'")
    if not text or any(ord(c) < 32 for c in text):
        raise PlaceError("Pick a folder.")
    p = Path(os.path.expanduser(text))
    if not p.is_absolute():
        raise PlaceError("Give the whole path, like " + (r"D:\Projects" if os.name == "nt" else "/home/you/projects") + ".")
    p = Path(os.path.normpath(str(p)))
    try:
        if p.is_file():
            raise PlaceError("That is a file. Pick the folder it is in.")
        if not p.is_dir():
            raise PlaceError(f"There is no folder {p}, or its drive isn't connected.")
        next(iter(p.iterdir()), None)
    except PermissionError:
        raise PlaceError(f"This computer doesn't let Tlav open {p}.")
    except OSError as e:
        raise PlaceError(f"{p} can't be opened ({e.strerror or e}).")
    no = why_not(p)
    if no:
        raise PlaceError(no)
    real = _real(p)
    with _LOCK:
        rows, own = saved(), folders()
        if _find(rows, str(p)):
            return update(str(p), change, rows)
        for n, r in own.items():
            if real == r:
                raise PlaceError(f"Hands can use {n} already.")
        if len(rows) >= MOST:
            raise PlaceError(f"{MOST} folders are the most. Remove one first.")
        row = {"name": _name(p, set(NAMES) | set(own) | {r["name"] for r in rows}), "path": str(p), "change": change is True}
        config.save_state(hands_folders=rows + [row])
    return row


def update(which: str, change: bool, rows: Optional[List[dict]] = None) -> dict:
    with _LOCK:
        rows = saved() if rows is None else rows
        r = _find(rows, which)
        if not r:
            raise PlaceError("That folder isn't in the list.")
        r["change"] = change is True
        config.save_state(hands_folders=rows)
    return r


def remove(which: str) -> dict:
    with _LOCK:
        rows = saved()
        r = _find(rows, which)
        if not r:
            raise PlaceError("That folder isn't in the list.")
        config.save_state(hands_folders=[x for x in rows if x is not r])
    return r


# ------------------------------------------------------------------ what a job names

PATHS = re.compile(r"(?<![\w/\\:.])(?:[A-Za-z]:[\\/]|\\\\[\w.-]+\\|~?/)[^\n\"<>|*?]*")


def named(job: str) -> List[Path]:
    """Folders the person wrote into their job with the whole path, as far as they exist (for a file: the folder it is in)."""
    out: List[Path] = []
    for m in PATHS.finditer(job):
        s = m.group(0)
        for _ in range(60):                                # the path may be followed by more words, or have spaces in it
            t = s.rstrip(" .,;:!?)('`")
            try:
                p = Path(os.path.expanduser(t))
                if len(t) > 1 and p.is_absolute() and p.exists():
                    p = p if p.is_dir() else p.parent
                    if p not in out:
                        out.append(p)
                    break
            except (OSError, ValueError):
                pass
            cut = max(s.rstrip().rfind(c) for c in " ,;")
            if cut < 1:
                break
            s = s[:cut]
    return out


# ------------------------------------------------------------------ picking one

def drives() -> Dict[str, str]:
    """Windows: {"D:": "D:\\\\"}. From one drive there is no way up to another."""
    if os.name != "nt":
        return {}
    import ctypes
    try:
        bits = ctypes.windll.kernel32.GetLogicalDrives()
    except (OSError, AttributeError):
        return {}
    return {f"{chr(65 + i)}:": f"{chr(65 + i)}:\\" for i in range(26) if bits >> i & 1}


def look(path: str, files: str = "") -> dict:
    """What is in a folder of this computer, for the person to pick one."""
    from .files import folders
    ends = tuple(x for x in files.lower().split(",") if x)
    try:
        p = Path(path).expanduser() if path else Path.home()
        if not p.is_absolute() or not p.is_dir():
            p = Path.home()
        dirs, fs = [], []
        for x in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            try:
                if x.name.startswith((".", "~$")):
                    continue
                if x.is_dir():
                    dirs.append(x.name)
                elif ends and x.name.lower().endswith(ends):
                    fs.append(x.name)
            except OSError:
                continue
        return {"path": str(p), "up": str(p.parent) if p.parent != p else "", "folders": dirs[:500], "files": fs[:500], "home": {**{k: str(v) for k, v in folders().items()}, **drives()}, "sep": os.sep}
    except OSError as e:
        return {"path": path, "up": str(Path(path).parent), "folders": [], "files": [], "home": drives(), "sep": os.sep, "error": f"This folder can't be opened ({e.strerror})."}

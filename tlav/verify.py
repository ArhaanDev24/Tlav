"""`tlav verify`: is each downloaded model still exactly the file Hugging Face published?

Every download is checked once as it arrives. This checks again later, on request, against the checksum
noted then (a damaged disk, a copy that went wrong, or a file someone changed would all show). Hashing a
large model takes a while on an old computer, so it never runs by itself before a chat."""

import sys
from pathlib import Path
from typing import Callable, List, Optional

from . import config, hub

OK, CHANGED, UNCHECKED = "matches", "changed", "unchecked"


class Result:
    def __init__(self, path: Path, status: str, repo: str = "", file: str = ""):
        self.path, self.status, self.repo, self.file = path, status, repo, file

    def to_dict(self) -> dict:
        return {"path": str(self.path), "status": self.status, "repo": self.repo, "file": self.file}


def check(progress: Optional[Callable[[Path, int, int], None]] = None) -> List[Result]:
    """Every recorded download still on this computer, checked again. Records of deleted files are dropped."""
    recs = hub.checksum_records()
    out, gone = [], []
    for key in sorted(recs):
        entry = recs[key]
        path = hub.path_of(key)
        if not isinstance(entry, dict) or not path.is_file():
            gone.append(key)
            continue
        repo, name = str(entry.get("repo", "")), str(entry.get("file", ""))
        kind, want = entry.get("kind"), str(entry.get("checksum") or "")
        if kind not in ("sha256", "git-sha1") or not want:
            out.append(Result(path, UNCHECKED, repo, name))
            continue
        if progress:
            progress(path, len(out) + 1, len(recs) - len(gone))
        size = entry.get("size")
        try:
            same = (not isinstance(size, int) or path.stat().st_size == size) and hub.file_checksum(path, kind) == want
        except OSError:                 # the disk can't read it all: damaged is just what this looks for
            same = False
        out.append(Result(path, OK if same else CHANGED, repo, name))
    if gone:
        _forget(gone)
    return out


def unrecorded() -> List[Path]:
    """Models in Tlav's folder downloaded before Tlav kept this record (0.18.5). The ones made
    here (compressed by Tlav, or built by LLIB: "-tlav-" in the name) were never downloads."""
    known = {hub.path_of(k).resolve() for k in hub.checksum_records()}
    d = config.models_dir()
    return sorted(p for p in d.glob("*.gguf") if p.resolve() not in known and "-tlav-" not in p.name)


def _forget(keys: List[str]) -> None:
    import json
    import os
    f = hub._record_file()
    try:
        with config.file_lock("state.lock"):             # a download finishing right now keeps its note
            recs = hub.checksum_records()
            for k in keys:
                recs.pop(k, None)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(recs, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, f)
    except OSError:
        pass


def main(as_json: bool = False) -> int:
    from . import ui
    tty = sys.stdout.isatty() and not as_json

    def progress(path: Path, i: int, n: int) -> None:
        if tty:
            line = f"  Checking {i} of {n}: {path.name}"
            sys.stdout.write("\r" + ui.fit(line, ui.width() - 1).ljust(min(len(line), ui.width() - 1)))
            sys.stdout.flush()

    results = check(progress)
    if tty:
        sys.stdout.write("\r" + " " * (ui.width() - 1) + "\r")
    old = unrecorded()
    changed = [r for r in results if r.status == CHANGED]
    if as_json:
        import json
        print(json.dumps({"files": [r.to_dict() for r in results],
                          "unrecorded": [str(p) for p in old],
                          "changed": len(changed)}, indent=2))
        return 1 if changed else 0
    if not results and not old:
        print("  No downloaded models to check yet.")
        return 0
    if results:
        print("  Your downloads, checked against the checksums Hugging Face publishes:")
        w = min(max(len(r.path.name) for r in results), 56)
        for r in results:
            name = r.path.name if len(r.path.name) <= w else r.path.name[:w - 1] + "…"
            if r.status == OK:
                mark, what = ui.c(ui.GREEN, "■"), "matches"
            elif r.status == CHANGED:
                mark, what = ui.c(ui.ORANGE, "✗"), "changed since it was downloaded"
            else:
                mark, what = ui.c(ui.DIM, "·"), "no checksum was published, so it couldn't be checked"
            print(f"  {mark} {name:<{w}}  {what}")
    if old:
        print(ui.c(ui.DIM, f"  {len(old)} older download{'s' if len(old) != 1 else ''} came before Tlav kept "
                           "checksums (0.18.5), so there's nothing to check {} against.".format(
                               "it" if len(old) == 1 else "them")))
    if changed:
        print()
        print("  A changed model may be damaged, or someone changed it. Delete it and download it again:")
        for r in changed:
            print(f"    tlav remove {r.path.name}" if r.path.parent == config.models_dir()
                  else f"    delete {r.path}")
        print("  then type  tlav  (or  tlav setup ) to get it again.")
        return 1
    ok = sum(r.status == OK for r in results)
    if ok:
        print(f"  All {ok} checked file{'s' if ok != 1 else ''} match{'es' if ok == 1 else ''}.")
    return 0

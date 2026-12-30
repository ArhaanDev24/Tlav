"""Keeping Tlav up to date, automatically.

Every time Tlav is opened (plain `tlav`, `tlav chat`, `tlav worker`, ...) it checks for a newer
version. When there is one it installs it, updates the AI engine too if the new version uses
another build (computers in a cluster must match), and restarts itself with the same command,
so people never have to update by hand. The check reads one tiny file and gives up after two
seconds; if anything goes wrong Tlav simply carries on with the version it has.

Windows locks a program while it runs, so tlav.exe can't be overwritten in place. It can be
renamed, though: the running launcher is moved aside, the new version is installed next to it,
and the old launcher is deleted on a later start.

Turn it off with TLAV_NO_AUTO_UPDATE=1 (or TLAV_NO_UPDATE_CHECK=1).
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

from . import __version__, config

# `stable` is the newest version that passed every test on Linux, macOS and Windows (CI moves it there): a
# mistake on the main branch never reaches anyone's computer
VERSION_URL = os.environ.get("TLAV_VERSION_URL",
                             "https://raw.githubusercontent.com/ArhaanDev24/Tlav/stable/tlav/__init__.py")
SOURCE = os.environ.get("TLAV_SOURCE", "https://github.com/ArhaanDev24/Tlav/archive/refs/heads/stable.zip")
JUST_UPDATED = "TLAV_JUST_UPDATED"      # set for the restarted process: never update twice in a row


def parse(v: str) -> Tuple[int, ...]:
    """'0.10.2' -> (0, 10, 2), so 0.10 counts as newer than 0.9."""
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:4]) or (0,)


def newer(latest: Optional[str], current: str = __version__) -> bool:
    return bool(latest) and parse(latest) > parse(current)


API = "https://api.github.com/repos/ArhaanDev24/Tlav"
_found = {"sha": None}                   # the newest commit, once known: the update installs exactly it


def _fetch(url: str, timeout: float, accept: Optional[str] = None) -> str:
    headers = {"User-Agent": "tlav/" + __version__, "Cache-Control": "no-cache"}
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return r.read(65536).decode("utf-8", "replace")


def _version_in(text: str) -> Optional[str]:
    m = re.search(r"""__version__\s*=\s*["']([0-9][0-9A-Za-z.\-]*)["']""", text or "")
    return m.group(1) if m else None


def latest_version(timeout: float = 5.0) -> Optional[str]:
    """The newest published version, or None if it can't be read right now.

    GitHub's API first: it answers with the newest commit at once. The plain file address is kept
    by a cache for up to 5 minutes, so a version pushed a minute ago looked "not out yet" and the
    computer kept running the old one (setup then lacked what had just been added)."""
    if os.environ.get("TLAV_VERSION_URL"):          # a test or a mirror: exactly that address
        try:
            return _version_in(_fetch(os.environ["TLAV_VERSION_URL"], timeout))
        except Exception:  # noqa: BLE001 - offline, blocked, slow: just don't know
            return None
    try:
        sha = json.loads(_fetch(f"{API}/commits/stable", timeout, "application/vnd.github+json"))["sha"]
        v = _version_in(_fetch(f"{API}/contents/tlav/__init__.py?ref={sha}", timeout, "application/vnd.github.raw"))
        if v and re.fullmatch(r"[0-9a-f]{40}", sha):
            _found["sha"] = sha
            return v
    except Exception:  # noqa: BLE001 - the API limits how often one address may ask: the file then
        pass
    for url in (f"{VERSION_URL}?t={int(time.time())}", VERSION_URL):     # (a new address skips the cache)
        try:
            return _version_in(_fetch(url, timeout))
        except Exception:  # noqa: BLE001
            continue
    return None


def source() -> str:
    """What to install: the exact newest commit when known (a cached stable.zip can be minutes old)."""
    if os.environ.get("TLAV_SOURCE") or not _found["sha"]:
        return SOURCE
    return f"https://github.com/ArhaanDev24/Tlav/archive/{_found['sha']}.zip"


def disabled() -> bool:
    return bool(os.environ.get("TLAV_NO_AUTO_UPDATE") or os.environ.get("TLAV_NO_UPDATE_CHECK"))


def check(timeout: float = 2.0) -> Optional[str]:
    """A newer version than this one, or None (used by `tlav doctor`)."""
    if disabled():
        return None
    latest = latest_version(timeout)
    return latest if newer(latest) else None


def installed_by_installer() -> bool:
    """Is this the copy the one-line installer put in Tlav's folder (and can therefore replace)?"""
    from .remove import _installed_here
    return _installed_here()


# ------------------------------------------------------------------ installing

def _pip_cmd() -> List[str]:
    return [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
            "--upgrade", "--force-reinstall", source()]


def _engine_cmd() -> List[str]:
    return [sys.executable, "-m", "tlav", "install-runtime", "--if-changed"]


def _scripts_dir() -> Path:
    return Path(sys.executable).parent


def free_windows_launchers(scripts: Optional[Path] = None) -> List[Path]:
    """Move the running tlav.exe aside (Windows allows renaming a running program, not replacing
    it), so pip can write the new one. Returns the moved files."""
    scripts = scripts or _scripts_dir()
    moved = []
    for exe in scripts.glob("tlav*.exe"):
        if ".old-" in exe.name:
            continue
        target = exe.with_name(f"{exe.stem}.old-{int(time.time() * 1000)}.exe")
        try:
            exe.rename(target)
            moved.append(target)
        except OSError:
            pass
    return moved


def clean_old_launchers(scripts: Optional[Path] = None) -> None:
    """Delete launchers moved aside by earlier updates (the ones still running stay for now)."""
    scripts = scripts or _scripts_dir()
    for old in scripts.glob("tlav*.old-*.exe"):
        try:
            old.unlink()
        except OSError:
            pass


def _restore_windows_launchers(moved: List[Path]) -> None:
    """The update failed: put the moved launchers back so `tlav` still works."""
    for old in moved:
        original = old.with_name(old.name.split(".old-")[0] + ".exe")
        if not original.exists():
            try:
                old.rename(original)
            except OSError:
                pass


class _Lock:
    """Only one Tlav updates at a time (a chat and a worker may start together)."""

    def __init__(self):
        self.path = config.home() / ".updating"
        self.fd = None

    def __enter__(self):
        try:
            if self.path.exists() and time.time() - self.path.stat().st_mtime > 900:
                self.path.unlink()               # left behind by a crash long ago
            self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except OSError:
            self.fd = None
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            try:
                self.path.unlink()
            except OSError:
                pass
        return False


def install_latest(quiet: bool = True) -> bool:
    """Install the newest Tlav over this one, then the matching AI engine. True if it worked."""
    moved = free_windows_launchers() if os.name == "nt" else []
    out = subprocess.DEVNULL if quiet else None
    ok = subprocess.run(_pip_cmd(), stdout=out, stderr=out).returncode == 0
    if not ok:
        _restore_windows_launchers(moved)
        return False
    # the new version may pin another AI engine build; this prints only when it changes something
    subprocess.run(_engine_cmd(), stdout=out, stderr=out)
    # Tlav Workflows runs for weeks: let the new version take over (in a program of its own, all new code)
    try:
        subprocess.run([sys.executable, "-c", "from tlav.flows import app; app.after_update()"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.SubprocessError):
        pass
    return True


# ------------------------------------------------------------------ what's new

NEWS = Path(__file__).parent / "data" / "whats_new.json"
SHOWN = 3            # versions shown after an update; `tlav whats-new` shows more


KINDS = ("New", "Improved", "Fixed")


def whats_new(since: Optional[str] = None, upto: str = __version__) -> List[Tuple[str, str, List[Tuple[str, str]]]]:
    """[(version, date, [(type, text)])], newest first: the versions after `since` up to `upto`."""
    try:
        entries = json.loads(NEWS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    since = since if since and re.search(r"\d", since) else None      # not a version: show the latest
    out = []
    for e in entries if isinstance(entries, list) else []:
        v = e.get("version") if isinstance(e, dict) else None
        changes = [(str(c.get("type", "New")), str(c.get("text", "")).strip())
                   for c in (e.get("changes") or []) if isinstance(c, dict)] if v else []
        changes = [c for c in changes if c[1]]
        if not changes or parse(v) > parse(upto) or (since and parse(v) <= parse(since)):
            continue
        out.append((v, str(e.get("date", "")), changes))
    return sorted(out, key=lambda x: parse(x[0]), reverse=True)


def _date(d: str) -> str:
    """2026-12-06 -> 6 Dec 2026 (left as is when it isn't a date)."""
    import datetime
    try:
        x = datetime.date.fromisoformat(d)
    except (TypeError, ValueError):
        return d
    return f"{x.day} {x.strftime('%b')} {x.year}"


def show_whats_new(since: Optional[str] = None, limit: int = SHOWN, title: Optional[str] = None) -> bool:
    """Print the release notes. True when there was something to show."""
    from . import ui
    news = whats_new(since)
    if not news:
        return False
    import textwrap
    from . import screen
    if screen.usable():
        return _news_page(news, limit, title or f"What's new in Tlav {__version__}")
    col = max(len(k) for k in KINDS) + 2
    width = max(50, min(ui.width(), 110)) - 6 - col
    print()
    print("  " + ui.c(ui.BOLD, title or f"What's new in Tlav {__version__}"))
    for v, date, changes in news[:limit]:
        print("  " + ui.c(ui.DIM, f"{v}  ·  {_date(date)}" if date else v))
        for kind, text in changes:
            lines = textwrap.wrap(text.replace("`", ""), width) or [""]
            print(f"    {ui.c(ui.ORANGE, f'{kind:<{col}}')}{lines[0]}")
            for more in lines[1:]:
                print(" " * (4 + col) + more)
    if len(news) > limit:
        print(ui.c(ui.DIM, f"  Earlier releases:  tlav whats-new --count {len(news)}"))
    print()
    return True


def _news_page(news: list, limit: int, title: str) -> bool:
    """The release notes in the calm look: a coloured word, then the note, with air between versions."""
    import textwrap
    from . import screen
    screen._pick_palette()
    p, col = screen.paint, max(len(k) for k in KINDS) + 3
    w = min(screen.size()[0] - 4, screen.WIDE + 8) - col
    out = ["", p("ink", title, True)]
    for v, date, changes in news[:limit]:
        out += ["", p("mute", f"{v}  ·  {_date(date)}" if date else v)]
        for kind, text in changes:
            first, *more = textwrap.wrap(text.replace("`", ""), w) or [""]
            out += [p({"New": "now", "Improved": "ok"}.get(kind, "mute"), kind.ljust(col)) + p("text", first)] + [" " * col + p("text", x) for x in more]
    if len(news) > limit:
        out += ["", p("mute", f"Earlier releases:  tlav whats-new --count {len(news)}")]
    screen.show(out + [""])
    return True


def _used_before(state: dict) -> bool:
    return any(state.get(k) for k in ("hardware", "active", "studio", "purpose", "cluster"))


def seen(version: str = __version__) -> None:
    """Remember that this version's notes have been shown."""
    from . import config
    try:
        config.save_state(notes_seen=version)
    except OSError:
        pass


def announce() -> None:
    """At the start of Tlav: the first run of a new version shows its release notes, once.

    Works however the update happened (by itself, `tlav update`, the Windows update window, pip),
    because it compares the version with the last one whose notes were shown."""
    from . import config
    state = config.load_state()
    last = state.get("notes_seen")
    just = os.environ.get(JUST_UPDATED, "")
    if not last and re.fullmatch(r"\d+(\.\d+)*", just):
        last = just                                    # restarted by an update from that version
    if last and parse(str(last)) >= parse(__version__):
        if last != __version__:
            seen()                                     # went back to an older version: nothing to show
        return
    if last:
        show_whats_new(since=str(last))
    elif _used_before(state):
        show_whats_new(limit=1)                        # updated by a version that didn't record this
    seen()


def restart(argv: List[str], old: str = "") -> None:
    """Run the same command again, now with the new version's code (it shows what's new since `old`)."""
    env = dict(os.environ, **{JUST_UPDATED: old or "1"})
    cmd = [sys.executable, "-m", "tlav"] + list(argv)
    sys.stdout.flush()
    if os.name == "nt":
        sys.exit(subprocess.call(cmd, env=env))
    os.execve(sys.executable, cmd, env)


def auto_update(argv: List[str]) -> None:
    """At the start of Tlav: update to the newest version if there is one, then carry on."""
    if os.environ.get(JUST_UPDATED):
        return                                   # restarted after updating: never update twice in a row
    if disabled():
        return
    if not installed_by_installer():
        # installed with pip (or from a copy of the code): Tlav can't replace it, but says so
        latest = latest_version(timeout=2.0)
        if newer(latest):
            from . import ui
            print(ui.c(ui.DIM, f"  Tlav {latest} is out (you have {__version__}). Update:  "
                               f"pip install --upgrade {SOURCE}"))
        return
    if os.name == "nt":
        clean_old_launchers()
    latest = latest_version(timeout=2.0)
    if not newer(latest):
        return
    from . import ui
    with _Lock() as lock:
        if lock.fd is None:
            return                               # another Tlav window is updating right now
        if ui.ON:
            with ui.Step("Updating Tlav") as st:
                st.status(f"{__version__} to {latest}, about a minute")
                ok = install_latest()
                st.done(f"{latest} is ready") if ok else st.fail(f"not now, carrying on with {__version__}")
        else:
            print(ui.c(ui.DIM, f"  Updating Tlav {__version__} to {latest}..."))
            ok = install_latest()
            print(ui.c(ui.DIM, f"  Updated to Tlav {latest}." if ok else f"  Couldn't update right now; carrying on with Tlav {__version__}."))
    if ok:
        restart(argv, old=__version__)           # (only now: it never comes back, and the lock would stay)


# ------------------------------------------------------------------ `tlav update`

def windows_script(python: str, source: str) -> str:
    """Kept for `tlav update` fallbacks: a .cmd that installs once this Tlav has exited."""
    return "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",          # the file is UTF-8: a user folder like C:\\Users\\José keeps its letters
        "title Updating Tlav",
        "echo Updating Tlav...",
        "ping 127.0.0.1 -n 3 >nul",
        f'"{python}" -m pip install --quiet --disable-pip-version-check --upgrade --force-reinstall "{source}"',
        "if errorlevel 1 (",
        "  echo.",
        "  echo The update didn't finish. Check your internet connection and run: tlav update",
        ") else (",
        f'  "{python}" -m tlav install-runtime --if-changed',
        f'  "{python}" -m tlav whats-new --since {__version__}',
        "  echo.",
        "  echo Tlav is up to date. Close this window and type: tlav",
        ")",
        "pause",
        "",
    ])


def run_update(quiet: bool = False) -> bool:
    """`tlav update`: install now. True when it finished here."""
    if not quiet:
        print("  Getting the newest Tlav...")
    if install_latest(quiet=quiet):
        return True
    if os.name == "nt":
        # couldn't replace the files while Tlav runs: finish in a small window after it exits
        script = Path(tempfile.gettempdir()) / "tlav-update.cmd"
        script.write_text(windows_script(sys.executable, source()), encoding="utf-8")
        subprocess.Popen(["cmd", "/c", str(script)], creationflags=0x00000010, close_fds=True)
        print("  A small window is finishing the update. When it says it's done, type `tlav` again.")
        return False
    print("  The update didn't finish. Check your internet connection and run `tlav update` again.")
    return False

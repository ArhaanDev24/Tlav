"""Deleting models (`tlav remove`) and removing Tlav completely (`tlav uninstall`).

Only Tlav's own files are touched: the models it downloaded or built, the AI engine it
compiled, its chats and settings, its startup services, the `tlav` command the installer
created and the PATH entry the Windows installer added. Python is left alone.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from . import config, server, ui

# Everything Tlav itself creates inside its home folder.
OWN_ENTRIES = ("models", "runtime", "venv", "bin", "web", "studio", "chats", "chat_history", "state.json",
               "discovered.json", "media_models.json", "catalog.json", "server.log", "compress.log", "switcher.log", ".updating",
               "worker_cache", "chat_key", "service-server.log", "service-worker.log",
               "engine.pid", "engine.exit", "keeper.log",     # the keeper's files
               "llib",                                         # Tlav LLIB: its tools, downloads and work
               "webtools", "web_search.json",                  # /read and /search: their tools and the search key
               "state.lock", "apps", "apps.json", "apps.lock",                            # models your own apps run (tlav api)
               "skills",                                       # the person's own skills
               "hands", "hands.log",                           # Tlav Hands: its browser window's own profile, and what it did
               "flows", "flows.log", "flows.lock", "service-flows.log",             # Tlav Workflows: the workflows, their runs and keys
               "checksums.json")                               # what each download was checked against


def _home() -> Path:
    """Tlav's folder, without creating it (config.home() would make it again)."""
    return Path(os.environ.get("TLAV_HOME") or Path.home() / ".tlav").expanduser()


_ANYONES = ("models", "venv", "bin", "web", "studio", "chats", "skills", "apps", "runtime", "server.log")     # names a person's folder may have too


def _ours() -> bool:
    """Is that folder really Tlav's? TLAV_HOME can point anywhere, and names like "models" or "bin" in a folder Tlav
    never used are someone's own work."""
    home = _home()
    return home == Path.home() / ".tlav" or _installed_here() \
        or any((home / n).exists() for n in OWN_ENTRIES if n not in _ANYONES) \
        or any((home / n).exists() for n in ("bin/tlav.cmd", "venv/bin/tlav", "venv/Scripts/tlav.exe", "studio/index.html", "web/tlav.json"))


def _size(p: Path) -> int:
    try:
        if p.is_symlink() or p.is_file():
            return p.lstat().st_size
        return sum(f.lstat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
    except OSError:
        return 0


def gb(n: int) -> str:
    if n < 1024 ** 2:
        return "under 1 MB"
    return f"{n / 1024 ** 3:.2f} GB" if n >= 1024 ** 3 * 0.1 else f"{n / 1024 ** 2:.0f} MB"


# ------------------------------------------------------------------ models

class ModelFile:
    """One downloaded or built model, with the helper files that belong to it."""

    def __init__(self, path: Path):
        self.path = path
        self.label = ""                     # a picture/voice/... model: its name and what it makes
        self.aliases: List[str] = []
        if path.is_dir():                   # a model that makes things: a folder of files
            from . import media
            m = media.by_id(path.name)
            self.label = f"{m.name} ({media.kind_of(m.kind).label.lower()})" if m else path.name
            self.aliases = [path.name]
            self.extras, self.unfinished, self.size = [], bool(m and not m.present()), _size(path)
            return
        stem = path.name[:-len(".gguf")] if path.name.endswith(".gguf") else path.name.split(".gguf")[0]
        # importance matrices Tlav built for it, and an unfinished download of it
        self.extras = [p for pat in (".imatrix*", ".logits*", ".partial.*", ".new.partial*", ".gguf.damaged") for p in path.parent.glob(stem + pat)
                       if p != path]
        part = path.with_name(path.name + ".part")
        if part.exists() and part != path:
            self.extras.append(part)
        self.unfinished = path.name.endswith(".part")
        self.size = sum(_size(p) for p in [path] + self.extras)

    @property
    def name(self) -> str:
        if self.label:
            return self.label
        return self.path.name[:-len(".part")] if self.unfinished else self.path.name

    def attach(self, extra: Path, count: bool = True) -> None:
        self.extras.append(extra)
        self.size += _size(extra) if count else 0


def _projector_base(p: Path) -> str:
    """'mmproj-Qwen_Qwen3.5-9B-f16.gguf' -> 'Qwen_Qwen3.5-9B' (the model it lets look at pictures)."""
    import re
    return re.sub(r"[-_.](f16|bf16|f32|q8_0)$", "", p.name[len("mmproj-"):-len(".gguf")], flags=re.I)


def _without_size(p: Path) -> str:
    """'Qwen_Qwen3.5-9B-Q4_K_M.gguf' -> 'qwen_qwen3.5-9b': the model, whatever its compression."""
    import re
    return re.sub(r"[-_.](?:ud-)?(?:i?q\d\w*|b?f16|f32)$", "", p.name.split(".gguf")[0], flags=re.I).lower()


def _changed_copy(name: str) -> bool:
    """Someone's changed copy by its name: the original's picture part isn't its own."""
    import re
    return bool(re.search(r"abliterat|uncensor|heretic|merge|distill|finetune", name, re.I))


def model_files() -> List[ModelFile]:
    d = _home() / "models"
    if not d.is_dir():
        return []
    by_name = lambda p: p.name.lower()      # the same A-Z order on every system
    finished = sorted((p for p in d.glob("*.gguf") if ".imatrix" not in p.name and ".partial." not in p.name
                       and not p.name.lower().startswith("mmproj")), key=by_name)
    names = {p.name for p in finished}
    parts = sorted((p for p in d.glob("*.gguf.part") if p.name[:-len(".part")] not in names), key=by_name)
    files = [ModelFile(p) for p in finished + parts]
    # a chat model's picture part goes with it (listed and deleted together)
    for proj in sorted(d.glob("mmproj*.gguf"), key=by_name):
        base = _projector_base(proj)
        # every size of that model uses the one picture part (its size is counted once)
        owners = [f for f in files if base and _without_size(f.path) == base.lower()] or \
            [f for f in files if base and f.path.name.startswith(base) and not _changed_copy(f.path.name[len(base):])][:1]
        for k, f in enumerate(owners):
            f.attach(proj, count=k == 0)
        if not owners:
            files.append(ModelFile(proj))
    made = d / "media"
    if made.is_dir():
        files += [ModelFile(p) for p in sorted(made.iterdir(), key=by_name) if p.is_dir() and not p.name.startswith(".")]
    return files


def _active_paths() -> Tuple[Optional[str], Optional[str]]:
    act = config.load_state().get("active") or {}
    return act.get("path"), act.get("draft_path")


def match(files: List[ModelFile], wanted: str) -> List[ModelFile]:
    """A number from the list, a file name, or part of one (case and -/_/space don't matter)."""
    if wanted.isdecimal() and 1 <= int(wanted) <= len(files):
        return [files[int(wanted) - 1]]
    if wanted.isdecimal():
        return []                 # a number that isn't in the list: "0" is in nearly every model's name
    norm = lambda s: s.lower().replace("_", "-").replace(" ", "-")
    names = lambda f: [f.name] + f.aliases
    exact = [f for f in files if any(norm(n) == norm(wanted) for n in names(f))]
    return exact or [f for f in files if any(norm(wanted) in norm(n) for n in names(f))]


def role(f: ModelFile) -> str:
    """'in use' for what `tlav` opens, 'set up' for the other kind (chat or studio), and so on."""
    active, draft = _active_paths()
    state = config.load_state()
    studio = (state.get("studio") or {}).get("id")
    opens_studio = state.get("mode") == "studio" and studio
    if f.unfinished:
        return "unfinished download"
    if str(f.path) == active:
        return "set up" if opens_studio else "in use"
    if f.label and f.path.name == studio:
        return "in use" if opens_studio else "set up"
    return "speed helper" if str(f.path) == draft else ""


def describe(files: List[ModelFile]) -> None:
    for i, f in enumerate(files, 1):
        tag = role(f)
        num = ui.c(ui.DIM, f"{i:>2}") if ui.ON else f"{i:>2}"
        print(f"  {num}  {f.name:<52} {gb(f.size):>9}  {ui.c(ui.ORANGE, tag) if (tag and ui.ON) else tag}")


def delete_models(chosen: List[ModelFile]) -> int:
    """Delete these models. If the one in use goes, stop it and forget it. Returns bytes freed."""
    import shutil
    active, draft = _active_paths()
    paths = {str(f.path) for f in chosen}
    state = config.load_state()
    studio = (state.get("studio") or {}).get("id")
    gone_studio = any(f.label and f.path.name == studio for f in chosen)
    if active in paths and state.get("mode") != "studio" or gone_studio and state.get("mode") == "studio":
        server.stop()                  # also one that is still loading
    # a picture part another size of the model uses stays
    needed = {str(p) for f in model_files() if str(f.path) not in paths for p in f.extras}
    freed, busy = 0, []
    for f in chosen:
        for p in [f.path] + [e for e in f.extras if str(e) not in needed]:
            n = _size(p)
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                freed += n
            except FileNotFoundError:
                pass
            except OSError:  # Windows: a program still has it open
                busy.append(p.name)
    if busy:
        raise RuntimeError("Some files are in use and were not deleted: " + ", ".join(busy)
                           + ". Run `tlav stop`, close any chat using them, then try again.")
    if gone_studio:
        config.save_state(studio=None, studio_running=None, studio_args=None, mode="chat")
    state = config.load_state()
    act = state.get("active")
    if act and act.get("path") in paths:
        config.save_state(active=None)
    elif act and act.get("draft_path") in paths:
        act["draft_path"] = None
        config.save_state(active=act)
    return freed


# ------------------------------------------------------------------ uninstall

def _installed_here() -> bool:
    """Is the running `tlav` the installer's copy inside Tlav's folder?"""
    try:
        return Path(sys.prefix).resolve().is_relative_to(_home().resolve())  # type: ignore[attr-defined]
    except AttributeError:  # Python < 3.9
        try:
            Path(sys.prefix).resolve().relative_to(_home().resolve())
            return True
        except ValueError:
            return False
    except OSError:
        return False


def _launcher() -> Optional[Path]:
    """~/.local/bin/tlav, if it's the installer's link into Tlav's folder."""
    link = Path.home() / ".local" / "bin" / "tlav"
    if not link.is_symlink():
        return None
    target = Path(os.readlink(str(link)))
    try:
        target.relative_to(_home())
        return link
    except ValueError:
        return link if not target.exists() and "tlav" in str(target) else None


def plan() -> List[Tuple[str, List[Path], int]]:
    """What `tlav uninstall` would remove: (label, paths, bytes)."""
    home = _home()
    out = []
    if not _ours():
        return out
    models = home / "models"
    if models.exists():
        # the downloads' checksums go (or stay) with the models
        sums = [home / "checksums.json"] if (home / "checksums.json").exists() else []
        out.append(("Models", [models] + sums, _size(models) + sum(_size(p) for p in sums)))
    if (home / "runtime").exists():
        out.append(("AI engine (llama.cpp built for this PC)", [home / "runtime"], _size(home / "runtime")))
    if (home / "worker_cache").exists():
        out.append(("Model parts kept for the main computer (cluster helper)", [home / "worker_cache"],
                    _size(home / "worker_cache")))
    data = [home / n for n in ("chats", "chat_history", "web", "studio", "state.json", "discovered.json", "catalog.json",
                                "media_models.json", "chat_key", "web_search.json", "server.log", "compress.log", "switcher.log",
                                "service-server.log", "service-worker.log", "service-flows.log", "keeper.log", "skills", "hands", "hands.log", "flows", "flows.log", "apps", "apps.json")
            if (home / n).exists()]
    if data:
        out.append(("Chats, " + ("your workflows, " if (home / "flows").exists() else "") + ("your own skills, " if (home / "skills").exists() else "") + "settings and logs", data, sum(_size(p) for p in data)))
    if (home / "llib").exists():
        out.append(("LLIB: its tools, downloads and training", [home / "llib"], _size(home / "llib")))
    if (home / "webtools").exists():
        out.append(("Web tools (for /read and /search)", [home / "webtools"], _size(home / "webtools")))
    prog = [home / n for n in ("venv", "bin") if (home / n).exists()]     # bin: the Windows tlav.cmd
    link = _launcher()
    if link:
        prog.append(link)
    if prog:
        out.append(("The tlav program", prog, sum(_size(p) for p in prog)))
    return out


def _remove_services() -> List[str]:
    from . import service
    done = []
    for role in ("server", "worker", "flows"):
        try:
            if os.name == "nt":
                q = subprocess.run(["schtasks", "/Query", "/TN", f"Tlav-{role}"], capture_output=True)
                if q.returncode != 0:
                    continue
            else:
                paths = service._paths(role)
                if not any(Path(p).exists() for p in paths.values()):
                    continue
            done.append(service.uninstall(role))
        except Exception:  # noqa: BLE001 - never let a service problem stop the uninstall
            pass
    return done


def _windows_path_cleanup(*folders: Path) -> bool:
    """Take Tlav's folders off the user's PATH (the Windows installer put them there)."""
    try:
        import winreg  # type: ignore
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as k:
            value, kind = winreg.QueryValueEx(k, "Path")
            parts = [p for p in value.split(";") if p and Path(p.rstrip("\\/")) not in folders]
            if len(parts) == len([p for p in value.split(";") if p]):
                return False
            winreg.SetValueEx(k, "Path", 0, kind, ";".join(parts))
        try:  # tell open programs the PATH changed
            import ctypes
            ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 1000, None)
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def uninstall(keep_models: bool = False) -> List[str]:
    """Remove Tlav. Returns notes for the user."""
    home = _home()
    if not _ours():
        return [f"{home} isn't Tlav's folder (TLAV_HOME points there): nothing in it was touched."]
    notes = []
    from . import switcher
    from .flows import app as flows
    from .hands import app as hands
    for end in (flows.quit_running, hands.quit_running, switcher.stop):
        try:
            end()
        except Exception:  # noqa: BLE001 - never let it stop the uninstall
            pass
    try:
        from . import apps
        if apps.stop_all():
            notes.append("Stopped the models your apps were running (tlav api).")
    except Exception:  # noqa: BLE001
        pass
    if server.stop():                      # also one that is still loading, or doesn't answer
        notes.append("Stopped the running model.")
    notes += _remove_services()

    keep = {"models", "checksums.json"} if keep_models else set()       # (`tlav verify` needs the checksums)
    running_inside = _installed_here()
    later = []  # Windows can't delete the program that is running right now
    for name in OWN_ENTRIES:
        p = home / name
        if name in keep or not (p.exists() or p.is_symlink()):
            continue
        if name == "venv" and running_inside and os.name == "nt":
            later.append(p)
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except OSError:
                pass

    link = _launcher()
    fish = Path.home().joinpath(".config/fish/conf.d/tlav.fish")       # the installer's PATH line for fish
    for p in ([link] if link else []) + ([fish] if link and fish.is_file() else []):
        try:
            p.unlink()
        except OSError:
            pass
    if os.name == "nt" and _windows_path_cleanup(home / "venv" / "Scripts", home / "bin"):
        notes.append("Removed Tlav from your PATH.")

    # The default folder is entirely Tlav's; a custom TLAV_HOME only loses Tlav's own files.
    default = home == (Path.home() / ".tlav")
    if not keep_models and not later and home.exists():
        if default:
            shutil.rmtree(home, ignore_errors=True)
        else:
            try:
                home.rmdir()
            except OSError:
                pass
    if later:
        # finish once this program has exited (a few seconds), in the background
        target = home if (default and not keep_models) else later[0]
        subprocess.Popen(f'cmd /c ping 127.0.0.1 -n 4 >nul & rmdir /s /q "{target}"', shell=True,
                         creationflags=0x00000008 | 0x00000200, close_fds=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        notes.append("The last files are deleted a few seconds after this window returns to the prompt.")
    if keep_models:
        notes.append(f"Your models were kept in {home / 'models'}.")
    if not running_inside:
        notes.append("This tlav was installed with pip, not the installer. Finish with:  pip uninstall tlav")
    return notes

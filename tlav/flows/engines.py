"""The AI models the steps need, awake at the right moment: for reading, seeing, listening, speaking and painting.

An old computer hasn't the memory for all of them. So the chat's model is used when it's open and can do the job (it is
never closed), small helpers may stay beside a big model when there's room, and two big ones never run together. When
other programs hold the memory, the run waits and says so, instead of making the computer crawl.
"""

import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import apps, config, server
from .steps import Again, StepError, Until

NAME = "tlav-flows"              # Workflows' own engines: this one reads (and sees), "tlav-flows-voice" speaks...
QUIET = 600                      # seconds without a step that needs them until they stop
WAITS = 7200                     # this long a run waits for memory
KEEP = 1.0                       # GB that stay free beside the models
BIG = 2.2                        # two models above this never run together
ONE = ["-np", "1", "--cache-ram", "0"]          # one question at a time, and no store of old ones: 1.5 GB less
TOOLS = ("scan", "listen", "voice", "pictures")
DOES = {"chat": "read and write", "see": "look at pictures", "scan": "read photos and scans", "listen": "write down speech", "voice": "read aloud", "pictures": "make pictures"}


class Missing(StepError):
    """The model for this isn't on this computer yet."""

    def __init__(self, kind: str, words: str):
        super().__init__(words)
        self.kind = kind


class Tool:
    """A running engine that isn't for chatting."""

    def __init__(self, url: str, m: Any, headers: Optional[dict] = None):
        self.url, self.m, self.headers = url, m, headers or {}


def name_of(kind: str) -> str:
    return NAME if kind in ("chat", "see") else f"{NAME}-{kind}"


def seeing() -> List[Tuple[Path, Path]]:
    """The downloaded chat models that have their picture part: the chat's own first, then the biggest."""
    from .. import remove
    active = (config.load_state().get("active") or {}).get("path")
    out = []
    for f in remove.model_files():
        part = next((e for e in f.extras if e.name.lower().startswith("mmproj") and e.suffix == ".gguf"), None)
        if part and not f.label and not f.unfinished:
            out.append((f.path, part))
    return sorted(out, key=lambda x: (str(x[0]) != active, -x[0].stat().st_size))


def tools(kind: str) -> list:
    """The downloaded models of this kind that fit this computer, best first."""
    from .. import hardware, media, planner
    hw = hardware.detect()
    got = [media.by_id(m.id) for m in media.ranked(kind, hw, planner.system_ram_budget_gb(hw))]
    return [m for m in got if m and m.present()]


def _page() -> Path:
    """The engines want a page to serve. Workflows has its own, so theirs says nothing."""
    d = config.home() / "flows" / "engine"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "index.html"
    if not p.exists():
        p.write_text("<!doctype html><title>Tlav</title>An engine of Tlav Workflows.", encoding="utf-8")
    return p


class Engines:
    def __init__(self, say: Callable[[str], None] = lambda t: None, now: Callable[[], float] = time.time):
        self.say, self.now = say, now
        self.lock, self.asking = threading.RLock(), threading.Lock()
        self.used: Dict[str, float] = {}              # when each of the own ones was needed last
        self.getting: Optional[dict] = None           # the download under way
        self.failed: Dict[str, str] = {}              # why the last download of a kind didn't work

    # what runs

    def mine(self) -> Dict[str, dict]:
        """Workflows' own engines that were started, also by a Workflows that was cut off."""
        return {n: r for n, r in apps._load().items() if n == NAME or n.startswith(NAME + "-")}

    def _open_chat(self, kind: str):
        """The engine the person has open, when it can do this."""
        from ..hands.loop import Model
        st, state = server.status(), config.load_state()
        if not st["running"]:
            return None
        making = state.get("studio_running")
        if making:
            from .. import media
            m = media.by_id(making)
            if kind == "listen" and m and m.kind == kind:
                return Model(st["url"], 8192)
            return Tool(st["url"], m, server.headers()) if m and m.kind == kind else None
        if kind in TOOLS or not st.get("ctx"):
            return None
        if kind == "see" and not ((server.get_json(st["url"] + "/props") or {}).get("modalities") or {}).get("vision"):
            return None
        return Model(st["url"], int(st["ctx"]))

    def _awake(self, kind: str):
        """One of the own ones, when it still runs."""
        from ..hands.loop import Model
        n = name_of(kind)
        rec = self.mine().get(n)
        if not rec or kind == "see" and "--mmproj" not in (rec.get("more") or []):
            return None
        row = apps.status(n)[0]
        if not row.get("running"):
            return None
        if kind in TOOLS:
            from .. import media
            m = media.by_id(rec.get("media") or "")
            return self._tool(row["url"], m) if m else None
        return Model(row["url"], int(row["ctx"]), {})

    # memory

    def _room(self, need: float, name: str, what: str, began: float) -> None:
        """Make room for a model that needs this many GB: the own ones that aren't needed now go first. Still not enough:
        the run waits."""
        others = sorted((n for n in self.mine() if n != name), key=lambda n: self.used.get(n, 0))
        for n in list(others):
            size = self.mine()[n].get("need", 0)
            if need > BIG and size > BIG:
                apps.stop(n)
                others.remove(n)
        while True:
            total, free = apps.free_ram_gb()
            if not total or free - need >= KEEP or not others and free - need >= .2:
                return
            if not others:
                break
            apps.stop(others.pop(0))
        words = f"There isn't enough free memory to {what} right now: it needs about {need:.1f} GB, and {free:.1f} GB is free."
        if self.now() - began > WAITS:
            raise Again(words + " Close other programs, then try again.")
        words += " The chat is open and holds a part of it." if server.status()["running"] else " Other programs hold the rest."
        raise Until(self.now() + 60, words + " It goes on by itself when there's room.")

    # starting

    def get(self, kind: str, began: Optional[float] = None, stopped: Callable[[], bool] = lambda: False, also: Tuple[str, ...] = ()):
        """The engine that does this. also: what else the workflow needs, so that one model is started for both."""
        with self.lock:
            n = name_of(kind)
            self.used[n] = self.now()
            got = self._open_chat(kind) or self._awake(kind)
            if got:
                return got
            began = self.now() if began is None else began
            try:
                if kind in TOOLS:
                    got = self._start_tool(kind, began, stopped)
                elif kind == "see":
                    got = self._start_seeing(began, stopped)
                else:
                    got = self._start_chat(began, stopped, "see" in also)
            except (apps.ApiError, RuntimeError, OSError) as e:
                if stopped():
                    raise StepError("Stopped.") from None
                raise Again(str(e)) from None
            self.used[n] = self.now()
            return got

    def _start_chat(self, began, stopped, see):
        from ..hands.app import which_model
        from ..hands.loop import Model
        row = which_model()
        if not row:
            raise Missing("chat", "There's no AI model on this computer yet. Get one first: tlav setup")
        if see and any(str(p) == row["path"] for p, _part in seeing()):
            try:
                return self._start_seeing(began, stopped)
            except (Until, Again, StepError, apps.ApiError):          # not enough room for both: reading alone needs less
                if stopped():
                    raise
        for n in self.mine():                              # (a helper isn't worth a slow reader)
            if n != NAME and apps.preflight(Path(row["path"]), 8192)["level"] != "ok":
                apps.stop(n)
        self.say("Waking up " + row["name"] + ". That can take a minute.")
        for ctx in (8192, 4096):
            try:
                got = apps.start(row["path"], NAME, ctx=ctx, more=list(ONE), stopped=stopped)
                return Model(got["url"], ctx, {})
            except apps.ApiError as e:
                if e.code != "not_enough_memory" or ctx == 4096:
                    raise
        raise Again("The AI model didn't start.")

    def _start_seeing(self, began, stopped):
        from ..hands.loop import Model
        rows = seeing()
        if not rows:
            raise Missing("see", "The AI on this computer can't look at pictures yet. It needs one more file for that: open this step to get it.")
        fits = []
        for path, part in rows:
            check = apps.preflight(path, 8192)
            if check["level"] != "too_big":
                fits.append((check["ram_need_gb"] + part.stat().st_size / 1024 ** 3 + .3, path, part))
        if not fits:
            raise StepError("No model that can look at pictures fits into the memory of this computer.")
        rec = self.mine().get(NAME)
        if rec:                                             # its place is taken by the one that only reads
            apps.stop(NAME)
        # the first that has room (the own helpers can go); if none has, wait for the smallest
        free = apps.free_ram_gb()[1] + sum(r.get("need") or 0 for n, r in self.mine().items() if n != NAME)
        need, path, part = next((f for f in fits if free - f[0] >= KEEP), None) or min(fits)
        self._room(need, NAME, "look at pictures", began)
        self.say(f"Waking up {path.stem}, which can look at pictures. That can take a minute.")
        got = apps.start(str(path), NAME, ctx=8192, more=ONE + ["--mmproj", str(part)], stopped=stopped)
        self._note(NAME, need=round(need, 2))
        return Model(got["url"], 8192, {})

    def _start_tool(self, kind, began, stopped):
        from .. import engines as music, hardware, media, runtime
        ms = tools(kind)
        if not ms and kind == "scan" and seeing():                # the chat's model can read them alone
            return self._open_chat("see") or self._awake("see") or self._start_seeing(began, stopped)
        if not ms:
            raise Missing(kind, f"There's no model on this computer that can {DOES[kind]} yet. Open this step to get one.")
        m, hw = ms[0], hardware.detect()
        if m.engine == "llama" and runtime.is_llamafile():
            raise StepError(f"This computer uses the universal AI engine, which can't {DOES[kind]}.")
        exe = media.find_sd() if m.engine == "sd" else music.find(m.engine) if m.engine in music.ENGINES else runtime.find("llama-server")
        if not exe:
            raise Missing(kind, f"The engine to {DOES[kind]} isn't there yet. Open this step to get it.")
        n, need = name_of(kind), media.ram_need(m, hw)
        self._room(need, n, DOES[kind], began)
        self.say(f"Waking up {m.name}. That can take a minute.")
        made, page = config.home() / "flows" / "made", _page()
        made.mkdir(parents=True, exist_ok=True)
        (m.folder() / "made").mkdir(exist_ok=True)

        def args(port: int) -> List[str]:
            a = media.engine_args(m, hw, page, "127.0.0.1", port)
            if "--output-dir" in a:                         # (not among the pictures the person made)
                a[a.index("--output-dir") + 1] = str(made)
            return a
        main = m.local(m.files[0])
        rec = {"model": m.name, "path": str(main), "ctx": None, "media": m.id, "need": round(need, 2)}
        if m.engine == "sd":
            rec["health"] = media.ready_path(m)
        old = self.mine().get(n)
        if old:
            apps.stop(n)
        got = apps.launch(n, exe, args, rec, lambda url: media.is_ready(url, m), stopped=stopped)
        return self._tool(got["url"], m)

    @staticmethod
    def _tool(url: str, m):
        """One that answers questions about a picture or a sound is asked like the chat."""
        from ..hands.loop import Model
        return Model(url, 8192, {}) if m.kind in ("scan", "listen") else Tool(url, m)

    def _note(self, name: str, **kw) -> None:
        with config.file_lock("apps.lock", wait=30, stale=30):
            data = apps._load()
            if name in data:
                data[name].update(kw)
                apps._save(data)

    # stopping

    def rest(self, busy: bool = False, force: bool = False) -> None:
        """Engines nobody needs give their memory back: after a while, or at once when the chat was opened."""
        have = self.mine()
        if not have or busy and not force:
            return
        if not self.lock.acquire(blocking=force):
            return
        try:
            chat = not force and server.status()["running"]
            for n in have:
                if force or chat and n == NAME or self.now() - self.used.get(n, 0) > QUIET:
                    apps.stop(n)
        finally:
            self.lock.release()

    # getting a model that isn't there yet

    def there(self, kind: str) -> bool:
        """Can this computer do it already? (Nothing is looked up on the internet.)"""
        if kind == "chat":
            from ..hands.app import which_model
            return which_model() is not None
        if kind == "see":
            return bool(seeing())
        from .. import media
        ready = tools(kind)
        if kind == "scan":
            return bool(ready)
        return bool(ready) and (ready[0].engine != "sd" or bool(media.find_sd()))

    def offer(self, kind: str) -> Optional[dict]:
        """None: this computer can do it. Else what would have to be downloaded, for the person to decide."""
        from .. import hardware, media, planner, runtime
        if kind == "chat":
            return None if self.there(kind) else {"kind": kind, "can": False, "words": "There's no AI model on this computer yet. Get one with:  tlav setup"}
        busy = self.getting if self.getting and self.getting["kind"] == kind else None
        base = {"kind": kind, "does": DOES[kind], "getting": dict(busy) if busy else None, "failed": self.failed.get(kind, "")}
        if self.there(kind):
            return None
        if kind == "see":
            return dict(base, **self._picture_part())
        hw, ready = hardware.detect(), tools(kind)
        if runtime.is_llamafile() and kind != "pictures":
            return dict(base, can=False, words=f"This computer uses the universal AI engine, which can't {DOES[kind]}.")
        ms = ready or media.ranked(kind, hw, planner.system_ram_budget_gb(hw))
        if not ms:
            return dict(base, can=False, words=f"To {DOES[kind]}, a computer needs about {media.too_small(kind, hw):.0f} GB of free memory at least. This one hasn't enough.")
        m = ms[0]
        return dict(base, can=True, id=m.id, name=m.name, about=m.about, gb=0.1 if ready else round(m.download_gb, 1), time=media.say_time(media.first_seconds(m, hw)), unit=media.kind_of(kind).unit)

    def _picture_part(self) -> dict:
        """The one file that lets the chat's model look at pictures, where its publisher has it."""
        from .. import hub
        from ..hands.app import which_model
        row = which_model()
        if not row:
            return {"can": False, "words": "There's no AI model on this computer yet. Get one with:  tlav setup"}
        file = Path(row["path"]).name
        repo = next((r.get("repo") for k, r in hub.checksum_records().items() if isinstance(r, dict) and r.get("repo") and k.rsplit("/", 1)[-1] == file), None)
        try:
            part = hub.find_mmproj(hub.list_files(repo)) if repo else None
            size = hub.file_size(repo, part) if part else None
        except (OSError, ValueError):
            return {"can": False, "words": "Tlav can't look for the file it needs: is this computer online?"}
        if not part or not size:
            return {"can": False, "words": f"{row['name']} can't look at pictures. Get a model that can, with:  tlav setup"}
        return {"can": True, "id": f"{repo}/{part}", "repo": repo, "file": part, "name": f"The picture part of {row['name']}", "about": "lets the AI you already have look at pictures", "gb": round(size / 1024 ** 3, 1), "time": "", "unit": ""}

    def fetch(self, kind: str, done: Callable[[], None] = lambda: None) -> dict:
        """Start downloading what `offer` offered (only when the person pressed the button)."""
        with self.asking:
            if self.getting:
                raise StepError("Another model is being downloaded. One at a time.")
            o = self.offer(kind)
            if not o:
                return {}
            if not o["can"]:
                raise StepError(o["words"])
            if shutil.disk_usage(config.home()).free < (o["gb"] + 1) * 1024 ** 3:
                raise StepError(f"There isn't enough room on the disk: it needs {o['gb'] + 1:.0f} GB.")
            self.failed.pop(kind, None)
            self.getting = {"kind": kind, "name": o["name"], "done": 0, "total": 0, "words": "Getting ready"}

        def go():
            from ..cli import friendly_error
            try:
                self._fetch(kind, o)
            except (Exception, SystemExit) as e:  # noqa: BLE001 - said on the page, in plain words
                self.failed[kind] = friendly_error(e)
            finally:
                self.getting = None
                done()
        threading.Thread(target=go, daemon=True, name="flows-fetch").start()
        return dict(self.getting or {})

    def _fetch(self, kind: str, o: dict) -> None:
        from .. import hardware, hub, media, planner, runtime

        def news(d, total, _speed=0):
            if self.getting:
                self.getting.update(done=d, total=total, words="Downloading")
        if kind == "see":
            hub.PROGRESS = news
            try:
                hub.download(o["repo"], o["file"], save_as=hub.mmproj_local_name(o["repo"], o["file"]), quiet=True)
            finally:
                hub.PROGRESS = None
            return
        hw = hardware.detect()
        m = media.by_id(o["id"])
        if m.engine == "sd" and not media.find_sd():
            self.getting["words"] = "Getting the engine for pictures"
            media.install_sd(hw)
        elif m.engine == "llama" and not runtime.find("llama-server"):
            runtime.install(hw)
        if not m.present():
            m = media.resolve(m, hw, planner.system_ram_budget_gb(hw)) or m
            media.download(m, news)
            media.remember_choice(m)

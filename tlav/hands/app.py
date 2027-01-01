"""The Hands page: `tlav hands` opens it in the browser.

A small server on this computer only, with a key in the page (like LLIB's app). One job runs at a time, in a thread;
the page asks for news, shows each step, and carries the person's yes, no and Stop back.
"""
import http.server
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional

from .. import __version__, config, server
from . import browser
from .desk import Desk
from . import places
from .files import FileError, Files, NotAllowed, folders, open_folder
from .light import Light
from .loop import MODES, Job, Model, ModelError

PAGE = Path(__file__).resolve().parent.parent / "web" / "hands.html"
PORT = 8979
NAME = "tlav-hands"              # Hands' own engine, when the chat isn't running
QUIET = 600                      # seconds without a job until that engine stops
LOG_LINES = 400


def engine_ready(name: str = NAME) -> Optional[Model]:
    """The chat that runs now, when there is one."""
    st = server.status()
    if st["running"] and st.get("ctx") and not config.load_state().get("studio_running"):       # (not the picture engine)
        return Model(st["url"], int(st["ctx"]))
    from .. import apps
    row = apps.status(name)[0]
    return Model(row["url"], int(row["ctx"]), {}) if row.get("running") else None


def which_model() -> Optional[dict]:
    """The model Hands would use: the chat's, else the biggest downloaded one that fits right now."""
    from .. import apps
    rows = apps.models()
    first = next((r for r in rows if r["chat_model"]), None)
    return first or next(iter(sorted(rows, key=lambda r: -r["size_gb"])), None)


def start_engine(say=lambda t: None, name: str = NAME) -> Model:
    from .. import apps
    row = which_model()
    if not row:
        raise ModelError("There's no AI model on this computer yet. Get one first: tlav setup")
    say("Waking up " + row["name"])
    for ctx in (8192, 4096):
        try:
            got = apps.start(row["path"], name, ctx=ctx)
            return Model(got["url"], ctx, {})
        except apps.ApiError as e:
            if e.code != "not_enough_memory" or ctx == 4096:
                raise ModelError(str(e)) from None
    raise ModelError("no model")


def small(name: str) -> bool:
    """A model too small to be good at this (the 40-job test: docs/GUIDE.md)."""
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*b(?![a-z])", name.lower().replace("_", " ").replace("-", " "))
    return bool(m) and float(m.group(1)) < 3.5


def last_job() -> Optional[dict]:
    """The newest job, for "Do it again" on the page."""
    try:
        lines = (config.home() / "hands" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines[-20:]):
        try:
            r = json.loads(line)
            return {"job": str(r["job"]), "where": r.get("where") if r.get("where") in ("files", "web") else "files"}
        except (ValueError, KeyError, TypeError):
            continue
    return None


class App:
    def __init__(self, port: int = PORT):
        self.key, self.port = secrets.token_urlsafe(24), port
        self.job: Optional[Job] = None
        self.thread: Optional[threading.Thread] = None
        self.events: List[dict] = []
        self.lock, self.starting = threading.Lock(), threading.Lock()
        self.light: Optional[Light] = None
        self.looked = time.time()                  # when a page last asked for news
        self.used = self.asked = time.time()
        self.own_engine, self.files, self.step, self.web = False, None, 0, None
        self.shot: Optional[bytes] = None           # what the browser window looks like now (kept in memory only)
        self.now = ("", "")                         # what it does, and why

    # what the page is told

    def add(self, e: dict) -> None:
        if e.get("ev") == "view" and "shot" in e:          # the picture itself is fetched on its own
            self.shot, e["shot"] = e["shot"], bool(e["shot"])
        with self.lock:
            e["id"] = len(self.events)
            e["t"] = round(time.time(), 1)
            self.events.append(e)
        self._light(e)

    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def state(self) -> dict:
        row, st = which_model(), server.status()
        from .. import online
        chat = server.browser_url(st["url"]) if st["running"] and st.get("url") else ""
        return {"version": __version__, "last": last_job(), "chat": chat, "browser": bool(browser.installed()), "online": online.allowed() is True,
                "model": row["name"] if row else "", "small": bool(row) and small(row["name"]), "awake": bool(st["running"] and st.get("ctx")) or self.own_engine,
                "mode": config.load_state().get("hands_mode") if config.load_state().get("hands_mode") in ("ask", "auto") else "ask",
                "running": self.running(), "undo": bool(self.files and self.files.undo) and not self.running()}

    def news(self, after: int) -> dict:
        self.looked = time.time()
        with self.lock:
            evs = [e for e in self.events if e["id"] > after]
        return {"events": evs, "running": self.running(), "light": bool(self.light and self.light.on())}

    # the light

    def _light(self, e: dict) -> None:
        li, job = self.light, self.job
        if not li or not job:
            return
        kind = e.get("ev")
        if kind == "end":
            return li.show(state="off")
        if kind == "begin":
            self.now = (job.text, "")
        if kind == "step" and e.get("state") == "now":
            self.step += 1
            self.now = (e.get("label") or "", e.get("why") or job.text)
        base = {"mode": job.mode, "title": self.now[0], "job": self.now[1] or job.text, "step": self.step or 1}
        if kind == "step" and e.get("state") == "now":
            li.show(state="work", label=e.get("label"), at=e.get("at"), to=e.get("to"), **base)
        elif kind == "ask":
            more = [x.strip() for x in str(e.get("detail") or "").split("\n") if x.strip()]
            about = ("  ".join(more[:2]) + (f"  and {len(more) - 2} more" if len(more) > 2 else "")) if more else e.get("think") or "It needs your yes for this."
            li.show(state="wait", label="Waiting for you", at=e.get("at"), hover=True, stay=True, **dict(base, **({"question": e["text"], "about": about, "no": e["no"]} if e["kind"] == "approve" else {})))
        elif kind in ("thinking", "answered", "begin"):
            li.show(state="work", label="Thinking", stay=True, **base)

    def _guard(self, job: Job) -> None:
        """Nobody can see that Hands works (no light, and no page open)? Then it doesn't work."""
        while self.running() and self.job is job:
            if not (self.light and self.light.on()) and time.time() - self.looked > 12 and not job.waiting:
                self.add({"ev": "note", "text": "Nobody could see that Hands was working, so it stopped."})
                return job.stop()
            time.sleep(1)

    # a job

    def folders(self) -> dict:
        """Where Hands may go: the person's six, and what they added."""
        return {"own": [{"name": n, "path": str(p)} for n, p in folders().items()], "added": places.shown()}

    @staticmethod
    def unlisted(text: str) -> List[dict]:
        """Folders the job names with their whole path where Hands may not go yet: the person is asked before it starts, not in the middle."""
        f, out = Files(), []
        for p in places.named(text):
            try:
                f.path(str(p))
            except NotAllowed:
                out.append({"path": str(p), "no": places.why_not(p)})
            except FileError:
                continue
        return out[:3]

    def start(self, text: str, where: str, mode: str) -> Optional[str]:
        """Begin a job. Returns why not, or None."""
        from .. import online
        text = " ".join(str(text).split())
        if not text:
            return "Write what Hands should do."
        if where not in ("files", "web") or mode not in MODES:
            return "That option doesn't exist."
        if where == "web" and online.allowed() is not True:
            return "Hands may not go online yet."
        if where == "web" and not browser.installed():
            return "Hands needs Chrome, Edge, Brave or Chromium for jobs on the web."
        if where == "files" and not Files().roots:
            return "Hands found none of your folders (Desktop, Documents, Downloads...). Add one under Folders."
        with self.starting:
            if self.running():
                return "Hands is already working. Stop it first, or wait until it's done."
            if mode != "full":                     # full control is chosen anew for every job
                config.save_state(hands_mode=mode)
            with self.lock:
                self.events, self.shot = [], None
            self.files, self.step, self.looked = Files(), 0, time.time()
            self.job = Job(text, None, where, mode, self.files, self._browser, self.add, desk=Desk().warm() if where == "files" and server.has_screen() else None)
            self.thread = threading.Thread(target=self._work, args=(self.job,), daemon=True)
            self.thread.start()
        return None

    def _browser(self) -> browser.Browser:
        if self.web:
            self.web.close()
        self.web = browser.Browser(headless=not server.has_screen())
        return self.web

    def _work(self, job: Job) -> None:
        self.add({"ev": "begin", "text": job.text, "where": job.where, "mode": job.mode})
        if not (self.light and self.light.on()):
            self.light = Light(self.stop, lambda no, yes: self.job and self.job.answer(no, yes))
        threading.Thread(target=self._guard, args=(job,), daemon=True).start()
        try:
            job.model = engine_ready()
            if not job.model:
                self.add({"ev": "waking"})
                job.model = start_engine()
                self.own_engine = True
        except Exception as e:  # noqa: BLE001 - told on the page
            if job.desk:
                job.desk.close()                       # its helper program too
            self.add({"ev": "end", "end": "failed", "answer": str(e)[:400], "did": [], "undo": False, "seconds": 0})
            return
        end = job.run()
        self.used = time.time()
        self._log(job, end)

    def _log(self, job: Job, end: dict) -> None:
        """What was done, in words, for the person to look up later (never what was on a page or in a file)."""
        f = config.home() / "hands" / "log.jsonl"
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            old = f.read_text(encoding="utf-8").splitlines()[-LOG_LINES:] if f.exists() else []
            old.append(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M"), "job": job.text, "where": job.where, "option": job.mode, "end": end["end"], "did": end["did"][:60]}, ensure_ascii=False))
            f.write_text("\n".join(old) + "\n", encoding="utf-8")
        except OSError:
            pass

    def stop(self) -> None:
        if self.job:
            self.job.stop()

    def undo(self) -> dict:
        with self.starting:
            if self.running() or not self.files:
                return {"error": "Hands is still working."}
            return {"left": self.files.undo_all()}

    def close(self) -> None:
        self.stop()
        if self.thread:
            self.thread.join(5)
        if self.web:
            self.web.close()
        if self.light:
            self.light.close()
        self.rest(force=True)

    def rest(self, force: bool = False) -> None:
        """Stop the engine Hands started, when it's not needed any more."""
        if self.own_engine and (force or not self.running() and time.time() - self.used > QUIET):
            from .. import apps
            self.own_engine = False
            apps.stop(NAME)

    # the server

    def page(self) -> bytes:
        return PAGE.read_text(encoding="utf-8").replace("/*TLAV_HANDS*/null", json.dumps({"key": self.key, "version": __version__})).encode()

    def handler(self):
        app = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                for k, v in (("Content-Type", ctype), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                             ("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'")):
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _here(self) -> bool:
                """Called by this computer's own name? (A web page elsewhere can point a name of its own at 127.0.0.1.)"""
                if urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname in ("127.0.0.1", "localhost", "::1"):
                    return True
                self._send(403, {"error": "this computer only"})
                return False

            def _ok(self) -> bool:
                if not self._here():
                    return False
                origin = self.headers.get("Origin")
                if origin and origin not in (f"http://127.0.0.1:{app.port}", f"http://localhost:{app.port}"):
                    self._send(403, {"error": "this page only"})
                    return False
                if not secrets.compare_digest((self.headers.get("X-Tlav-Key") or "").encode(), app.key.encode()):
                    self._send(403, {"error": "reload the page"})
                    return False
                return True

            def do_GET(self):
                u = urllib.parse.urlsplit(self.path)
                if u.path == "/ping":
                    return self._send(200, {"hands": __version__}) if self._here() else None
                if u.path in ("/", "/index.html"):
                    return self._send(200, app.page(), "text/html; charset=utf-8") if self._here() else None
                app.asked = time.time()
                if u.path not in ("/api/state", "/api/events", "/api/view", "/api/folders", "/api/places"):
                    return self._send(404, {"error": "no such page"})
                if not self._ok():
                    return None
                try:
                    if u.path == "/api/view":
                        return self._send(200, app.shot, "image/jpeg") if app.shot else self._send(404, {"error": "no picture"})
                    if u.path == "/api/folders":
                        return self._send(200, app.folders())
                    if u.path == "/api/places":
                        return self._send(200, places.look((urllib.parse.parse_qs(u.query).get("path") or [""])[0]))
                    if u.path == "/api/state":
                        return self._send(200, app.state())
                    after = re.search(r"after=(-?\d+)", u.query)
                    return self._send(200, app.news(int(after.group(1)) if after else -1))
                except Exception as e:  # noqa: BLE001 - the page shows the reason
                    return self._send(500, {"error": str(e)[:300]})

            def do_POST(self):
                from .. import switcher
                if self.path == "/quit":              # `tlav stop` and `tlav hands stop`: they know this computer's secret
                    if not self._here():
                        return None
                    if secrets.compare_digest((self.headers.get("X-Tlav-Token") or "").encode(), switcher.token().encode()):
                        self._send(200, {"ok": True})
                        app.stop()
                        threading.Thread(target=self.server.shutdown, daemon=True).start()
                        return None
                    return self._send(403, {"error": "not allowed"})
                if not self._ok():
                    return None
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if 0 <= n <= 65536 else None
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    return self._send(400, {"error": "odd request"})
                try:
                    if self.path == "/api/folders":
                        do, path, change = body.get("do"), body.get("path"), body.get("change") is True
                        if do not in ("add", "change", "remove") or not isinstance(path, str):
                            return self._send(400, {"error": "odd request"})
                        try:
                            places.add(path, change) if do == "add" else places.update(path, change) if do == "change" else places.remove(path)
                        except places.PlaceError as e:
                            return self._send(409, {"error": str(e)})
                        return self._send(200, app.folders())
                    if self.path == "/api/start":
                        if body.get("where") == "files" and body.get("sure") is not True:
                            new = app.unlisted(str(body.get("text") or ""))
                            if new:
                                return self._send(200, {"ok": False, "folders": new})
                        why = app.start(body.get("text") or "", body.get("where") or "", body.get("mode") or "")
                        return self._send(409 if why else 200, {"error": why} if why else {"ok": True})
                    if self.path == "/api/answer":
                        reply = body.get("reply")
                        ok = app.job and (reply in (True, False, "all") or isinstance(reply, str)) and app.job.answer(body.get("no"), reply)
                        return self._send(200 if ok else 409, {"ok": bool(ok)})
                    if self.path == "/api/stop":
                        app.stop()
                        return self._send(200, {"ok": True})
                    if self.path == "/api/undo":
                        return self._send(200, app.undo())
                    if self.path == "/api/online":
                        from .. import online
                        online.allow(True)
                        return self._send(200, {"ok": True})
                    if self.path == "/api/show":
                        p = folders().get(str(body.get("folder")))
                        if p:
                            open_folder(p)
                        return self._send(200, {"ok": bool(p)})
                except (FileError, OSError, RuntimeError) as e:
                    return self._send(500, {"error": str(e)[:300]})
                return self._send(404, {"error": "no such thing"})
        return H


def _listen(app: App, port: int) -> http.server.ThreadingHTTPServer:
    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = os.name != "nt"          # (on Windows it would let two programs share the port)
    for p in range(port, port + 20):
        try:
            srv = Server(("127.0.0.1", p), app.handler())
            app.port = p
            return srv
        except OSError:
            continue
    raise RuntimeError(f"No free port near {port} for Hands.")


def running_at() -> Optional[int]:
    """The port of a Hands that already runs (its page is opened instead of a second one)."""
    port = config.load_state().get("hands_port")
    if not port:
        return None
    got = server.get_json(f"http://127.0.0.1:{port}/ping")
    return port if isinstance(got, dict) and got.get("hands") == __version__ else None


def quit_running() -> bool:
    """Close a Hands that runs (its light, its browser and its engine go too). True when there was one."""
    from .. import switcher
    port = config.load_state().get("hands_port")
    if not port:
        return False
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/quit", b"{}", {"X-Tlav-Token": switcher.token(), "Content-Type": "application/json"})
        with config.local_open(req, timeout=5) as r:
            if not json.load(r).get("ok"):
                return False
    except (OSError, ValueError):
        return False
    for _ in range(100):
        if config.load_state().get("hands_port") != port:
            break
        time.sleep(.1)
    return True


def in_background() -> str:
    """For the web chat's button: start Hands without a terminal (it closes itself when it isn't used). Returns its address."""
    there = running_at()
    if not there:
        kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
        with open(config.home() / "hands.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-m", "tlav", "hands", "--no-browser", "--quiet"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kw)
        for _ in range(300):
            there = running_at()
            if there or p.poll() is not None:
                break
            time.sleep(.1)
    if not there:
        raise RuntimeError("Hands didn't start. Type  tlav hands  in a terminal to see why.")
    return f"http://127.0.0.1:{there}/"


def run(port: int = PORT, open_browser: bool = True, quiet: bool = False) -> None:
    """Serve the page until Ctrl+C (quiet: started by the web chat's button, ends when nobody uses it)."""
    there = running_at()
    if there:
        url = f"http://127.0.0.1:{there}/"
        print(f"  Tlav Hands is already open at {url}")
        if open_browser and server.has_screen():
            server.open_browser(url)
        return
    app = App(port)
    srv = _listen(app, port)
    config.save_state(hands_port=app.port)
    url = f"http://127.0.0.1:{app.port}/"
    print(f"  Tlav Hands is running at {url}")
    print("  (This computer only. Ctrl+C here closes it, and stops whatever it's doing.)")
    if open_browser:
        if server.has_screen():
            server.open_browser(url)
        else:
            print("  " + server.no_screen_help(app.port, chat=False))

    def rest():
        while True:
            time.sleep(30)
            app.rest()
            if quiet and not app.running() and time.time() - max(app.asked, app.used) > 1200:
                srv.shutdown()
    threading.Thread(target=rest, daemon=True).start()
    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))      # `tlav stop`: the light and the browser go too
        except ValueError:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        srv.server_close()
        if config.load_state().get("hands_port") == app.port:
            config.save_state(hands_port=None)
        print("  Hands closed.")

"""Tlav Workflows' own local page: the board, the runs, and the questions. This computer only.

The same program also is what works in the background: it looks at the clock and the folders, and runs the steps.
"""

import http.server
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import __version__, config, server
from . import build, engines, examples, starts, store, values, web
from .engine import Engine, Plan, Refused
from .steps import KINDS, Ctx, StepError

PAGE = Path(__file__).resolve().parent.parent / "web" / "flows.html"
PORT = 8981
LOOK = 5.0                      # how often the folders and the clock are looked at
MOST = 4_000_000


def short(v: Any, n: int = 3000) -> Any:
    """A value for the page: long texts and lists only begin."""
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + "\u2026"
    if isinstance(v, list):
        return [short(x, 300) for x in v[:30]]
    if isinstance(v, dict):
        return {k: short(x, 300) if k != "_show" else {a: short(b, 6000) for a, b in x.items()} for k, x in list(v.items())[:40]}
    return v


class App:
    def __init__(self, port: int = PORT):
        self.port, self.key, self.page_seen = port, secrets.token_urlsafe(24), time.time()
        self.events: List[dict] = []
        self.count, self.bell = 0, threading.Condition()
        self.ais = engines.Engines(lambda words: self.tell({"what": "note", "words": words}))
        self.engine = Engine(tell=self.tell, model=lambda *a: self.model(*a), has=lambda kind: self.ais.there(kind))
        self.starts = starts.Starts(self.engine)
        self.bot = web.Bot(self.engine, self.starts.flows, self.tell)
        self.ended = threading.Event()
        self.quiet, self.shut = False, None             # quiet: started by the chat's button, ends when nobody needs it
        self.saving, self.building, self.unbuild = threading.Lock(), threading.Lock(), threading.Event()
        self._with_pc: Optional[bool] = None

    # what happens

    def tell(self, e: dict) -> None:
        with self.bell:
            self.count += 1
            self.events = (self.events + [dict(e, n=self.count)])[-500:]
            self.bell.notify_all()

    def news(self, after: int, wait: float = 20.0) -> dict:
        end = time.time() + wait
        with self.bell:
            if after > self.count:                       # a page from before a restart
                after = 0
            while self.count <= after and not self.ended.is_set():
                left = end - time.time()
                if left <= 0:
                    break
                self.bell.wait(left)
            return {"events": [e for e in self.events if e["n"] > after], "n": self.count}

    def model(self, kind: str = "chat", *a):
        return self.ais.get(kind, *a)

    def rest(self, force: bool = False) -> None:
        """Workflows' own engines aren't kept in memory when nobody needs them."""
        self.ais.rest(busy=bool(self.engine.at) or self.building.locked(), force=force)

    def work(self) -> None:
        self.engine.start()

        def look():
            while not self.ended.is_set():
                try:
                    self.starts.tick()
                except store.StoreError as e:
                    self.engine.trouble = str(e)
                self.rest()
                if self.quiet and self.shut and self.idle():
                    self.shut()
                    return
                self.ended.wait(LOOK)
        threading.Thread(target=look, daemon=True, name="flows-starts").start()

        def listen():
            wait = 3.0
            while not self.ended.wait(wait):
                wait = 3.0
                try:
                    if self.bot.needed():
                        self.bot.once(10)
                        wait = .1
                except StepError as e:                     # no internet, or the bot is gone: said on the page, tried again later
                    self.bot.trouble, wait = str(e), 60.0
                except store.StoreError:
                    wait = 60.0
        threading.Thread(target=listen, daemon=True, name="flows-telegram").start()

    def idle(self) -> bool:
        """No page open for a while, nothing switched on, and nothing under way."""
        return time.time() - self.page_seen > 1200 and not self.starts.flows() and not self.engine.runs.any_open()

    def close(self) -> None:
        self.ended.set()
        with self.bell:
            self.bell.notify_all()
        self.engine.close()
        self.rest(force=True)

    # what the page asks for

    def about(self, f: dict) -> dict:
        """One workflow for the start page."""
        runs = [{k: r[k] for k in ("id", "state", "made", "began", "ended", "words", "trying")} for r in self.engine.runs.list(f["id"], 14)] if not f.get("broken") else []
        bad = Plan(f).problems() if not f.get("broken") else []
        return dict(f, runs=runs, next=self.starts.next(f) if not f.get("broken") and not bad else None, note=self.starts.notes.get(f["id"], "") if f["on"] else "", problems=bad)

    def state(self) -> dict:
        from .. import online
        fs, st = [self.about(f) for f in store.flows()], server.status()
        for f in fs:
            f["steps"] = [{k: s[k] for k in ("id", "kind", "x", "y")} for s in f["steps"]]
        return {"flows": fs, "trouble": self.engine.trouble, "online": online.allowed() is True, "examples": examples.cards(), "n": self.count, "with_pc": self.with_pc(), "chat": server.browser_url(st["url"]) if st["running"] and st.get("url") else "", "keys": self.names(), "telegram": self.bot.state(), "last": self.engine.runs.list(n=8)}

    def flow(self, fid: str) -> dict:
        f = store.load_flow(fid)
        out = self.about(f)
        if any(s["kind"] in KINDS and KINDS[s["kind"]].ai for s in f["steps"]):
            from ..hands.app import small, which_model
            try:
                row = which_model()
            except (OSError, ValueError):
                row = None
            out["model"] = {"name": row["name"] if row else "", "small": bool(row and small(row["name"]))}
        need = sorted({e for s in f["steps"] if s["kind"] in KINDS for e in KINDS[s["kind"]].engines(s["set"])} - {"chat"})
        if need:
            out["missing"] = [e for e in need if not self.ais.there(e) and not (e == "scan" and self.ais.there("see"))]          # (the page asks for an offer)
        if "scan" in need and self.ais.there("scan") != self.ais.there("see"):
            out["better"] = "see" if self.ais.there("scan") else "scan"          # it works, and two different ones would be surer
        if any(s["kind"] == "called" for s in f["steps"]):
            out["call"] = f"http://127.0.0.1:{self.port}/call/{fid}/{self.secret(fid)}"
        return dict(out, n=self.count)

    def run(self, rid: int) -> dict:
        r = self.engine.runs.run(rid)
        if not r:
            raise store.StoreError("This run isn't there any more.")
        res = [dict(x, out=short(x["out"]), intent=None) for x in self.engine.runs.results(rid).values()]
        return dict(r, results=res, n=self.count, doing=self.engine.doing if self.engine.at == rid else "", far=self.engine.far if self.engine.at == rid else "")

    def media(self, rid: int, step: str, path: str, what: str) -> tuple:
        """A picture or sound a run used, for the page. Only what that run itself wrote down can be asked for."""
        r = self.engine.runs.results(rid).get((step, path)) or {}
        name = ((r.get("out") or {}).get("_show") or {}).get(what) if what in ("picture", "sound") else None
        p = Path(name) if isinstance(name, str) else None
        if not p or not p.is_file():
            raise store.StoreError("That isn't there any more.")
        if what == "sound":
            kind = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".webm": "audio/webm", ".flac": "audio/flac"}.get(p.suffix.lower(), "audio/ogg")
            if p.stat().st_size > 60 * 1024 ** 2:
                raise store.StoreError("This recording is too big to play here.")
            return p.read_bytes(), kind
        from . import pictures
        with open(p, "rb") as f:
            head = f.read(1 << 16)
        kind = pictures.look(head)["kind"]
        if kind in pictures.PLAIN + ("webp",) and p.stat().st_size < 12 * 1024 ** 2:          # the page's browser shows it, and turns it upright, by itself
            return p.read_bytes(), "image/" + kind
        got = pictures.of_pdf(p, 1)[0] if p.suffix.lower() == ".pdf" else None
        if got is None or len(got) > 400_000:
            if got is not None:
                import tempfile
                with tempfile.TemporaryDirectory() as d:
                    f = Path(d, "p." + (pictures.look(got)["kind"] or "png"))
                    f.write_bytes(got)
                    got = pictures.cut(f, side=760)[0]
            else:
                got = pictures.cut(p, side=760)[0]
        return got, "image/" + (pictures.look(got)["kind"] or "png")

    def with_pc(self) -> bool:
        from .. import service
        if self._with_pc is None:                                  # (asking Windows takes a moment)
            self._with_pc = service.installed("flows")
        return self._with_pc

    def names(self) -> List[dict]:
        """The saved keys: their names and what they're for. Never what they are."""
        return [{"name": k, "for": "Discord" if web.DISCORD.match(v) else "Slack" if web.SLACK.match(v) else ""} for k, v in sorted(store.keys().items()) if not k.startswith(("call:", "telegram"))]

    def secret(self, fid: str) -> str:
        name = "call:" + fid
        got = store.keys().get(name)
        if not got:
            got = secrets.token_urlsafe(18)
            store.save_key(name, got)
        return got

    def places(self, path: str, files: str = "") -> dict:
        """The folders on this computer, to pick one."""
        from ..hands.files import folders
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
            return {"path": str(p), "up": str(p.parent) if p.parent != p else "", "folders": dirs[:500], "files": fs[:500], "home": {k: str(v) for k, v in folders().items()}, "sep": os.sep}
        except OSError as e:
            return {"path": path, "up": str(Path(path).parent), "folders": [], "files": [], "home": {}, "sep": os.sep, "error": f"This folder can't be opened ({e.strerror})."}

    # what the page does

    def do(self, what: str, b: dict) -> dict:
        eng, fid = self.engine, str(b.get("id") or "")
        if what == "save":
            with self.saving:
                f = store.clean(b.get("flow"))
                try:
                    f["on"] = store.load_flow(f["id"])["on"]              # switching on and off is a thing of its own
                    if f["on"] and Plan(f).problems():
                        f["on"] = False
                except store.StoreError:
                    f["on"] = False
                store.save_flow(f)
            return self.flow(f["id"])
        if what == "new":
            f = examples.make(str(b.get("example") or "")) if b.get("example") else {"name": b.get("name") or "New workflow", "steps": [], "wires": []}
            return self.flow(store.save_flow(dict(f, id=store.new_id(), on=False))["id"])
        if what == "build":                                   # a sentence becomes a board, switched off
            from ..hands.files import folders
            if not self.building.acquire(blocking=False):
                raise Refused("It's building already.")
            try:
                self.unbuild.clear()
                stop = lambda: self.unbuild.is_set() or self.ended.is_set()          # noqa: E731
                got = build.build(Ctx({}, model=lambda kind: self.ais.get(kind, None, stop), stopped=stop), values.as_text(b.get("wish")), lambda e: self.tell(dict(e, what="build")), {k: str(v) for k, v in folders().items()})
                return dict(self.flow(store.save_flow(got["flow"])["id"]), cant=got["cant"])
            finally:
                self.building.release()
        if what == "unbuild":
            self.unbuild.set()
            return {"ok": True}
        if what == "import":
            f = dict(store.clean(b.get("flow")), id=store.new_id(), on=False)            # (never switched on by a file someone sent)
            return self.flow(store.save_flow(f)["id"])
        if what == "copy":
            f = store.load_flow(fid)
            return self.flow(store.save_flow(dict(f, id=store.new_id(), on=False, name=f["name"][:70] + " (copy)", made=time.time()))["id"])
        if what == "delete":
            with self.saving:
                for r in eng.runs.list(fid, 1000):
                    eng.stop(r["id"])
                store.flow_path(fid).unlink(missing_ok=True)
                eng.runs.forget(fid)
                store.save_key("call:" + fid, None)
            return {"ok": True}
        if what == "on":
            with self.saving:
                f = store.load_flow(fid)
                bad = Plan(f).problems()
                if b.get("on") and bad:
                    raise Refused(bad[0]["words"])
                f = store.save_flow(dict(f, on=b.get("on") is True))
                if f["on"]:
                    self.starts.switched_on(f)
            self.tell({"what": "flow", "flow": fid})
            return self.flow(fid)
        if what == "start":
            f = store.load_flow(fid)
            given: Dict[str, Any] = {k: values.as_text(b.get(k)) for k in ("answer", "file", "text") if b.get(k)}
            return {"run": eng.begin(f, given, trying=b.get("trying") is True)}
        if what == "answer":
            eng.answer(int(b["run"]), str(b.get("step")), str(b.get("path") or ""), str(b.get("choice")), b.get("value"))
            return {"ok": True}
        if what in ("stop", "again"):
            return {"ok": getattr(eng, what)(int(b["run"]))}
        if what == "key":
            name, value = " ".join(str(b.get("name") or "").split())[:60], str(b.get("value") or "").strip()
            if not name or name.startswith(("call:", "telegram")):
                raise ValueError("Give it another name.")
            if len(value) > 4000 or "\n" in value:
                raise ValueError("That isn't a key.")
            store.save_key(name, value or None)
            return {"keys": self.names()}
        if what == "offer":
            if b.get("kind") not in engines.DOES:
                raise ValueError("There's no such model.")
            return {"offer": self.ais.offer(b["kind"])}
        if what == "fetch":
            if b.get("kind") not in engines.DOES:
                raise ValueError("There's no such model.")
            return {"getting": self.ais.fetch(b["kind"], lambda: self.tell({"what": "models"}))}
        if what == "telegram":
            if b.get("off"):
                self.bot.forget()
                return self.bot.state()
            return self.bot.connect(str(b.get("token") or ""))
        if what == "with-pc":
            from .. import service
            try:
                service.install("flows", start=False) if b.get("on") is True else service.uninstall("flows", stop=False)
            except RuntimeError as e:
                raise Refused(str(e)) from None
            finally:
                self._with_pc = None
            return {"with_pc": self.with_pc()}
        if what == "online":
            from .. import online
            online.allow(b.get("on") is True)
            return {"ok": True}
        raise KeyError(what)

    # the server

    def page(self) -> bytes:
        kinds = [k.card() for k in KINDS.values()]
        data = json.dumps({"key": self.key, "version": __version__, "kinds": kinds, "hows": values.HOWS}, ensure_ascii=False).replace("</", "<\\/")
        return PAGE.read_text(encoding="utf-8").replace("/*TLAV_FLOWS*/null", data).encode()

    def handler(self):
        app = self

        class H(http.server.BaseHTTPRequestHandler):
            timeout = 60

            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
                self.send_response(code)
                for k, v in (("Content-Type", ctype + ("; charset=utf-8" if ctype[:5] not in ("image", "audio") else "")), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                             ("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src blob:; frame-ancestors 'none'")):
                    self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:                       # the page was closed
                    pass

            def _here(self) -> bool:
                """Called by this computer's own name? (A web page elsewhere can point a name of its own at 127.0.0.1.)"""
                try:
                    if urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname in ("127.0.0.1", "localhost", "::1"):
                        return True
                except ValueError:
                    pass
                self._send(403, {"error": "this computer only"})
                return False

            def _ok(self) -> bool:
                if not self._here():
                    return False
                origin = self.headers.get("Origin")
                if origin and origin not in (f"http://127.0.0.1:{app.port}", f"http://localhost:{app.port}"):
                    self._send(403, {"error": "this page only"})
                    return False
                if not origin and self.headers.get("X-Tlav-Token"):                 # `tlav workflows run`: it knows this computer's secret
                    from .. import switcher
                    if secrets.compare_digest(self.headers["X-Tlav-Token"].encode(), switcher.token().encode()):
                        return True
                if not secrets.compare_digest((self.headers.get("X-Tlav-Key") or "").encode(), app.key.encode()):
                    self._send(403, {"error": "reload the page"})
                    return False
                app.page_seen = time.time()
                return True

            def _body(self, most: int) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= most:
                    raise ValueError("too big")
                return self.rfile.read(n)

            def do_GET(self):
                u = urllib.parse.urlsplit(self.path)
                q = dict(urllib.parse.parse_qsl(u.query))
                if u.path == "/ping":
                    return self._here() and self._send(200, {"flows": __version__})
                if u.path == "/":
                    return self._here() and self._send(200, app.page(), "text/html")
                if not self._ok():
                    return
                try:
                    if u.path == "/api/state":
                        return self._send(200, app.state())
                    if u.path == "/api/flow":
                        return self._send(200, app.flow(q.get("id", "")))
                    if u.path == "/api/run":
                        return self._send(200, app.run(int(q.get("id", "0"))))
                    if u.path == "/api/runs":
                        return self._send(200, {"runs": app.engine.runs.list(q.get("flow") or None, 50, int(q["before"]) if q.get("before") else None)})
                    if u.path == "/api/media":
                        got, kind = app.media(int(q.get("run", "0")), q.get("step", ""), q.get("path", ""), q.get("what", ""))
                        return self._send(200, got, kind)
                    if u.path == "/api/news":
                        return self._send(200, app.news(int(q.get("after", "0"))))
                    if u.path == "/api/places":
                        return self._send(200, app.places(q.get("path", ""), q.get("files", "")))
                except (store.StoreError, StepError, OSError) as e:
                    return self._send(404, {"error": str(e)})
                except ValueError:
                    return self._send(400, {"error": "bad request"})
                self._send(404, {"error": "unknown"})

            def do_POST(self):
                if self.path == "/quit":              # `tlav stop` and `tlav workflows stop`: they know this computer's secret
                    from .. import switcher
                    if not self._here():
                        return
                    if self.headers.get("Origin") or not secrets.compare_digest((self.headers.get("X-Tlav-Token") or "").encode(), switcher.token().encode()):
                        return self._send(403, {"error": "no"})
                    self._send(200, {"ok": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if self.path.startswith("/call/"):
                    return self._call()
                if not self._ok():
                    return
                try:
                    body = json.loads(self._body(MOST) or b"{}")
                    if not isinstance(body, dict) or not self.path.startswith("/api/"):
                        raise ValueError
                    return self._send(200, app.do(self.path[5:], body))
                except (Refused, store.StoreError, StepError) as e:
                    return self._send(409, {"error": str(e)})
                except KeyError:
                    return self._send(404, {"error": "unknown"})
                except (ValueError, TypeError, RecursionError) as e:
                    words = str(e)
                    return self._send(400, {"error": words if words.endswith(".") else "This can't be done like that."})
                except OSError as e:
                    return self._send(500, {"error": f"Tlav can't save this ({e.strerror or e})."})

            def _call(self):
                """Another program on this computer starts a workflow. It knows the address with its secret; a web page
                (it always says where it's from) may not."""
                if not self._here():
                    return
                part = urllib.parse.urlsplit(self.path).path.split("/")
                fid, key = (part + ["", ""])[2:4]
                want = store.keys().get("call:" + fid, "")
                if self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site") or not want or not secrets.compare_digest(key.encode(), want.encode()):
                    return self._send(403, {"error": "no"})
                try:
                    text = self._body(1_000_000).decode("utf-8", "replace")
                    f = store.load_flow(fid)
                    if not f["on"]:
                        raise Refused("This workflow is switched off.")
                    if not any(s["kind"] == "called" for s in f["steps"]):
                        raise Refused("This workflow isn't started like this.")
                    return self._send(200, {"run": app.engine.begin(f, {"text": text})})
                except (Refused, store.StoreError) as e:
                    return self._send(409, {"error": str(e)})
                except ValueError:
                    return self._send(413, {"error": "too big"})
        return H


# ------------------------------------------------------------------ starting and stopping

def _listen(app: App, port: int) -> http.server.ThreadingHTTPServer:
    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = os.name != "nt"          # (on Windows it would let two programs share the port)

        def handle_error(self, request, client_address):
            pass                                       # a page that was closed in the middle
    for p in range(port, port + 20):
        try:
            srv = Server(("127.0.0.1", p), app.handler())
            app.port = p
            return srv
        except OSError:
            continue
    raise RuntimeError(f"No free port near {port} for Workflows.")


def running_at() -> Optional[int]:
    port = config.load_state().get("flows_port")
    if not isinstance(port, int):
        return None
    got = server.get_json(f"http://127.0.0.1:{port}/ping")
    return port if isinstance(got, dict) and got.get("flows") else None


def ask(what: str, body: Optional[dict] = None) -> dict:
    """Something of the Workflows that runs, for the terminal. RuntimeError: why not, in plain words."""
    import urllib.error
    from .. import switcher
    port = running_at()
    if not port:
        raise RuntimeError("Workflows isn't running. Start it with:  tlav workflows")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/{what}", None if body is None else json.dumps(body).encode(), {"X-Tlav-Token": switcher.token(), "Content-Type": "application/json"})
    try:
        with config.local_open(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            raise RuntimeError(json.load(e).get("error") or "That didn't work.") from None
        except ValueError:
            raise RuntimeError("That didn't work.") from None
    except (OSError, ValueError):
        raise RuntimeError("Workflows doesn't answer. Start it again with:  tlav workflows") from None


def start_again() -> None:
    """After an update: the new version takes over from the one that was closed for it."""
    kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    try:
        with open(config.home() / "flows.log", "w") as log:
            subprocess.Popen([sys.executable, "-m", "tlav", "workflows", "--no-browser"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kw)
    except OSError:
        pass


def after_update() -> None:
    if running_at() and quit_running():
        start_again()


def quit_running() -> bool:
    """Close the one that runs. What it was doing goes on next time. True when there was one."""
    from .. import switcher
    port = running_at()
    if not port:
        return False
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/quit", b"{}", {"X-Tlav-Token": switcher.token(), "Content-Type": "application/json"})
        with config.local_open(req, timeout=5) as r:
            if not json.load(r).get("ok"):
                return False
    except (OSError, ValueError):
        return False
    for _ in range(200):
        if config.load_state().get("flows_port") != port:
            break
        time.sleep(.1)
    return True


def in_background() -> str:
    """Start Workflows without a terminal, and give its address."""
    there = running_at()
    if there:
        got = server.get_json(f"http://127.0.0.1:{there}/ping") or {}
        if got.get("flows") != __version__:               # from before an update
            quit_running()
            there = None
    if not there:
        kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
        with open(config.home() / "flows.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-m", "tlav", "workflows", "--no-browser", "--quiet"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kw)
        for _ in range(300):
            there = running_at()
            if there or p.poll() is not None:
                break
            time.sleep(.1)
    if not there:
        raise RuntimeError("Workflows didn't start. Type  tlav workflows  in a terminal to see why.")
    return f"http://127.0.0.1:{there}/"


def run(port: int = PORT, open_browser: bool = True, quiet: bool = False) -> int:
    """Serve the page and work until Ctrl+C."""
    there = running_at()
    if there:
        url = f"http://127.0.0.1:{there}/"
        print(f"  Tlav Workflows is already running at {url}")
        if open_browser and server.has_screen():
            server.open_browser(url)
        return 0
    for left in range(40, -1, -1):
        try:
            app = App(port)
            break
        except (Refused, store.StoreError) as e:
            if isinstance(e, Refused) and left:              # the one before is just closing (after an update, say)
                time.sleep(.25)
                continue
            print(f"  {e}")
            return 1
    srv = _listen(app, port)
    config.save_state(flows_port=app.port)
    app.quiet, app.shut = quiet, srv.shutdown
    url = f"http://127.0.0.1:{app.port}/"
    on = sum(1 for f in store.flows() if f["on"])
    print(f"  Tlav Workflows is running at {url}")
    print(f"  {on} workflow{'' if on == 1 else 's'} switched on. They run as long as this does; Ctrl+C here closes it.")
    if open_browser:
        if server.has_screen():
            server.open_browser(url)
        else:
            print("  " + server.no_screen_help(app.port, chat=False))
    if hasattr(signal, "SIGTERM"):
        try:
            signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
        except ValueError:
            pass
    app.work()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        srv.server_close()
        if config.load_state().get("flows_port") == app.port:
            config.save_state(flows_port=None)
        print("  Workflows closed. What was running goes on next time.")
    return 0

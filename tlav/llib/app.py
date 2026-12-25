"""The LLIB app: `tlav llib` opens it in the browser.

A small local server (this computer only, with a key in the page, like the web chat) and one page,
tlav/web/llib.html. Everything it does runs through the same `tlav llib build|train` commands the
terminal uses, with TLAV_EVENTS=1 so they report each stage, the merge, every training step's loss,
the quiz and the finished model as JSON lines; the page polls for them and draws the progress.
Stop sends the same Ctrl+C the terminal would, so a training run keeps its checkpoint.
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
import urllib.parse
from pathlib import Path
from typing import List, Optional

from .. import __version__, config, server
from . import env, find

PAGE = Path(__file__).resolve().parent.parent / "web" / "llib.html"
PORT = 8977
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\r")


class Job:
    """The one LLIB command running now (one at a time: each needs the computer's whole memory)."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.events: List[dict] = []
        self.action, self.code = "", None
        self.done = True             # set once its last line and its "end" have reached the events
        self.lock = threading.Lock()
        self.starting = threading.Lock()      # two quick clicks once could start two runs

    def running(self) -> bool:
        # until every line it wrote is in the events (a page that stopped asking at the exit
        # used to miss the last ones: "ready" and "end")
        return bool(self.proc and (self.proc.poll() is None or not self.done))

    def add(self, ev: dict) -> None:
        with self.lock:
            ev["id"] = len(self.events)
            self.events.append(ev)

    def start(self, action: str, argv: List[str]) -> Optional[str]:
        with self.starting:
            return self._start(action, argv)

    def _start(self, action: str, argv: List[str]) -> Optional[str]:
        if self.running():
            return "Something is already running: stop it first, or wait for it to finish."
        self.events, self.action, self.code = [], action, None
        self.add({"ev": "begin", "action": action, "argv": argv})
        kw = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}   # its own group: Stop reaches it
        self.done = True             # (until it has really started: a failed start must not read as running)
        self.proc = subprocess.Popen([sys.executable, "-m", "tlav", "llib", action] + argv + ["--yes"],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1,
                                     env=dict(os.environ, TLAV_EVENTS="1", PYTHONUNBUFFERED="1", NO_COLOR="1"), **kw)
        self.done = False
        threading.Thread(target=self._read, daemon=True).start()
        return None

    def _read(self) -> None:
        try:
            for ln in self.proc.stdout:
                ln = ANSI.sub("", ln).rstrip("\n")
                if ln.startswith("@@"):
                    try:
                        self.add(json.loads(ln[2:]))
                        continue
                    except ValueError:
                        pass
                if ln.strip():
                    self.add({"ev": "log", "text": ln})
        finally:
            self.code = self.proc.wait()
            self.add({"ev": "end", "code": self.code})
            self.done = True

    def stop(self) -> None:
        if not self.running():
            return
        try:
            if os.name == "nt":
                os.kill(self.proc.pid, signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(self.proc.pid, signal.SIGINT)        # the trainer saves where it is, like Ctrl+C
        except OSError:
            self.proc.terminate()


def _num(v, lo, hi, kind=float):
    try:
        x = kind(v)
    except (TypeError, ValueError):
        return None
    return x if lo <= x <= hi else None


SAFE = re.compile(r"^[\w .,:=/@+#&'()\-]{1,2000}$")        # ("c#"; six skills with long model names; it runs without a shell)


def argv_for(action: str, a: dict) -> List[str]:
    """The command line for a request from the page: only known settings, plain values."""
    out: List[str] = []

    def opt(flag, value, path=False):
        if value is None or value == "":
            return
        s = str(value)
        # a real file or folder may have any name (C:\Users\..., "notes (old)"); the command runs
        # without a shell, so it only must not look like an option or carry control characters
        ok = (len(s) <= 1000 and not any(ord(c) < 32 for c in s)) if path else bool(SAFE.match(s))
        if not ok or s.startswith("-"):
            raise ValueError(f"odd value for {flag}")
        out.extend([flag, s])
    if action == "build":
        opt("--family", a.get("family"))
        opt("--picks", a.get("picks"))
        opt("--skills", a.get("skills"))
        if a.get("method") in ("linear", "ties", "dare"):
            opt("--method", a["method"])
        opt("--density", _num(a.get("density"), .05, 1))
    elif action == "train":
        opt("--model", a.get("model"))
        data = a.get("data") or ""
        named = data == "chats" or data.startswith(("hf:", "skill:"))
        if data and not (named or Path(data).exists()):
            raise ValueError("no such data")
        opt("--data", data, path=not named)
        opt("--skills", a.get("skills"))
        opt("--examples", _num(a.get("examples"), 5, 100000, int))
        opt("--steps", _num(a.get("steps"), 1, 100000, int))
        opt("--lr", _num(a.get("lr"), 1e-6, 1e-2))
        if a.get("cluster"):
            out.append("--cluster")
            opt("--helpers", a.get("helpers"))
            opt("--token", a.get("token"))
        if a.get("fresh"):
            out.append("--fresh")
    else:
        raise ValueError("unknown action")
    if a.get("no_check"):
        out.append("--no-check")
    return out


def state() -> dict:
    from ..cli import _chat_models, _local_hw
    from . import flow, made
    hw = _local_hw()
    st = config.load_state()
    try:
        chats = len(list((config.home() / "chats").glob("*.json")))
    except OSError:
        chats = 0
    models = made()
    present = {f.path.name for f in _chat_models()}
    for m in models:
        m["present"] = m.get("file") in present
        m["trainable"] = bool(m.get("folder") and Path(m["folder"]).is_dir())
    return {"version": __version__, "ready": env.ready(), "hf_token": bool(os.environ.get("HF_TOKEN")
                                                                          or (env.folder() / "hf_token").exists()),
            "hw": {"ram_gb": round(hw.ram_total_gb, 1), "cores": hw.physical_cores, "threads": hw.logical_cores,
                   "cpu": hw.cpu_model, "gpu": hw.gpu_name if hw.gpu != "none" else "", "os": hw.os_name},
            "made": models, "chats": chats, "skills": flow.SKILL_MENU,
            "families": [{"id": f.id, "name": f.name, "params_b": f.params_b, "gated": f.gated,
                          "fits": find.fits(f, hw.ram_total_gb)} for f in find.FAMILIES],
            "chat_url": st.get("server_url") or "", "hidden": bool(st.get("llib_hidden")),
            "toured": bool(st.get("llib_toured")), "vocab": sorted(set(flow.SKILL_MENU) | set(find.OWN) | set(find.SAME_AS))}


def families_for(skills: List[str]) -> dict:
    """The page's search: the families that fit and their picks, or why nothing could be looked up."""
    from ..cli import _local_hw
    opts, offline = find.search(skills, _local_hw().ram_total_gb)
    return {"offline": offline and not opts, "skills": [find.understand(s) for s in skills],
            "closest": {find.understand(s): find.closest(s) for s in skills if find.closest(s)},
            "options": [{"family": {"id": o["family"].id, "name": o["family"].name, "params_b": o["family"].params_b,
                        "gated": o["family"].gated},
             "covered": o["covered"],
             "picks": {s: [{"id": p.id, "downloads": p.downloads, "gated": p.gated, "known": p.known, "via": p.via}
                           for p in ps[:5]]
                       for s, ps in o["picks"].items()}} for o in opts]}


class App:
    def __init__(self):
        self.key = secrets.token_urlsafe(24)
        self.job = Job()
        self.uploads = env.folder() / "uploads" / secrets.token_hex(4)

    def page(self) -> bytes:
        html = PAGE.read_text(encoding="utf-8")
        return html.replace("/*TLAV_LLIB*/null", json.dumps({"key": self.key, "version": __version__})).encode()

    def handler(self):
        app = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if ctype.startswith("text/html"):
                    self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                     "script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(data)

            def _mine(self) -> bool:
                """Called by this computer's own name? A web page elsewhere can point a name of its own at 127.0.0.1
                and would then read this page, key and all."""
                host = urllib.parse.urlparse("//" + (self.headers.get("Host") or "")).hostname
                if host in ("127.0.0.1", "localhost", "::1"):
                    return True
                self._send(403, {"error": "this computer only"})
                return False

            def _ok(self) -> bool:
                if not self._mine():
                    return False
                origin = self.headers.get("Origin")
                if origin and urllib.parse.urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
                    self._send(403, {"error": "this page only"})
                    return False
                if not secrets.compare_digest(self.headers.get("X-Tlav-Key") or "", app.key):
                    self._send(403, {"error": "reload the page"})
                    return False
                return True

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(u.query)
                if u.path in ("/", "/index.html"):
                    if not self._mine():
                        return None
                    return self._send(200, app.page(), "text/html; charset=utf-8")
                if not u.path.startswith("/api/") or not self._ok():
                    return None if u.path.startswith("/api/") else self._send(404, {"error": "no such page"})
                try:
                    if u.path == "/api/state":
                        return self._send(200, state())
                    if u.path == "/api/events":
                        after = int((q.get("after") or ["-1"])[0])
                        with app.job.lock:
                            evs = [e for e in app.job.events if e["id"] > after]
                        return self._send(200, {"events": evs, "running": app.job.running(), "action": app.job.action})
                    if u.path == "/api/find":
                        skills = [s for s in (q.get("skills") or [""])[0].split(",") if s.strip()][:6]
                        return self._send(200, families_for([s.strip().lower() for s in skills]))
                    if u.path == "/api/datasets":
                        from . import data
                        return self._send(200, {"datasets": data.find_datasets((q.get("skill") or [""])[0].strip().lower())})
                    if u.path == "/api/helpers":
                        from . import cluster_train as ct
                        return self._send(200, {"helpers": ct.find_helpers((q.get("token") or [None])[0] or None)})
                except Exception as e:  # noqa: BLE001 - the page shows the reason
                    return self._send(500, {"error": str(e)[:300]})
                self._send(404, {"error": "no such thing"})

            def do_POST(self):
                if not self._ok():
                    return
                u = urllib.parse.urlparse(self.path)
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = -1
                if n < 0:
                    return self._send(400, {"error": "odd length"})
                if u.path == "/api/upload":
                    name = Path(urllib.parse.unquote(urllib.parse.parse_qs(u.query).get("name", [""])[0])).name
                    if not name or name.startswith(".") or n > 200 << 20:
                        return self._send(400, {"error": "a file up to 200 MB, with a name"})
                    if urllib.parse.parse_qs(u.query).get("fresh"):          # "Start over": a new set of files
                        app.uploads = env.folder() / "uploads" / secrets.token_hex(4)
                    try:
                        app.uploads.mkdir(parents=True, exist_ok=True)
                        with open(app.uploads / name, "wb") as f:
                            left = n
                            while left:
                                b = self.rfile.read(min(left, 1 << 20))
                                if not b:
                                    break
                                f.write(b)
                                left -= len(b)
                        if left:                       # the page went away halfway: half a file would be learned from
                            (app.uploads / name).unlink(missing_ok=True)
                            return self._send(400, {"error": "only part of the file arrived: add it again"})
                    except OSError as e:               # a full disk, a name this system doesn't take
                        return self._send(500, {"error": f"Couldn't save {name}: {e.strerror or e}"})
                    return self._send(200, {"folder": str(app.uploads), "name": name})
                if n > 1 << 20:
                    return self._send(413, {"error": "too big"})
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._send(400, {"error": "not JSON"})
                try:
                    if u.path == "/api/run":
                        action = body.get("action")
                        why = app.job.start(action, argv_for(action, body.get("args") or {}))
                        return self._send(409 if why else 200, {"error": why} if why else {"ok": True})
                    if u.path == "/api/stop":
                        app.job.stop()
                        return self._send(200, {"ok": True})
                    if u.path == "/api/hf_token":
                        from . import save_token
                        tok = str(body.get("token") or "").strip()
                        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", tok):
                            return self._send(400, {"error": "That doesn't look like a Hugging Face token (it starts with hf_)."})
                        save_token(tok)
                        return self._send(200, {"ok": True})
                    if u.path == "/api/toured":
                        config.save_state(llib_toured=bool(body.get("toured", True)))
                        return self._send(200, {"ok": True})
                    if u.path == "/api/hidden":
                        config.save_state(llib_hidden=bool(body.get("hidden")))
                        return self._send(200, {"ok": True})
                    if u.path == "/api/use":
                        return self._send(200, use_model(str(body.get("file") or "")))
                    if u.path == "/api/delete":
                        return self._send(200, delete_model(str(body.get("file") or "")))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                except Exception as e:  # noqa: BLE001
                    return self._send(500, {"error": str(e)[:300]})
                self._send(404, {"error": "no such thing"})
        return H


def _built(file: str):
    from ..cli import _chat_models
    if "-tlav-llib-" not in file:
        raise ValueError("not a model LLIB built")
    f = next((x for x in _chat_models() if x.path.name == file), None)
    if not f:
        raise ValueError("that model isn't here any more")
    return f


def use_model(file: str) -> dict:
    """Make a model LLIB built the one Tlav chats with, start it, and say where the chat is."""
    import time
    from .. import switcher
    sw = switcher.Switch()                 # the chat page's own switch: when it can't start, the model that ran comes back
    why = sw.begin(str(_built(file).path))
    while sw.busy():
        time.sleep(0.1)
    if why or sw.state["state"] != "ready":
        raise RuntimeError(why or sw.state["message"])
    config.save_state(mode="chat")
    return {"url": sw.state.get("url") or config.load_state().get("server_url") or ""}


def delete_model(file: str) -> dict:
    from .. import remove as rm
    f = _built(file)
    active, _ = rm._active_paths()
    if str(f.path) == active:
        raise ValueError("Tlav is using this model right now: switch to another one first (tlav use).")
    f.path.unlink(missing_ok=True)
    f.path.with_suffix(".llib.json").unlink(missing_ok=True)
    return {"ok": True}


def run(port: int = PORT, open_browser: bool = True) -> None:
    """Serve the LLIB app until Ctrl+C."""
    app = App()
    srv = None
    for p in range(port, port + 20):
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", p), app.handler())
            break
        except OSError:
            continue
    if not srv:
        raise RuntimeError(f"No free port near {port} for the LLIB app.")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"  Tlav LLIB is running at {url}")
    print("  (This computer only. Ctrl+C here closes the app; a run in progress is stopped and keeps its checkpoint.)")
    if open_browser:
        if server.has_screen():
            server.open_browser(url)
        else:
            print("  " + server.no_screen_help(srv.server_address[1], chat=False))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.job.stop()
        srv.server_close()
        print("  LLIB closed.")

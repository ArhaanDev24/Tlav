"""The web chat's model menu: a tiny helper that lets the page switch to another downloaded model.

The page is served by the engine itself, and a web page can't stop one engine and start another,
so this small program does it for the page. It listens on this computer only (127.0.0.1), answers
only Tlav's own page (its address, plus a secret the page reads from tlav.json), and switches only
between the chat models already downloaded. It ends by itself a minute after no chat model runs.
"""

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

from . import config, server

HOST = "127.0.0.1"
FIRST_PORT = 8970
IDLE_EXIT = 60          # seconds without a chat model before the helper ends itself


def token() -> str:
    """The page's secret (made once, kept in state)."""
    t = config.load_state().get("web_token")
    if not t:
        t = secrets.token_urlsafe(24)
        config.save_state(web_token=t)
    return t


def _alive(st: dict) -> bool:
    pid = st.get("switch_pid")
    return bool(pid) and server.pid_alive(pid) and _answers(st.get("switch_port"))


def _answers(port) -> bool:
    try:
        with config.local_open(f"http://{HOST}:{port}/ping", timeout=1.5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def info() -> Optional[Dict]:
    """What the page needs to find the helper ({port, token}), when it runs."""
    st = config.load_state()
    return {"port": st["switch_port"], "token": token()} if _alive(st) else None


def ensure() -> Optional[Dict]:
    """Start the helper in the background unless it already runs. Returns info() (None if it can't)."""
    st = config.load_state()
    if _alive(st):
        return info()
    try:
        port = server.pick_port(HOST, FIRST_PORT)
    except RuntimeError:
        return None
    token()
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    try:
        with open(config.home() / "switcher.log", "w") as log:      # closed even when the start fails
            proc = subprocess.Popen([sys.executable, "-m", "tlav", "web-helper", "--port", str(port)],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kw)
    except OSError:
        return None
    config.save_state(switch_pid=proc.pid, switch_port=port)
    for _ in range(40):
        if _answers(port):
            return info()
        if proc.poll() is not None:
            return None
        time.sleep(0.1)
    return None


def stop() -> None:
    """End the helper now (`tlav stop`, uninstall)."""
    st = config.load_state()
    pid = st.get("switch_pid")
    if pid and server.pid_alive(pid) and _answers(st.get("switch_port")):
        server._end(pid)
    if pid:
        config.save_state(switch_pid=None)


# ------------------------------------------------------------------ what it does

def models() -> List[Dict]:
    """The downloaded chat models, for the page's menu."""
    from . import cli, remove
    active = (config.load_state().get("active") or {}).get("path")
    hw = cli._local_hw()
    out = []
    for f in cli._chat_models():
        out.append({"path": str(f.path), "name": f.name[:-5] if f.name.endswith(".gguf") else f.name,
                    "size": remove.gb(f.size), "active": str(f.path) == active,
                    # bigger than most of the memory: it will be slow here, or may not start
                    "slow": f.size / 1024 ** 3 > hw.ram_total_gb * 0.7,
                    "sees": any(e.name.lower().startswith("mmproj") for e in f.extras)})
    return out


class Switch:
    """One switch at a time; the page asks how it's going."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"state": "idle", "message": "", "model": ""}

    def busy(self) -> bool:
        return self.state["state"] == "loading"

    def begin(self, path: str) -> Optional[str]:
        """Start switching to the model at `path`. Returns an error to show, or None."""
        from . import cli
        f = next((m for m in cli._chat_models() if str(m.path) == path), None)
        if not f:
            return "That model isn't on this computer any more."
        st = config.load_state()
        if st.get("studio_running"):
            return "A picture, video, voice or music engine runs right now. Type  tlav  to get back to the chat."
        with self.lock:
            if self.busy():
                return "Another model is loading right now."
            name = f.name[:-5] if f.name.endswith(".gguf") else f.name
            self.state = {"state": "loading", "message": f"Loading {name}…", "model": name}
        threading.Thread(target=self._run, args=(f, name), daemon=True).start()
        return None

    def _run(self, f, name: str) -> None:
        from . import cli
        port = engine_port()
        st = config.load_state()
        host = st.get("server_host") or "127.0.0.1"   # opened to phones and other computers: it stays so
        before = st.get("active")
        try:
            cli._activate_file(f)
            cli._start_active(port, host)
            self.state = {"state": "ready", "message": f"Now chatting with {name}.", "model": name,
                          "url": config.load_state().get("server_url")}
        except (Exception, SystemExit) as e:  # noqa: BLE001 - always tell the page, never leave it waiting
            why = cli.friendly_error(e) if isinstance(e, Exception) else str(e.code or "")
            # the page shows the reason itself, not the terminal's follow-up lines (log path, commands)
            why = why.split("\n")[0].strip().replace("The model couldn't start: ", "")
            back = ""
            if before:
                config.save_state(active=before, mode="chat")
                try:
                    cli._start_active(port, host)
                    back = " The model you had is back."
                except (Exception, SystemExit):  # noqa: BLE001
                    back = " Type  tlav  in a terminal to start your model again."
            self.state = {"state": "failed", "message": f"{name} didn't start: {why}{back}".strip(), "model": name,
                          "url": config.load_state().get("server_url")}


def engine_port() -> int:
    """The port the chat engine (and so the page) uses; Tlav's usual one when it can't be read."""
    from urllib.parse import urlsplit
    try:
        return urlsplit(config.load_state().get("server_url") or "").port or config.default_port()
    except ValueError:
        return config.default_port()


def _origins() -> List[str]:
    port = engine_port()
    return [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]


def make_handler(switch: Switch):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):        # quiet: no line per request
            pass

        def _cors(self) -> bool:
            origin = self.headers.get("Origin")
            if origin and origin not in _origins():
                return False
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            return True

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _allowed(self) -> bool:
            origin = self.headers.get("Origin")
            ok = (not origin or origin in _origins()) and \
                secrets.compare_digest(self.headers.get("X-Tlav-Token") or "", token())
            if not ok:
                self._send(403, {"error": "not allowed"})
            return ok

        def do_OPTIONS(self):             # the browser asks first: only Tlav's own page may come in
            origin = self.headers.get("Origin")
            self.send_response(204 if origin in _origins() else 403)
            if origin in _origins():
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Access-Control-Allow-Headers", "X-Tlav-Token, Content-Type")
                self.send_header("Access-Control-Max-Age", "600")
                self.send_header("Vary", "Origin")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/ping":
                return self._send(200, {"ok": True})
            if not self._allowed():
                return
            if self.path == "/models":
                return self._send(200, {"models": models()})
            if self.path == "/switch":
                return self._send(200, switch.state)
            self._send(404, {"error": "unknown"})

        def do_POST(self):
            if not self._allowed():
                return
            if self.path != "/switch":
                return self._send(404, {"error": "unknown"})
            try:
                n = max(0, min(int(self.headers.get("Content-Length") or 0), 65536))   # never read "until the end"
                path = json.loads(self.rfile.read(n) or b"{}").get("path") or ""
            except (ValueError, AttributeError):
                return self._send(400, {"error": "bad request"})
            err = switch.begin(str(path))
            if err:
                return self._send(409, {"error": err})
            self._send(200, switch.state)
    return Handler


def serve(port: int) -> None:
    """`tlav web-helper`: run until no chat model has run for a minute."""
    switch = Switch()
    httpd = ThreadingHTTPServer((HOST, port), make_handler(switch))
    httpd.daemon_threads = True
    me = os.getpid()

    def watch():
        quiet_since = None
        while True:
            time.sleep(5)
            st = config.load_state()
            if st.get("switch_pid") not in (None, me):
                break                          # a newer helper took over
            up = server.pid_alive(st.get("server_pid")) and not st.get("studio_running")
            if up or switch.busy():
                quiet_since = None
            elif quiet_since is None:
                quiet_since = time.time()
            elif time.time() - quiet_since > IDLE_EXIT:
                break
        httpd.shutdown()

    threading.Thread(target=watch, daemon=True).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        if config.load_state().get("switch_pid") == me:
            config.save_state(switch_pid=None)


def page_info() -> Optional[Dict]:
    """For tlav.json: the helper's port and the page's secret, when there is more than one model."""
    from . import cli
    if len(cli._chat_models()) < 2:
        return None
    return ensure()

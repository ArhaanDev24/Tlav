"""The web chat's model menu: a tiny helper that lets the page switch to another downloaded model.

The page is served by the engine itself, and a web page can't stop one engine and start another,
so this small program does it for the page. It switches only between the models already downloaded:
chat models, and the picture, video, voice and music models (their page opens instead of the chat).

Normally it listens on this computer only (127.0.0.1) and answers only Tlav's own page (its address,
plus a secret the page reads from tlav.json). When the chat is opened to phones and other computers,
it listens where the chat does and asks for the chat's own key instead (tlav.json is readable by
anyone who can reach the chat then, so the secret isn't in it). It ends by itself a minute after no
model runs.
"""

import base64
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

from . import __version__, config, server

HOST = "127.0.0.1"
FIRST_PORT = 8970
IDLE_EXIT = 60          # seconds without a chat model before the helper ends itself
WATCH_EVERY = 5         # how often the helper looks whether it is still needed
START_WAIT = 15         # seconds to wait for a helper that was just started


def token() -> str:
    """The page's secret (made once, kept in state)."""
    t = config.load_state().get("web_token")
    if not t:
        t = secrets.token_urlsafe(24)
        config.save_state(web_token=t)
    return t


def bind_host(chat_host: Optional[str]) -> str:
    """Where the helper listens: this computer only, or where the chat was opened (one address it
    can bind, else every address; the chat key guards it then)."""
    from . import tuner
    if not tuner.opened(chat_host or ""):
        return HOST
    hosts = [h.strip() for h in (chat_host or "").split(",") if h.strip()]
    one = hosts[0] if len(hosts) == 1 else ""
    return one if one.count(".") == 3 and one.replace(".", "").isdigit() else "0.0.0.0"


def _ping_host(bound: Optional[str]) -> str:
    return HOST if not bound or bound == "0.0.0.0" else bound


def keyed(bound: Optional[str]) -> bool:
    """Others can reach the helper: it asks for the chat's key."""
    return (bound or HOST) != HOST


def _alive(st: dict) -> bool:
    pid = st.get("switch_pid")
    return bool(pid) and server.pid_alive(pid) and _answers(st.get("switch_port"), st.get("switch_host"))


def _answers(port, bound: Optional[str] = None) -> bool:
    try:
        with config.local_open(f"http://{_ping_host(bound)}:{port}/ping", timeout=1.5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def info() -> Optional[Dict]:
    """What the page needs to find the helper, when it runs: {port, token} on this computer only,
    {port, key: true} when others can reach it (the page then sends the chat's key; the secret isn't
    written into tlav.json, which anyone reaching the chat could read)."""
    st = config.load_state()
    if not _alive(st):
        return None
    if keyed(st.get("switch_host")):
        return {"port": st["switch_port"], "key": True}
    return {"port": st["switch_port"], "token": token()}


def ensure(chat_host: Optional[str] = None) -> Optional[Dict]:
    """Start the helper in the background unless it already runs where it should. Returns info()
    (None if it can't)."""
    st = config.load_state()
    want = bind_host(chat_host if chat_host is not None else st.get("server_host"))
    if st.get("switch_pid") == os.getpid():
        return info()        # asked from inside the helper itself (it is starting a picture page): it stays as it is
    if _alive(st):
        if (st.get("switch_host") or HOST) == want and st.get("switch_version", __version__) == __version__:
            return info()              # (one an older Tlav started doesn't know what this page asks for)
        stop()                         # the chat was opened to other devices, or closed again
    try:
        port = server.pick_port(want, FIRST_PORT)
    except (RuntimeError, OSError):
        return None
    token()
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    try:
        with open(config.home() / "switcher.log", "w") as log:      # closed even when the start fails
            proc = subprocess.Popen([sys.executable, "-m", "tlav", "web-helper", "--port", str(port),
                                     "--host", want],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **kw)
    except OSError:
        return None
    config.save_state(switch_pid=proc.pid, switch_port=port, switch_host=want, switch_version=__version__)
    for _ in range(START_WAIT * 10):     # Python can take a while to start on a slow Windows PC
        if _answers(port, want):
            return info()
        if proc.poll() is not None:
            return None
        time.sleep(0.1)
    # still starting: the page gets its address anyway and asks again each time its menu opens
    return {"port": port, "key": True} if keyed(want) else {"port": port, "token": token()}


def stop() -> None:
    """End the helper now (`tlav stop`, uninstall)."""
    st = config.load_state()
    pid = st.get("switch_pid")
    if pid == os.getpid():
        return                 # never itself
    if pid and server.pid_alive(pid) and _answers(st.get("switch_port"), st.get("switch_host")):
        server._end(pid)
    if pid:
        config.save_state(switch_pid=None)


# ------------------------------------------------------------------ what it does

def models() -> List[Dict]:
    """The downloaded models, for the page's menu: chat models first, then the picture, video, voice
    and music models (kind tells them apart)."""
    from . import cli, remove
    st = config.load_state()
    studio = st.get("studio_running")
    active = None if studio else (st.get("active") or {}).get("path")
    hw = cli._local_hw()
    out = []
    for f in cli._chat_models():
        out.append({"kind": "chat", "path": str(f.path), "name": chat_name(f),
                    "size": remove.gb(f.size), "active": str(f.path) == active,
                    # bigger than most of the memory: it will be slow here, or may not start
                    "slow": f.size / 1024 ** 3 > hw.ram_total_gb * 0.7,
                    "sees": any(e.name.lower().startswith("mmproj") for e in f.extras)})
    for m in media_models():
        size = sum(p.stat().st_size for p in m.folder().rglob("*") if p.is_file() and p.parent.name != "made")
        out.append({"kind": m.kind, "id": m.id, "name": m.name, "size": remove.gb(size), "active": m.id == studio,
                    "label": _kind_label(m.kind)})
    return out


def chat_name(f) -> str:
    """A downloaded chat model's name as the chat's header shows it ("MedGemma 4B · Q6_K_L"), or
    its file name when Tlav doesn't know the model."""
    from . import cli
    known = cli._catalog_model_for(f.path.name, f.size)
    return f"{known[0].name} · {known[1].name}" if known else (f.name[:-5] if f.name.endswith(".gguf") else f.name)


def _kind_label(kind: str) -> str:
    from . import media
    k = media.KINDS.get(kind)
    return k.label if k else kind


def media_models() -> list:
    """Picture, video, voice and music models whose files are all here."""
    from . import media
    out = []
    try:
        for m in media.all_models():
            if m.kind not in media.KINDS:                  # a helper of Workflows: it has no page to open
                continue
            c = media.by_id(m.id)
            try:
                if c and c.folder().is_dir() and c.present():
                    out.append(c)
            except OSError:
                continue
    except Exception:  # noqa: BLE001 - the chat menu works without them
        return out
    return out


class Switch:
    """One switch at a time; the page asks how it's going."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"state": "idle", "message": "", "model": ""}

    def busy(self) -> bool:
        return self.state["state"] == "loading"

    def begin(self, path: str = "", media_id: str = "", remote: bool = False) -> Optional[str]:
        """Start switching to the chat model at `path`, or the picture/voice/music model `media_id`.
        Returns an error to show, or None. `remote`: asked from another device."""
        from . import cli
        if media_id:
            m = next((x for x in media_models() if x.id == media_id), None)
            if not m:
                return "That model isn't on this computer any more."
            if remote:
                return (f"{m.name} opens only on the computer running Tlav (its page has no key to keep "
                        "others out). Pick it there, or type  tlav make " + m.kind + "  there.")
            name, target = m.name, m
        else:
            f = next((x for x in cli._chat_models() if str(x.path) == path), None)
            if not f:
                return "That model isn't on this computer any more."
            name, target = chat_name(f), f
        with self.lock:
            if self.busy():
                return "Another model is loading right now."
            self.state = {"state": "loading", "message": f"Loading {name}…", "model": name}
        threading.Thread(target=self._run, args=(target, name, bool(media_id)), daemon=True).start()
        return None

    def _run(self, f, name: str, is_media: bool = False) -> None:
        from . import cli, media
        port = engine_port()
        st = config.load_state()
        # opened to phones and other computers: it stays so, also after a picture page ran in between
        host = st.get("chat_host") or st.get("server_host") or "127.0.0.1"
        before = st.get("active")
        before_studio = media.by_id(st.get("studio_running") or "") if st.get("studio_running") else None
        try:
            if is_media:
                url = cli._start_studio(f, port)            # the chat stops first: one model at a time
                config.save_state(studio={"id": f.id, "kind": f.kind}, mode="studio")
                self.state = {"state": "ready", "message": f"{name} is ready.", "model": name, "url": url,
                              "open": True}
                return
            helpers = cli._usual_helpers(f)
            cli._activate_file(f, helpers) if helpers else cli._activate_file(f)
            cli._start_active(port, host)
            self.state = {"state": "ready", "message": f"Now chatting with {name}.", "model": name,
                          "url": config.load_state().get("server_url"), "open": bool(before_studio)}
        except (Exception, SystemExit) as e:  # noqa: BLE001 - always tell the page, never leave it waiting
            why = cli.friendly_error(e) if isinstance(e, Exception) else str(e.code or "")
            # the page shows the reason itself, not the terminal's follow-up lines (log path, commands)
            why = why.split("\n")[0].strip().replace("The model couldn't start: ", "")
            back = ""
            if before_studio:
                config.save_state(active=before)
                try:
                    cli._start_studio(before_studio, port)
                    config.save_state(mode="studio")
                    back = f" {before_studio.name} is back."
                except (Exception, SystemExit):  # noqa: BLE001
                    back = " Type  tlav  in a terminal to start your model again."
            elif before:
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


def _local_origin(origin: str) -> bool:
    """A page on this computer (http://127.0.0.1:<any port>). The port can change during a switch: a
    picture engine can't reuse a port for a minute after the chat engine stopped, so it takes the next."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(origin)
        return u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost") and u.port is not None
    except ValueError:
        return False


def _web_origin(origin: str, host_header: Optional[str] = None) -> bool:
    """The chat's page as another device opened it (http://192.168.1.20:8080, or on port 80/443 with no
    port in the address): the same computer name the helper itself was reached at, on another port."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(origin)
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        if host_header is None:
            return True
        return u.hostname == urlsplit("http://" + host_header).hostname
    except ValueError:
        return False


def go_online(what: str, body: dict) -> tuple:
    """The web chat's /read and /search: (status, answer). A page can't open other sites itself, so the
    helper does it, with the same rules as the terminal chat (online.py)."""
    from . import online
    if what == "allow":
        online.allow(True)
        online.install_in_background()
        return 200, online.status()
    if not online.allowed():
        return 403, {"error": online.OFF if online.allowed() is False else "Allow going online first."}
    try:
        if what == "read":
            return 200, online.read(online.clean_url(str(body.get("url") or "")))
        num = lambda k, low, high, usual: max(low, min(high, int(body.get(k) or usual)))      # noqa: E731
        return 200, online.search(str(body.get("q") or ""), num("chars", 900, 60000, 6000), num("pages", 1, 5, 3))
    except online.OnlineError as e:
        return 422, {"error": str(e)}
    except (ValueError, TypeError):
        return 400, {"error": "bad request"}
    except Exception as e:  # noqa: BLE001 - always an answer the page can show
        return 500, {"error": f"That didn't work ({type(e).__name__}). Try again, or another page."}


def own_skills(what: str, body: dict, far: bool) -> tuple:
    """The page's Skills tab: (status, answer). Another device may use the person's skills, not change them."""
    from . import online, skills
    if far:
        return 403, {"error": "Skills are added and removed on the computer running Tlav."}
    word = lambda k: str(body.get(k) or "")      # noqa: E731
    try:
        if what == "look":
            if online.allowed() is False:
                return 403, {"error": online.OFF.replace("/read and /search", "it")}
            link = word("link").strip()
            if not skills.is_link(link):
                return 422, {"error": "Paste a link to a skill, like https://github.com/NAME/REPO/tree/main/skills/NOTES"}
            s = skills.from_link(link, word("pick"))
        elif what == "read":                    # a file the page opened itself
            s = skills.from_bytes(base64.b64decode(word("data")), word("name"), word("pick"))
        elif what == "save":
            s = skills.save(word("name"), word("description"), word("text"), replace=bool(body.get("replace")))
        else:
            return (200, {"skills": skills.all_skills()}) if skills.remove(word("name")) else (404, {"error": "That skill isn't here any more."})
    except skills.Several as e:
        return 200, {"several": e.names}
    except (skills.SkillError, online.OnlineError, ValueError) as e:
        return 422, {"error": str(e)}
    except OSError as e:
        return 500, {"error": f"It couldn't be saved ({e.strerror or e})."}
    return 200, {"skill": dict(s, more=skills.needs_more(s["text"])), "skills": skills.all_skills()}


def make_handler(switch: Switch, bound: str = HOST):
    with_key = keyed(bound)

    # The secret (or the chat's key) is what lets a page in; the origin check keeps out pages that
    # aren't Tlav's own address form at all.
    def origin_ok(origin: Optional[str], host: Optional[str] = None) -> bool:
        return not origin or _local_origin(origin) or (with_key and _web_origin(origin, host or ""))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):        # quiet: no line per request
            pass

        def _cors(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin_ok(origin, self.headers.get("Host")):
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

        def _remote(self) -> bool:
            ip = self.client_address[0]
            if ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                return False
            try:                 # the computer itself, reaching its own network address (the chat bound to it)
                return ip != self.connection.getsockname()[0]
            except OSError:
                return True

        def _allowed(self) -> bool:
            ok = origin_ok(self.headers.get("Origin"), self.headers.get("Host")) and self._secret_ok()
            if not ok:
                self._send(403, {"error": "not allowed"})
            return ok

        def _secret_ok(self) -> bool:
            # the page's secret works from this computer only; others (and this computer too, once the
            # chat is opened) bring the chat's key
            if not self._remote() and secrets.compare_digest(self.headers.get("X-Tlav-Token") or "", token()):
                return True
            if with_key:
                from . import remote
                auth = self.headers.get("Authorization") or ""
                given = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
                return bool(given) and secrets.compare_digest(given, remote.key())
            return False

        def do_OPTIONS(self):             # the browser asks first: only Tlav's own page may come in
            origin = self.headers.get("Origin")
            ok = bool(origin) and origin_ok(origin, self.headers.get("Host"))
            self.send_response(204 if ok else 403)
            if ok:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Access-Control-Allow-Headers", "X-Tlav-Token, Authorization, Content-Type")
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
                rows = models()
                if self._remote():          # a phone: picture/voice/music pages open on the computer only
                    rows = [dict(r, here_only=True) if r.get("kind") != "chat" else r for r in rows]
                return self._send(200, {"models": rows})
            if self.path == "/switch":
                return self._send(200, switch.state)
            if self.path == "/online":
                from . import online
                return self._send(200, online.status())
            if self.path == "/skills":
                from . import skills
                return self._send(200, {"skills": skills.all_skills(), "here": not self._remote()})
            self._send(404, {"error": "unknown"})

        def do_POST(self):
            if not self._allowed():
                return
            if self.path in ("/hands", "/flows"):             # the chat's Hands and Workflows buttons: only for the person at this computer
                if self._remote():
                    return self._send(403, {"error": ("Hands works" if self.path == "/hands" else "Workflows are made") + " at the computer running Tlav."})
                try:
                    if self.path == "/flows":
                        from .flows import app as flows
                        return self._send(200, {"url": flows.in_background()})
                    from .hands import app
                    return self._send(200, {"url": app.in_background()})
                except (RuntimeError, OSError) as e:
                    return self._send(500, {"error": str(e)[:300]})
            ours = self.path in ("/skills/look", "/skills/read", "/skills/save", "/skills/remove")
            if not ours and self.path not in ("/switch", "/online/allow", "/online/read", "/online/search"):
                return self._send(404, {"error": "unknown"})
            try:
                n = max(0, min(int(self.headers.get("Content-Length") or 0), 12_000_000 if ours else 65536))   # never read "until the end"
                body = json.loads(self.rfile.read(n) or b"{}")
                path, media_id = str(body.get("path") or ""), str(body.get("media") or "")
            except (ValueError, AttributeError):
                return self._send(400, {"error": "bad request"})
            if ours:
                return self._send(*own_skills(self.path[8:], body, self._remote()))
            if self.path.startswith("/online/"):
                return self._send(*go_online(self.path[8:], body))
            err = switch.begin(path, media_id, remote=self._remote())
            if err:
                return self._send(409, {"error": err})
            self._send(200, switch.state)
    return Handler


def serve(port: int, host: str = HOST) -> None:
    """`tlav web-helper`: run until no model has run for a minute."""
    switch = Switch()
    httpd = ThreadingHTTPServer((host, port), make_handler(switch, host))
    httpd.daemon_threads = True
    me = os.getpid()
    # Its own process number, now that it listens. On Windows, Python in a virtual environment (as the npm
    # launcher makes it) is a small program that starts the real Python as a second process: the number
    # Tlav saved when starting the helper is that small program's, not this one's.
    config.save_state(switch_pid=me, switch_port=port, switch_host=host, switch_version=__version__)

    def mine(st: dict) -> bool:
        """Still the helper Tlav uses: a newer one always listens on another port (this one holds its own)."""
        return st.get("switch_port") == port and (st.get("switch_host") or HOST) == host

    def watch():
        quiet_since = None
        while True:
            time.sleep(WATCH_EVERY)
            st = config.load_state()
            if not mine(st):
                break                          # a newer helper took over
            # a chat model, a picture/voice/music page, or one still loading (a big picture model on a
            # processor can take minutes before it answers: the page then still needs its way back)
            up = server.pid_alive(st.get("server_pid")) or server.pid_alive(st.get("server_starting"))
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
        if mine(config.load_state()):
            config.save_state(switch_pid=None)


def page_info(chat_host: Optional[str] = None) -> Optional[Dict]:
    """For tlav.json and the picture pages: where the model menu's helper is (it always shows: with
    one model it offers to get more). None when no model is downloaded at all."""
    from . import cli
    if not cli._chat_models() and not media_models():
        return None
    return ensure(chat_host)

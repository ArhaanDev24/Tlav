"""Paths and persisted state under ~/.tlav (override with TLAV_HOME)."""

import contextlib
import http.client
import json
import os
import threading
import time
import urllib.request
from pathlib import Path


def home() -> Path:
    p = Path(os.environ.get("TLAV_HOME") or Path.home() / ".tlav").expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = home() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def runtime_dir() -> Path:
    p = home() / "runtime"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _state_file() -> Path:
    return home() / "state.json"


# The type each saved setting has. A value of another type (a file edited by hand, a damaged disk,
# a setting an older Tlav saved differently) counts as not set, instead of crashing every command.
_TYPES = {
    dict: ("active", "hardware", "studio", "media_choice", "hints_seen", "benchmark", "studio_crash", "tuned_threads", "gpu_report", "better_offer",
           "real_benchmarks",
           "media_found"),
    (int, float): ("calibration", "better_checked_at", "discover_failed_at", "media_find_failed_at",
                   "gpu_calibration", "gpu_looked_at", "gpu_engine_tried"),
    list: ("llib_check", "cluster", "across", "studio_processor", "studio_args", "server_rpc"),
    int: ("hands_port", "server_pid", "switch_pid", "switch_port", "keeper_pid", "port", "home_port", "server_starting"),
    str: ("hands_mode", "server_url", "server_host", "chat_host", "purpose", "mode", "notes_seen", "web_token", "studio_running",
          "runtime_bin", "runtime_source", "setup_best", "online", "switch_host", "switch_version", "web_tools_failed",
          "sd_bin", "sd_tag", "sd_build", "sd_gpu_tried", "gpu_choice", "old_mac_engine_failed", "music_engines"),
    bool: ("llib_hidden", "llib_toured", "gpu_offload", "server_keyed"),
}


def _sane(st: dict) -> dict:
    for kind, keys in _TYPES.items():
        for k in keys:
            v = st.get(k)
            if v is not None and (not isinstance(v, kind) or (kind is not bool and isinstance(v, bool))):
                del st[k]
    if not 0 < (1 if st.get("hands_port") is None else st["hands_port"]) < 65536:
        del st["hands_port"]
    if len(st.get("llib_check") or [0, 0]) != 2:
        del st["llib_check"]
    act = st.get("active")
    if act and not (isinstance(act.get("path"), str) and all(isinstance(act.get(k) or {}, dict) for k in ("plan", "settings"))):
        del st["active"]                  # the set-up model's record is unreadable: set it up again
    if st.get("studio") and not isinstance(st["studio"].get("id"), str):
        del st["studio"]
    if not all(isinstance(w, dict) and isinstance(w.get("endpoint"), str) for w in st.get("cluster") or []):
        st["cluster"] = [w for w in st["cluster"] if isinstance(w, dict) and isinstance(w.get("endpoint"), str)]
    return st


NEW_PORT = 28765      # new installs: an uncommon port, so Tlav rarely meets another program on it


def default_port() -> int:
    """The port Tlav's chat (and its page) uses: the one you set (`tlav port N`); otherwise the one this
    install already used, so the browser keeps its saved chats (they belong to the address); otherwise,
    on a new install, an uncommon one."""
    st = load_state()
    p = st.get("port")
    if isinstance(p, int) and 1 <= p <= 65535:
        return p
    home_port = st.get("home_port")      # its own, when it last had to move to the next one for once
    if isinstance(home_port, int) and 1 <= home_port <= 65535:
        return home_port
    try:
        from urllib.parse import urlsplit
        used = urlsplit(st.get("server_url") or "").port
    except ValueError:
        used = None
    if used:
        return used                  # where it last ran (installs from before this setting: 8080)
    return NEW_PORT


def load_state(must: bool = False) -> dict:
    """The saved settings. `must`: they are about to be written back, so a file that is there but can't be
    read right now (a virus scanner has it open on Windows) is tried again, and never taken for an empty one."""
    for attempt in range(20):
        try:
            st = json.loads(_state_file().read_text())
            return _sane(st) if isinstance(st, dict) else {}     # a damaged file must not crash every command
        except (ValueError, RecursionError):
            return {}
        except FileNotFoundError:
            return {}
        except OSError:
            if not must:
                return {}
            if attempt == 19:
                raise
            time.sleep(0.05)
    return {}


_SAVE_LOCK = threading.Lock()


@contextlib.contextmanager
def file_lock(name: str, wait: float = 5.0, stale: float = 10.0):
    """Only one Tlav program at a time in here (the chat, the web chat's helper, the keeper, your apps...).
    A lock left by a program that was killed is ignored after `stale` seconds, and nobody waits longer than
    `wait`: going on without it beats not going on."""
    path, mine, t0 = home() / name, False, time.time()
    while not mine:
        try:
            os.close(os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            mine = True
        except (FileExistsError, PermissionError) as e:      # (Windows: "denied" while the other one deletes it)
            if isinstance(e, PermissionError) and os.name != "nt":
                break                                        # a folder that can't be written: no lock there
            try:
                old = time.time() - path.stat().st_mtime > stale
            except OSError:
                old = False
            if old:
                try:
                    path.unlink()
                except OSError:
                    break
            elif time.time() - t0 > wait:
                break
            else:
                time.sleep(0.01)
        except OSError:                                      # a full disk...
            break
    try:
        yield
    finally:
        if mine:
            try:
                path.unlink()
            except OSError:
                pass


def save_state(**updates) -> dict:
    # one save at a time in this process (background checks and the model menu save from their own
    # threads), and one program at a time: two that read, changed and wrote at the same moment lost what
    # the other one had just saved (the number of a running engine, say)
    with _SAVE_LOCK, file_lock("state.lock"):
        state = load_state(must=True)
        state.update(updates)
        # write a new file and swap it in: a crash or power cut never leaves a half-written state.json
        path = _state_file()
        tmp = path.with_name(f".state.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:          # Windows: another Tlav process has it open for a moment
                if attempt == 19:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                time.sleep(0.05)
        return state


# Tlav's own engines (this PC, or a helper or chat on the person's own network) are never behind a
# proxy. urllib follows HTTP_PROXY for every address, 127.0.0.1 too, so on a work computer with a proxy
# set Tlav couldn't reach its own engine and waited 15 minutes for nothing.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def local_open(req, timeout: float = 30):
    """urlopen for Tlav's own engines: straight there, never through a proxy. What answers may be another program
    that took the port and doesn't speak HTTP: that is an OSError too, like nobody answering."""
    try:
        return _LOCAL.open(req, timeout=timeout)
    except http.client.HTTPException as e:
        raise ConnectionError(f"no web server there ({type(e).__name__})") from None

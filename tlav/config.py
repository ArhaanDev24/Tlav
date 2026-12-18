"""Paths and persisted state under ~/.tlav (override with TLAV_HOME)."""

import json
import os
import threading
import time
import urllib.request
from pathlib import Path


def home() -> Path:
    p = Path(os.environ.get("TLAV_HOME", Path.home() / ".tlav")).expanduser()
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
    dict: ("active", "hardware", "studio", "media_choice", "hints_seen", "benchmark", "studio_crash", "tuned_threads"),
    (int, float): ("calibration",),
    list: ("cluster", "studio_processor", "studio_args", "server_rpc"),
    int: ("server_pid", "switch_pid", "switch_port", "keeper_pid", "port", "server_starting"),
    str: ("server_url", "server_host", "chat_host", "purpose", "mode", "notes_seen", "web_token", "studio_running",
          "runtime_bin", "setup_best"),
    bool: ("llib_hidden",),
}


def _sane(st: dict) -> dict:
    for kind, keys in _TYPES.items():
        for k in keys:
            v = st.get(k)
            if v is not None and (not isinstance(v, kind) or (kind is not bool and isinstance(v, bool))):
                del st[k]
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
    try:
        from urllib.parse import urlsplit
        used = urlsplit(st.get("server_url") or "").port
    except ValueError:
        used = None
    if used:
        return used                  # where it last ran (installs from before this setting: 8080)
    return NEW_PORT


def load_state() -> dict:
    try:
        st = json.loads(_state_file().read_text())
    except (OSError, ValueError):
        return {}
    return _sane(st) if isinstance(st, dict) else {}     # a damaged file must not crash every command


_SAVE_LOCK = threading.Lock()


def save_state(**updates) -> dict:
    # one save at a time in this process (background checks and the model menu save from their own
    # threads), each with its own temporary file: two saves never write into the same file
    with _SAVE_LOCK:
        state = load_state()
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
    """urlopen for Tlav's own engines: straight there, never through a proxy."""
    return _LOCAL.open(req, timeout=timeout)

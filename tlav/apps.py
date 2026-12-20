"""Models for your own apps (`tlav api`): an app picks one of the downloaded models, starts it on a port of
its own, asks how it's doing and stops it, all without touching the model you chat with or its settings.

Each app's model runs as its own llama-server (the OpenAI-compatible API: /v1/chat/completions), under a
name the app chooses ("watson", say), recorded in ~/.tlav/apps.json. `tlav stop` and switching chat
models leave these alone; `tlav api stop NAME` ends one. Before a start Tlav checks the computer has the
memory for it (preflight), so an expensive request doesn't push the computer into swapping.

Every command prints JSON with --json, for programs. That JSON is a stable interface, version API_VERSION
(docs/API.md): within a version fields are only ever added, never renamed or removed, and a failure is
one JSON object with an error code from ERRORS and the exit code that goes with it. Nothing here runs
unless an app asks: setup, the chat and `tlav` itself never touch it.
"""
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import config, server

API_VERSION = 1
FIRST_PORT = 28800          # apps' own ports start here (the chat's default is 28765)

# Every failure an app can get, with its exit code. Codes are part of the interface: never renumbered.
ERRORS = {
    "bad_request": 2,         # a missing or malformed argument (an app name, a question...)
    "model_not_found": 3,     # no downloaded model by that name or path
    "model_ambiguous": 3,     # the name fits more than one model
    "name_in_use": 4,         # the app name already runs another model
    "port_busy": 5,
    "not_enough_memory": 6,   # preflight: too big for this computer (--force overrides)
    "model_changed": 7,       # the file isn't the version the app pinned
    "not_running": 8,         # ask/status on an app whose model isn't running
    "engine_failed": 9,       # the engine stopped while starting (the reason is in the message)
    "timeout": 10,            # it didn't become ready in time
    "engine_missing": 11,     # the AI engine isn't installed
    "references_invalid": 12, # a references file Tlav can't read
    "internal": 1,
}


class ApiError(ValueError, RuntimeError):
    """A failure with a stable code from ERRORS (a ValueError and a RuntimeError, as before codes existed)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code if code in ERRORS else "internal"

    @property
    def exit_code(self) -> int:
        return ERRORS[self.code]

    def to_dict(self) -> dict:
        return {"api_version": API_VERSION, "ok": False, "error": {"code": self.code, "message": str(self)}}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")


# ------------------------------------------------------------------ the record

def _file() -> Path:
    return config.home() / "apps.json"


def _load() -> Dict[str, dict]:
    try:
        data = json.loads(_file().read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def _save(data: Dict[str, dict]) -> None:
    tmp = _file().with_name(f".apps.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, _file())


def _check_name(name: str) -> str:
    if not NAME.match(name or ""):
        raise ApiError("bad_request", "An app's name is 1-40 letters, digits, '-', '_' or '.', starting with a letter or digit.")
    return name


def pids() -> set:
    """The engines apps started that still run: `tlav stop` must not take them for lost ones of its own."""
    return {r["pid"] for r in _load().values() if isinstance(r.get("pid"), int) and server.pid_alive(r["pid"])}


# ------------------------------------------------------------------ models and memory

def models(details: bool = False) -> List[dict]:
    """The downloaded chat models an app can pick: {name, path, size_gb, chat_model}; with details, also
    each one's compression and fingerprint (its version, for pinning) and what its header says."""
    from . import remove
    active = (config.load_state().get("active") or {}).get("path")
    out = []
    for f in remove.model_files():
        if f.label or f.unfinished or f.path.name.lower().startswith("mmproj"):
            continue
        row = {"name": f.path.stem, "path": str(f.path), "size_gb": round(f.size / 1024 ** 3, 2),
               "chat_model": str(f.path) == active}
        if details:
            try:
                row.update({k: v for k, v in describe(f.path).items() if k not in row})
            except OSError:
                pass
        out.append(row)
    return out


def find_model(wanted: str) -> Path:
    """A model by its path, or by its name (or part of it) as `tlav api models` lists it."""
    p = Path(wanted).expanduser()
    if p.is_file():
        return p
    from . import remove
    files = [f for f in remove.model_files() if not f.label and not f.unfinished
             and not f.path.name.lower().startswith("mmproj")]
    hit = remove.match(files, wanted)
    if len(hit) == 1:
        return hit[0].path
    if hit:
        raise ApiError("model_ambiguous", f"'{wanted}' matches {len(hit)} models ({', '.join(f.path.stem for f in hit)}): "
                       "use more of the name, or the file's path.")
    raise ApiError("model_not_found", f"No downloaded model matches '{wanted}'. `tlav api models` lists them.")


def fingerprint(path: Path) -> str:
    """A model file's version, for pinning: its size and the first and last 4 MB, hashed (seconds, even
    for a 30 GB file, and any re-download, re-quantization or edit changes it). "gguf1:" + 24 hex digits."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    chunk = 4 * 1024 * 1024
    with open(p, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(chunk, size - chunk))
            h.update(f.read(chunk))
    return "gguf1:" + h.hexdigest()[:24]


def describe(path: Path) -> dict:
    """What a model file is, for reports and pinning: name, size, compression, fingerprint, and from its
    header the architecture, parameters and context length when they can be read."""
    p = Path(path)
    out = {"name": p.stem, "path": str(p), "size_gb": round(p.stat().st_size / 1024 ** 3, 3),
           "quant": _quant_of(p.name), "fingerprint": fingerprint(p)}
    try:
        from . import gguf
        info = gguf.read(str(p))
        out.update(arch=info.arch, params_b=round(info.n_params / 1e9, 3) if info.n_params else None,
                   layers=info.layers, context_length=info.context_length)
    except Exception:  # noqa: BLE001 - an odd header: the rest still describes it
        pass
    return out


def _quant_of(filename: str) -> Optional[str]:
    m = re.search(r"[-.](I?Q\d[A-Z0-9_]*|MXFP4[A-Z0-9_]*|F16|BF16|F32)(?=\.gguf$|-)", filename, re.I)
    return m.group(1).upper() if m else None


def kv_gb(path: Path, ctx: int) -> float:
    """The chat memory (KV cache) a model needs for `ctx` tokens, from its file's header (16-bit cache)."""
    try:
        from . import gguf
        info = gguf.read(str(path))
        groups = info.kv_groups or [[info.layers, info.kv_heads, info.head_dim, 0]]
        total = sum(n * heads * dim * 2 * 2 * (min(ctx, window) if window else ctx) for n, heads, dim, window in groups)
        return total / 1024 ** 3
    except Exception:  # noqa: BLE001 - an unreadable header: a rough share of the file instead
        return path.stat().st_size / 1024 ** 3 * 0.08 * max(1, ctx // 4096)


def free_ram_gb() -> tuple:
    """(total, available right now) in GB, read fresh (setup's saved numbers may be days old)."""
    from .hardware import _ram
    try:
        total, avail = _ram()
        return round(total, 2), round(avail, 2)
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


HEADROOM_GB = 1.0   # less than this left free after loading is tight: a pilot run with 0.16 GB free answered
                    # at 3.3 words a second where a smaller file managed 7.8 (not proof of the cause, but a risk)


def preflight(path: Path, ctx: int = 4096, need_gb: Optional[float] = None, what: str = "run") -> dict:
    """Will this fit in the memory that is free right now? {level: ok | tight | too_big, message, numbers}.
    tight: it fits only by pushing other programs out (the computer slows down, swaps); too_big: more than
    the whole RAM Tlav lets a model use. A graphics card takes part of a model, so with one this is cautious."""
    from .hardware import detect
    from .planner import system_ram_budget_gb
    size = path.stat().st_size / 1024 ** 3 if path and path.exists() else 0.0
    kv = kv_gb(path, ctx) if size else 0.0
    need = need_gb if need_gb is not None else size + kv + 0.4          # + the engine itself
    total, avail = free_ram_gb()
    hw = detect()
    budget = system_ram_budget_gb(hw)
    gpu = hw.gpu_vram_gb if hw.uses_gpu else 0.0
    out = {"what": what, "model": path.name if path else "", "model_gb": round(size, 2), "kv_gb": round(kv, 2),
           "need_gb": round(need, 2), "ram_total_gb": total, "ram_available_gb": avail,
           "ram_budget_gb": round(budget, 2), "gpu_gb": round(gpu, 1), "ctx": ctx}
    if need > budget + gpu:
        level = "too_big"
        msg = (f"It needs about {need:.1f} GB, more than the {budget:.1f} GB of RAM a model may use on this computer"
               + (f" plus its {gpu:.0f} GB graphics card" if gpu else "") + ". Pick a smaller model or a shorter context.")
    elif need > avail * 0.9 + gpu:
        level = "tight"
        msg = (f"It needs about {need:.1f} GB and {avail:.1f} GB is free right now: other programs would be pushed "
               "out and the computer may slow down or swap. Close what you can first.")
    elif avail + gpu - need < HEADROOM_GB:
        level = "tight"
        msg = (f"It fits, but leaves under {HEADROOM_GB:g} GB free (it needs about {need:.1f} GB of {avail:.1f} GB): with "
               "so little room it can run much slower. Close what you can, or pick a smaller file.")
    else:
        level = "ok"
        msg = f"It needs about {need:.1f} GB; {avail:.1f} GB is free."
    out.update(level=level, ok=level == "ok", message=msg, headroom_gb=round(avail + gpu - need, 2))
    return out


# ------------------------------------------------------------------ start, status, stop

def _url(host: str, port: int) -> str:
    return f"http://{server.url_host(host)}:{port}"


def _alive(rec: dict) -> bool:
    pid = rec.get("pid")
    return bool(pid) and server.pid_alive(pid) and server.is_engine(pid)


STATES = ("running", "loading", "stopped", "unknown")   # stopped: it was started and isn't running now


def status(name: Optional[str] = None) -> List[dict]:
    """Each app model (or the one named): its state, url, model and version, what it uses now, and the
    RAM free now. state is one of STATES (running and loading also as the older booleans)."""
    data = _load()
    names = [name] if name else sorted(data)
    total, avail = free_ram_gb()
    out = []
    for n in names:
        rec = data.get(n)
        if not rec:
            out.append({"api_version": API_VERSION, "name": n, "state": "unknown", "running": False, "known": False,
                        "ram_total_gb": total, "ram_available_gb": avail})
            continue
        alive = _alive(rec)
        url = rec.get("url", "")
        row = {"api_version": API_VERSION, "name": n, "known": True, "running": bool(alive and server.healthy(url)),
               "loading": False, "pid": rec.get("pid") if alive else None, "url": url, "api": url + "/v1" if url else "",
               "port": rec.get("port"), "model": rec.get("model"), "model_path": rec.get("path"),
               "fingerprint": rec.get("fingerprint"), "pinned": rec.get("pin"), "ctx": rec.get("ctx"),
               "threads": rec.get("threads"), "gpu_layers": rec.get("gpu_layers"), "started": rec.get("started"),
               "log": rec.get("log"), "ram_total_gb": total, "ram_available_gb": avail}
        if alive:
            row["loading"] = not row["running"]
            row["memory_gb"] = server.memory_gb(rec["pid"])
            if rec.get("started_at"):
                row["uptime_s"] = int(time.time() - rec["started_at"])
        row["state"] = "running" if row["running"] else "loading" if row["loading"] else "stopped"
        out.append(row)
    return out


def resources() -> dict:
    """What this computer has and what the apps' models use now: for an app deciding where a task goes."""
    from .hardware import detect
    from .planner import system_ram_budget_gb
    hw = detect()
    total, avail = free_ram_gb()
    rows = [r for r in status() if r.get("pid")]
    used = sum(((r.get("memory_gb") or {}).get("used") or 0.0) for r in rows)
    return {"api_version": API_VERSION, "ram_total_gb": total, "ram_available_gb": avail,
            "ram_budget_gb": round(system_ram_budget_gb(hw), 2), "cores": hw.physical_cores, "threads": hw.logical_cores,
            "cpu": hw.cpu_model, "simd": hw.simd, "os": hw.os_name, "arch": hw.arch,
            "gpu": {"kind": hw.gpu, "name": hw.gpu_name, "vram_gb": hw.gpu_vram_gb, "memory": hw.gpu_kind or None,
                    "used_by_tlav": hw.uses_gpu or hw.gpu == "metal"},
            "apps": [{"name": r["name"], "state": r["state"], "model": r["model"], "memory_gb": r.get("memory_gb"),
                      "port": r.get("port")} for r in rows],
            "apps_memory_gb": round(used, 2)}


def version() -> dict:
    """The interface's version, Tlav's and the engine's: an app checks these once at start."""
    from . import __version__, runtime
    return {"api_version": API_VERSION, "tlav": __version__, "engine": runtime.llama_tag(),
            "engine_installed": bool(runtime.find("llama-server")), "errors": dict(ERRORS), "states": list(STATES)}


def start(model: str, name: str = "app", port: Optional[int] = None, ctx: int = 4096, threads: Optional[int] = None,
          host: str = "127.0.0.1", gpu_layers: Optional[int] = None, api_key: Optional[str] = None,
          force: bool = False, wait: int = 900, pin: Optional[str] = None) -> dict:
    """Start a downloaded model for an app, on a port of its own, and wait until it answers. The chat's
    model and settings stay as they are. Returns its status (with the preflight).
    pin: the fingerprint the app expects (from `tlav api models --details`): a different file is refused."""
    _check_name(name)
    path = find_model(model)
    fp = fingerprint(path)
    if pin and pin.strip() != fp:
        raise ApiError("model_changed", f"{path.name} isn't the version this app pinned: its fingerprint is {fp}, "
                                        f"the app expects {pin.strip()}. It was replaced or re-downloaded since.")
    data = _load()
    old = data.get(name)
    if old and _alive(old):
        if Path(old.get("path", "")) == path and old.get("ctx") == ctx:
            return dict(status(name)[0], already=True)
        raise ApiError("name_in_use", f"'{name}' already runs {old.get('model')} at {old.get('url')}. Stop it first: "
                                      f"tlav api stop --name {name}")
    check = preflight(path, ctx)
    if check["level"] == "too_big" and not force:
        raise ApiError("not_enough_memory", check["message"] + " (--force starts it anyway.)")
    from .hardware import detect
    from . import runtime
    hw = detect()
    taken = {r.get("port") for k, r in data.items() if k != name and _alive(r)}
    chat_port = config.default_port()
    want = port or FIRST_PORT
    while not port and (want in taken or want == chat_port):
        want += 1
    got = server.pick_port(host, want, strict=True)
    if port and got != port:
        raise ApiError("port_busy", f"Port {port} is busy (another program uses it). Pick another, or leave --port out.")
    args = ["-m", str(path), "--host", host, "--port", str(got), "-c", str(ctx),
            "-t", str(threads or hw.physical_cores or 1)]
    if gpu_layers is not None:
        args += ["-ngl", str(gpu_layers)]
    key_file = None
    if api_key:
        key_file = config.home() / "apps" / f"{name}.key"
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(api_key)
        try:
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        args += ["--api-key-file", str(key_file)]
    log = config.home() / "apps" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    kw = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    try:
        exe = runtime.require("llama-server")
    except runtime.RuntimeMissing as e:
        raise ApiError("engine_missing", str(e)) from None
    with open(log, "w") as lf:
        try:
            proc = subprocess.Popen([exe] + args, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, **kw)
        except OSError as e:
            runtime.check_not_blocked(e, exe)
            raise
    url = _url(host, got)
    data[name] = {"pid": proc.pid, "port": got, "host": host, "url": url, "model": path.stem, "path": str(path),
                  "ctx": ctx, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "started_at": time.time(), "log": str(log),
                  "keyed": bool(api_key), "fingerprint": fp, "pin": pin.strip() if pin else None,
                  "threads": threads or hw.physical_cores or 1, "gpu_layers": gpu_layers}
    _save(data)
    t0 = time.time()
    while time.time() - t0 < wait:
        if proc.poll() is not None:
            _forget(name)
            raise ApiError("engine_failed", server.why_failed(log, proc.returncode))
        if server.healthy(url):
            return dict(status(name)[0], preflight=check)
        time.sleep(0.5)
    server._end(proc.pid)
    _forget(name)
    raise ApiError("timeout", f"The model didn't become ready in {wait} seconds. Details: {log}")


def _forget(name: str) -> None:
    data = _load()
    if data.pop(name, None) is not None:
        _save(data)


def stop(name: str) -> bool:
    """End an app's model. True when one was running."""
    _check_name(name)
    rec = _load().get(name)
    if not rec:
        return False
    running = _alive(rec)
    if running:
        server._end(rec["pid"])
    _forget(name)
    return running


def stop_all() -> int:
    """End every app's model (uninstall). Returns how many ran."""
    return sum(stop(n) for n in list(_load()))


def ask(name: str, question: str, references: Optional[dict] = None, system: Optional[str] = None,
        max_tokens: int = 512, temperature: float = 0.2, api_key: Optional[str] = None) -> dict:
    """One question to an app's running model, with reference records (refs.py) when given."""
    import urllib.request
    from . import refs
    row = status(name)[0]
    if not row.get("running"):
        raise ApiError("not_running", f"'{name}' isn't running. Start it:  tlav api start MODEL --name {name}")
    msgs = refs.messages(question, references, system)
    body = json.dumps({"messages": msgs, "max_tokens": max_tokens, "temperature": temperature}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(row["url"] + "/v1/chat/completions", body, headers)
    t0 = time.time()
    with config.local_open(req, timeout=1800) as r:
        out = json.load(r)
    choice = (out.get("choices") or [{}])[0]
    answer = (choice.get("message") or {}).get("content") or ""
    return {"api_version": API_VERSION, "answer": answer, "finish_reason": choice.get("finish_reason"),
            "model": row.get("model"), "fingerprint": row.get("fingerprint"), "seconds": round(time.time() - t0, 2),
            "usage": out.get("usage"),
            "references": dict(refs.summary(references), cited=refs.cited(answer, references))
            if references is not None else None}

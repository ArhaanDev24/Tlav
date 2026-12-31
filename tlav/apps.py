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
import contextlib
import hashlib
import http.client
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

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
    if not NAME.fullmatch(name or ""):
        raise ApiError("bad_request", "An app's name is 1-40 letters, digits, '-', '_' or '.', starting with a letter or digit.")
    return name


def pids() -> set:
    """The engines apps started that still run: `tlav stop` must not take them for lost ones of its own."""
    return {r["pid"] for r in _load().values() if isinstance(r.get("pid"), int) and _alive(r)}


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


def card_memory(hw) -> dict:
    """The graphics card as the engine sees it now: {"total", "free"} in GB, both 0 when it can't reach one. The
    free part is what other programs (and other models) leave; None when nobody can say."""
    from . import runtime
    if hw.gpu == "metal":
        return {"total": 0.0, "free": 0.0}              # Apple: one memory, counted as RAM
    devices = runtime.gpu_devices()
    if devices == []:
        return {"total": 0.0, "free": 0.0}
    got = runtime.device_memory(devices, hw.gpu_name)
    if got:
        return {"total": got[0], "free": got[1]}
    return {"total": hw.gpu_vram_gb if hw.uses_gpu else 0.0, "free": None}      # an engine that doesn't list its devices


def on_card_gb(path: Path, layers: int, kv: float) -> float:
    """What `--gpu-layers N` really puts on the card: the output layer first, then the last N-1 layers, each with
    its part of the chat memory, and the engine's working buffers (checked against the engine's own log)."""
    from .planner import GPU_BUFFERS_GB
    if layers <= 0:
        return 0.0
    size = path.stat().st_size / 1024 ** 3
    try:
        from . import gguf
        info = gguf.read(str(path))
        blocks = info.block_bytes
        if not blocks or not sum(blocks.values()):
            raise ValueError("no layer sizes")
        last = sorted(blocks)[max(0, len(blocks) - (layers - 1)):] if layers > 1 else []
        gb = (info.output_bytes + sum(blocks[i] for i in last)) / 1024 ** 3
        return min(size, gb) + kv * len(last) / len(blocks) + GPU_BUFFERS_GB
    except Exception:  # noqa: BLE001 - an unreadable header: as if it had 32 equal layers
        return (size + kv) * min(1.0, layers / 33) + GPU_BUFFERS_GB


ENGINE_KEEPS_FREE_GB = 1.0      # without --gpu-layers the engine fills the card itself, up to this much


def preflight(path: Path, ctx: int = 4096, need_gb: Optional[float] = None, what: str = "run",
              gpu_layers: Optional[int] = None) -> dict:
    """Will this fit in the memory that is free right now? {level: ok | tight | too_big, message, numbers}.
    tight: it fits only by pushing other programs out (the computer slows down, swaps); too_big: more than
    the whole RAM Tlav lets a model use. A graphics card counts for what will really be on it: the layers asked
    for (gpu_layers), or what the engine fits in the card's free memory by itself."""
    from .hardware import detect
    from .planner import GPU_BUFFERS_GB, file_ram_gb, system_ram_budget_gb
    size = path.stat().st_size / 1024 ** 3 if path and path.exists() else 0.0
    kv = kv_gb(path, ctx) if size else 0.0
    need = need_gb if need_gb is not None else (file_ram_gb(path) if size else 0.0) + kv + 0.4          # + the engine itself
    total, avail = free_ram_gb()
    hw = detect()
    budget = system_ram_budget_gb(hw)
    card = {"total": 0.0, "free": 0.0} if gpu_layers == 0 else card_memory(hw)
    room = card["free"] if card["free"] is not None else card["total"] * 0.85
    wanted, over = 0.0, 0.0
    if card["total"] and gpu_layers is not None and size:
        wanted = on_card_gb(path, gpu_layers, kv)
        over = max(0.0, wanted - room)                 # the engine doesn't start with more than the card takes
    elif card["total"]:
        wanted = min(need + GPU_BUFFERS_GB, max(0.0, room - ENGINE_KEEPS_FREE_GB))
    held = max(0.0, min(wanted, room) - (GPU_BUFFERS_GB if wanted else 0.0))      # of the model, out of the RAM
    ram = max(0.0, need - held)
    out = {"what": what, "model": path.name if path else "", "model_gb": round(size, 2), "kv_gb": round(kv, 2),
           "need_gb": round(need, 2), "ram_total_gb": total, "ram_available_gb": avail,
           "ram_budget_gb": round(budget, 2), "gpu_gb": round(card["total"], 1), "ctx": ctx,
           "gpu_layers": gpu_layers, "gpu_free_gb": None if card["free"] is None else round(card["free"], 2),
           "gpu_need_gb": round(wanted, 2), "ram_need_gb": round(ram, 2)}
    split = f" ({held:.1f} GB more goes on the graphics card)" if held else ""
    if need > budget + card["total"]:
        level = "too_big"
        msg = (f"It needs about {need:.1f} GB, more than the {budget:.1f} GB of RAM a model may use on this computer"
               + (f" plus its {card['total']:.0f} GB graphics card" if card["total"] else "")
               + ". Pick a smaller model or a shorter context.")
    elif over:
        level = "tight"
        msg = (f"{gpu_layers} layers need about {wanted:.1f} GB on the graphics card and {room:.1f} GB of it is free: the "
               "engine may not start. Ask for fewer layers, or leave --gpu-layers out and the engine fits them itself.")
    elif ram > avail * 0.9:
        level = "tight"
        msg = (f"It needs about {ram:.1f} GB of RAM{split} and {avail:.1f} GB is free right now: other programs would be "
               "pushed out and the computer may slow down or swap. Close what you can first.")
    elif avail - ram < HEADROOM_GB:
        level = "tight"
        msg = (f"It fits, but leaves under {HEADROOM_GB:g} GB free (it needs about {ram:.1f} GB of {avail:.1f} GB{split}): with "
               "so little room it can run much slower. Close what you can, or pick a smaller file.")
    else:
        level = "ok"
        msg = f"It needs about {ram:.1f} GB of RAM{split}; {avail:.1f} GB is free."
    if gpu_layers and not card["total"] and hw.gpu != "metal":
        msg += " The AI engine can't reach a graphics card, so all of it runs from RAM."
    out.update(level=level, ok=level == "ok", message=msg, headroom_gb=round(avail - ram, 2))
    return out


# ------------------------------------------------------------------ start, status, stop

def _url(host: str, port: int) -> str:
    return f"http://{server.url_host(host)}:{port}"


def _alive(rec: dict) -> bool:
    pid = rec.get("pid")
    return bool(pid) and server.pid_alive(pid) and server.is_engine(pid)


def _answers(rec: dict) -> bool:
    """Its engine is ready. (The picture engine says so at another address.)"""
    return server.get_json(rec["url"] + rec["health"]) is not None if rec.get("health") else server.healthy(rec.get("url", ""))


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
        row = {"api_version": API_VERSION, "name": n, "known": True, "running": bool(alive and _answers(rec)),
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
    card = card_memory(hw)
    used = sum(((r.get("memory_gb") or {}).get("used") or 0.0) for r in rows)
    return {"api_version": API_VERSION, "ram_total_gb": total, "ram_available_gb": avail,
            "ram_budget_gb": round(system_ram_budget_gb(hw), 2), "cores": hw.physical_cores, "threads": hw.logical_cores,
            "cpu": hw.cpu_model, "simd": hw.simd, "os": hw.os_name, "arch": hw.arch,
            "gpu": {"kind": hw.gpu, "name": hw.gpu_name, "vram_gb": hw.gpu_vram_gb,
                    "vram_free_gb": None if card["free"] is None or not card["total"] else round(card["free"], 2), "memory": hw.gpu_kind or None,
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
          force: bool = False, wait: int = 900, pin: Optional[str] = None, more: Optional[List[str]] = None,
          stopped: Callable[[], bool] = lambda: False) -> dict:
    """Start a downloaded model for an app, on a port of its own, and wait until it answers. The chat's
    model and settings stay as they are. Returns its status (with the preflight).
    pin: the fingerprint the app expects (from `tlav api models --details`): a different file is refused.
    more: further options for the engine (Workflows: the picture part). stopped: give up while it loads."""
    _check_name(name)
    for what, v in (("--ctx", ctx), ("--threads", threads), ("--wait", wait)):
        if v is not None and v < 1:          # (the engine reads a context of 0 as "all the model has")
            raise ApiError("bad_request", f"{what} must be 1 or more (got {v}).")
    path = find_model(model)
    fp = fingerprint(path)
    if pin and pin.strip() != fp:
        raise ApiError("model_changed", f"{path.name} isn't the version this app pinned: its fingerprint is {fp}, "
                                        f"the app expects {pin.strip()}. It was replaced or re-downloaded since.")
    data = _load()
    old = data.get(name)
    if old and _alive(old):
        if Path(old.get("path", "")) == path and old.get("ctx") == ctx and (old.get("more") or []) == (more or []):
            return dict(status(name)[0], already=True)
        raise ApiError("name_in_use", f"'{name}' already runs {old.get('model')} at {old.get('url')}. Stop it first: "
                                      f"tlav api stop --name {name}")
    check = preflight(path, ctx) if gpu_layers is None else preflight(path, ctx, gpu_layers=gpu_layers)
    if check["level"] == "too_big" and not force:
        raise ApiError("not_enough_memory", check["message"] + " (--force starts it anyway.)")
    from .hardware import detect
    from . import runtime
    hw = detect()
    args = ["-m", str(path), "--host", host, "-c", str(ctx),
            "-t", str(threads or hw.physical_cores or 1)]
    if gpu_layers is not None:
        args += ["-ngl", str(gpu_layers)]
    key_file = config.home() / "apps" / f"{name}.key"
    if api_key:
        args += ["--api-key-file", str(key_file)]
    try:
        exe = runtime.require("llama-server")
    except runtime.RuntimeMissing as e:
        raise ApiError("engine_missing", str(e)) from None
    from .tuner import CHECKPOINTS
    known = runtime.help_text("llama-server")          # left alone, both grow for hours: up to 8 GB of saved chats
    args += (["--ctx-checkpoints", str(CHECKPOINTS)] if "--ctx-checkpoints" in known else []) \
        + (["--cache-ram", "1024"] if "--cache-ram" in known else []) + list(more or [])
    rec = {"model": path.stem, "path": str(path), "ctx": ctx, "keyed": bool(api_key), "fingerprint": fp,
           "pin": pin.strip() if pin else None, "threads": threads or hw.physical_cores or 1, "gpu_layers": gpu_layers}
    if more:
        rec["more"] = list(more)
    return dict(launch(name, exe, lambda p: args + ["--port", str(p)], rec, server.healthy, port, host, wait, api_key, stopped), preflight=check)


def launch(name: str, exe: str, args_for: Callable[[int], List[str]], rec: dict, ready: Callable[[str], bool], port: Optional[int] = None,
           host: str = "127.0.0.1", wait: int = 900, api_key: Optional[str] = None, stopped: Callable[[], bool] = lambda: False) -> dict:
    """Start one engine under this name, write it down (so `tlav stop` doesn't take it for a lost one), and wait until it
    answers. args_for: its command line for a port. Returns its status."""
    from . import runtime
    key_file = config.home() / "apps" / f"{name}.key"
    log = config.home() / "apps" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    kw = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    with config.file_lock("apps.lock", wait=30, stale=30):     # one start at a time picks its port and is written down
        data = _load()                     # again: another app may have started its model meanwhile
        if data.get(name) and _alive(data[name]):
            raise ApiError("name_in_use", f"'{name}' was started by another program just now, at {data[name].get('url')}.")
        taken = {r.get("port") for k, r in data.items() if k != name and _alive(r)}
        chat_port = config.default_port()
        want = port or FIRST_PORT
        while not port and (want in taken or want == chat_port):
            want += 1
        try:
            got = server.pick_port(host, want, strict=True)
            while not port and (got in taken or got == chat_port):       # one still loading isn't listening yet
                got = server.pick_port(host, got + 1, strict=True)
        except RuntimeError as e:
            raise ApiError("bad_request" if ":" in host and "IPv6" in str(e) else "port_busy", str(e)) from None
        if port and got != port:
            raise ApiError("port_busy", f"Port {port} is busy (another program uses it). Pick another, or leave --port out.")
        if api_key:                    # readable by this person only, from the first moment
            key_file.unlink(missing_ok=True)
            with os.fdopen(os.open(key_file, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w", encoding="utf-8") as kf:
                kf.write(api_key)
        with open(log, "w") as lf:
            try:
                proc = subprocess.Popen([exe] + args_for(got), stdin=subprocess.DEVNULL, stdout=lf,
                                        stderr=subprocess.STDOUT, **kw)
            except OSError as e:
                _forget(name, locked=True)
                runtime.check_not_blocked(e, exe)
                raise
        url = _url(host, got)
        data[name] = dict(rec, pid=proc.pid, port=got, host=host, url=url, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                          started_at=time.time(), log=str(log))
        _save(data)
    t0 = time.time()
    try:
        while time.time() - t0 < wait:
            if proc.poll() is not None:
                _forget(name, proc.pid)
                raise ApiError("engine_failed", server.why_failed(log, proc.returncode))
            if ready(url):
                return status(name)[0]
            if stopped():
                break
            time.sleep(0.5)
    except KeyboardInterrupt:          # Ctrl+C while it loads: don't leave a half-started model behind
        server._end(proc.pid)
        _forget(name, proc.pid)
        raise
    server._end(proc.pid)
    _forget(name, proc.pid)
    if stopped():
        raise ApiError("internal", "Stopped while the model was loading.")
    raise ApiError("timeout", f"The model didn't become ready in {wait} seconds. Details: {log}")


def _forget(name: str, pid: Optional[int] = None, locked: bool = False) -> None:
    """Take an app's model off the record. pid: only when it is still that one (the app may have started it again
    meanwhile). locked: the caller holds apps.lock."""
    with contextlib.nullcontext() if locked else config.file_lock("apps.lock", wait=30, stale=30):
        data = _load()
        if pid is not None and (data.get(name) or {}).get("pid") not in (None, pid):
            return
        try:
            (config.home() / "apps" / f"{name}.key").unlink()      # its key isn't needed once it has stopped
        except OSError:
            pass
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
    _forget(name, rec.get("pid"))
    return running


def stop_all() -> int:
    """End every app's model (uninstall). Returns how many ran."""
    return sum(stop(n) for n in list(_load()))


def _engine_words(e) -> str:
    """What the engine said about a request it refused (a prompt longer than the context, say)."""
    try:
        return str(json.loads(e.read().decode("utf-8", "replace"))["error"]["message"])
    except Exception:  # noqa: BLE001 - no message inside
        return f"error {e.code}"


def ask(name: str, question: str, references: Optional[dict] = None, system: Optional[str] = None,
        max_tokens: int = 512, temperature: float = 0.2, api_key: Optional[str] = None) -> dict:
    """One question to an app's running model, with reference records (refs.py) when given."""
    import socket
    import urllib.error
    import urllib.request
    from . import refs
    if max_tokens < 1:
        raise ApiError("bad_request", f"--max-tokens must be 1 or more (got {max_tokens}).")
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
    try:
        with config.local_open(req, timeout=1800) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise ApiError("bad_request", f"'{name}' asks for its key: give the one it was started with (--api-key).") from None
        raise ApiError("bad_request" if 400 <= e.code < 500 else "internal",
                       f"The model didn't take the question: {_engine_words(e)}") from None
    except (socket.timeout, TimeoutError):
        raise ApiError("timeout", f"'{name}' didn't finish its answer in 30 minutes.") from None
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise ApiError("internal", f"The connection to '{name}' was lost while it answered ({e or type(e).__name__}). "
                                   f"See how it is:  tlav api status --name {name}") from None
    choice = (out.get("choices") or [{}])[0]
    answer = (choice.get("message") or {}).get("content") or ""
    return {"api_version": API_VERSION, "answer": answer, "finish_reason": choice.get("finish_reason"),
            "model": row.get("model"), "fingerprint": row.get("fingerprint"), "seconds": round(time.time() - t0, 2),
            "usage": out.get("usage"),
            "references": dict(refs.summary(references), cited=refs.cited(answer, references))
            if references is not None else None}

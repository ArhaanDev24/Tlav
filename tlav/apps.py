"""Models for your own apps (`tlav api`): an app picks one of the downloaded models, starts it on a port of
its own, asks how it's doing and stops it, all without touching the model you chat with or its settings.

Each app's model runs as its own llama-server (the OpenAI-compatible API: /v1/chat/completions), under a
name the app chooses ("watson", say), recorded in ~/.tlav/apps.json. `tlav stop` and switching chat
models leave these alone; `tlav api stop NAME` ends one. Before a start Tlav checks the computer has the
memory for it (preflight), so an expensive request doesn't push the computer into swapping.

Every command prints JSON with --json, for programs.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import config, server

FIRST_PORT = 28800          # apps' own ports start here (the chat's default is 28765)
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
        raise ValueError("An app's name is 1-40 letters, digits, '-', '_' or '.', starting with a letter or digit.")
    return name


def pids() -> set:
    """The engines apps started that still run: `tlav stop` must not take them for lost ones of its own."""
    return {r["pid"] for r in _load().values() if isinstance(r.get("pid"), int) and server.pid_alive(r["pid"])}


# ------------------------------------------------------------------ models and memory

def models() -> List[dict]:
    """The downloaded chat models an app can pick: {name, path, size_gb, chat_model}."""
    from . import remove
    active = (config.load_state().get("active") or {}).get("path")
    out = []
    for f in remove.model_files():
        if f.label or f.unfinished or f.path.name.lower().startswith("mmproj"):
            continue
        out.append({"name": f.path.stem, "path": str(f.path), "size_gb": round(f.size / 1024 ** 3, 2),
                    "chat_model": str(f.path) == active})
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
        raise ValueError(f"'{wanted}' matches {len(hit)} models ({', '.join(f.path.stem for f in hit)}): use more of "
                         "the name, or the file's path.")
    raise ValueError(f"No downloaded model matches '{wanted}'. `tlav api models` lists them.")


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
    else:
        level = "ok"
        msg = f"It needs about {need:.1f} GB; {avail:.1f} GB is free."
    out.update(level=level, ok=level == "ok", message=msg)
    return out


# ------------------------------------------------------------------ start, status, stop

def _url(host: str, port: int) -> str:
    return f"http://{server.url_host(host)}:{port}"


def _alive(rec: dict) -> bool:
    pid = rec.get("pid")
    return bool(pid) and server.pid_alive(pid) and server.is_engine(pid)


def status(name: Optional[str] = None) -> List[dict]:
    """Each app model (or the one named): running, url, model, memory now, and the RAM free now."""
    data = _load()
    names = [name] if name else sorted(data)
    total, avail = free_ram_gb()
    out = []
    for n in names:
        rec = data.get(n)
        if not rec:
            out.append({"name": n, "running": False, "known": False, "ram_available_gb": avail})
            continue
        alive = _alive(rec)
        url = rec.get("url", "")
        row = {"name": n, "known": True, "running": bool(alive and server.healthy(url)), "loading": False,
               "pid": rec.get("pid") if alive else None, "url": url, "api": url + "/v1" if url else "",
               "model": rec.get("model"), "model_path": rec.get("path"), "ctx": rec.get("ctx"),
               "started": rec.get("started"), "log": rec.get("log"), "ram_total_gb": total, "ram_available_gb": avail}
        if alive:
            row["loading"] = not row["running"]
            row["memory_gb"] = server.memory_gb(rec["pid"])
        out.append(row)
    return out


def start(model: str, name: str = "app", port: Optional[int] = None, ctx: int = 4096, threads: Optional[int] = None,
          host: str = "127.0.0.1", gpu_layers: Optional[int] = None, api_key: Optional[str] = None,
          force: bool = False, wait: int = 900) -> dict:
    """Start a downloaded model for an app, on a port of its own, and wait until it answers. The chat's
    model and settings stay as they are. Returns its status (with the preflight)."""
    _check_name(name)
    path = find_model(model)
    data = _load()
    old = data.get(name)
    if old and _alive(old):
        if Path(old.get("path", "")) == path and old.get("ctx") == ctx:
            return dict(status(name)[0], already=True)
        raise RuntimeError(f"'{name}' already runs {old.get('model')} at {old.get('url')}. Stop it first: "
                           f"tlav api stop {name}")
    check = preflight(path, ctx)
    if check["level"] == "too_big" and not force:
        raise RuntimeError(check["message"] + " (--force starts it anyway.)")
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
        raise RuntimeError(f"Port {port} is busy (another program uses it). Pick another, or leave --port out.")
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
    exe = runtime.require("llama-server")
    with open(log, "w") as lf:
        try:
            proc = subprocess.Popen([exe] + args, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, **kw)
        except OSError as e:
            runtime.check_not_blocked(e, exe)
            raise
    url = _url(host, got)
    data[name] = {"pid": proc.pid, "port": got, "host": host, "url": url, "model": path.stem, "path": str(path),
                  "ctx": ctx, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "log": str(log),
                  "keyed": bool(api_key)}
    _save(data)
    t0 = time.time()
    while time.time() - t0 < wait:
        if proc.poll() is not None:
            _forget(name)
            raise RuntimeError(server.why_failed(log, proc.returncode))
        if server.healthy(url):
            return dict(status(name)[0], preflight=check)
        time.sleep(0.5)
    server._end(proc.pid)
    _forget(name)
    raise RuntimeError(f"The model didn't become ready in {wait} seconds. Details: {log}")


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
        raise RuntimeError(f"'{name}' isn't running. Start it:  tlav api start MODEL --name {name}")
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
    return {"answer": (choice.get("message") or {}).get("content") or "", "finish_reason": choice.get("finish_reason"),
            "model": row.get("model"), "seconds": round(time.time() - t0, 2), "usage": out.get("usage"),
            "references": {"status": references.get("status"), "count": len(references.get("records") or [])}
            if references is not None else None}
